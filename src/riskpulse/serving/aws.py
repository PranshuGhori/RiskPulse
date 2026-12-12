"""SageMaker training, model registry and endpoint calls, planned before they are made (ADR-0029).

Every AWS call is first built here as a plain ``(api, params)`` pair. The CLI prints the
plan by default. It sends anything only with ``--execute`` **and**
``--i-accept-aws-charges``, because these calls start billable resources (a training job,
an endpoint) in the caller's account.

The mapping onto SageMaker keeps the project's governance:

* **Training job.** It runs the controller's decision step (``riskpulse-sagemaker train``)
  on a backfill in S3, so the policy decides there exactly as it does locally.
* **Model Package Group.** It plays the registry. Packages are created
  ``PendingManualApproval``, with the policy's outcome in their metadata. Approval is a
  human act, and ``deploy`` refuses a package that is not ``Approved``.
* **Endpoint.** One or two production variants: the champion, and optionally a challenger
  at a small traffic weight (the cloud form of a canary).
* **Teardown.** It deletes in dependency order: endpoint, then its config, then models.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.ml.registry import REGISTRY_FILE, Registry
from riskpulse.serving.contract import CONTENT_TYPE

Call = tuple[str, dict[str, Any]]
DEFAULT_INSTANCE = "ml.m5.large"  # CPU: the model tier is trees and small dense layers


# --------------------------------------------------------------------------- artifact
def package_registry(registry: Path, out: Path) -> dict[str, Any]:
    """Write ``model.tar.gz``: the registry pointer plus the champion and degraded bundles.

    Deterministic (sorted members, fixed mtimes and owners), so the same registry state gives
    the same artifact bytes. The container loads it through :class:`Registry`, with the
    hash and feature-spec checks.
    """
    reg = Registry(registry)
    keep = [b for b in (reg.champion(), reg.degraded()) if b is not None]
    if not keep:
        raise RuntimeError(f"{registry} has no champion to package")
    for bid in keep:
        reg.load(bid)  # refuses a tampered bundle or another feature spec before shipping it
    members: list[tuple[str, bytes]] = [(REGISTRY_FILE, (registry / REGISTRY_FILE).read_bytes())]
    members += [
        (f"bundles/{bid}/{f.name}", f.read_bytes())
        for bid in keep
        for f in sorted((registry / "bundles" / bid).iterdir())
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz", compresslevel=6) as tar:
        for name, data in sorted(members):
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    return {"artifact": str(out), "bundles": keep, "feature_spec_version": FEATURE_SPEC_VERSION}


# --------------------------------------------------------------------------- requests
@dataclass(frozen=True)
class AwsTarget:
    """Where things live. Nothing here is a secret; credentials come from the AWS chain."""

    region: str
    role_arn: str  # the SageMaker execution role (Terraform output)
    image_uri: str  # ECR image (Terraform output + tag)
    bucket: str  # S3 bucket (Terraform output)
    prefix: str = "riskpulse"


def training_job(
    t: AwsTarget,
    name: str,
    *,
    features_s3: str,
    as_of_day: int,
    policy_major: int = 3,
    instance_type: str = "ml.m5.xlarge",
    max_runtime_s: int = 3600,
    incumbent_s3: str | None = None,
) -> Call:
    channels = [_channel("features", features_s3)]
    if incumbent_s3:
        channels.append(_channel("incumbent", incumbent_s3))
    return (
        "create_training_job",
        {
            "TrainingJobName": name,
            "AlgorithmSpecification": {"TrainingImage": t.image_uri, "TrainingInputMode": "File"},
            "RoleArn": t.role_arn,
            "InputDataConfig": channels,
            "OutputDataConfig": {"S3OutputPath": f"s3://{t.bucket}/{t.prefix}/models/"},
            "ResourceConfig": {
                "InstanceType": instance_type,
                "InstanceCount": 1,
                "VolumeSizeInGB": 30,
            },
            "StoppingCondition": {"MaxRuntimeInSeconds": max_runtime_s},
            "HyperParameters": {"as_of_day": str(as_of_day), "policy_major": str(policy_major)},
            "Tags": _tags(),
        },
    )


def _channel(name: str, s3: str) -> dict[str, Any]:
    if not s3.startswith("s3://"):
        raise ValueError(f"channel {name}: {s3!r} is not an s3:// URI")
    return {
        "ChannelName": name,
        "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": s3,
                                        "S3DataDistributionType": "FullyReplicated"}},
    }  # fmt: skip


def model_package_group(name: str) -> Call:
    return (
        "create_model_package_group",
        {"ModelPackageGroupName": name,
         "ModelPackageGroupDescription": "RiskPulse champions (ADR-0029)", "Tags": _tags()},
    )  # fmt: skip


def model_package(
    t: AwsTarget, group: str, model_data_s3: str, summary: dict[str, Any],
    instance_types: Sequence[str] = (DEFAULT_INSTANCE,),
) -> Call:  # fmt: skip
    """A package awaiting a human's approval, carrying the policy's outcome as metadata."""
    meta = {k: str(v)[:256] for k, v in summary.items() if v is not None}
    return (
        "create_model_package",
        {
            "ModelPackageGroupName": group,
            "ModelPackageDescription": f"feature spec {FEATURE_SPEC_VERSION}",
            "ModelApprovalStatus": "PendingManualApproval",
            "CustomerMetadataProperties": meta,
            "InferenceSpecification": {
                "Containers": [{"Image": t.image_uri, "ModelDataUrl": model_data_s3}],
                "SupportedContentTypes": [CONTENT_TYPE],
                "SupportedResponseMIMETypes": [CONTENT_TYPE],
                "SupportedRealtimeInferenceInstanceTypes": list(instance_types),
            },
        },
    )


@dataclass(frozen=True)
class Variant:
    name: str  # e.g. "champion", "challenger"
    package_arn: str
    weight: float = 1.0
    instance_type: str = DEFAULT_INSTANCE
    instance_count: int = 1


def deploy(t: AwsTarget, endpoint: str, variants: Sequence[Variant]) -> list[Call]:
    """Models from approved packages, an endpoint config with weighted variants, the endpoint."""
    if not variants:
        raise ValueError("at least one variant")
    if len({v.name for v in variants}) != len(variants):
        raise ValueError("variant names must be unique")
    calls: list[Call] = [
        ("create_model", {
            "ModelName": f"{endpoint}-{v.name}", "ExecutionRoleArn": t.role_arn,
            "Containers": [{"ModelPackageName": v.package_arn}], "Tags": _tags(),
        })
        for v in variants
    ]  # fmt: skip
    calls.append(("create_endpoint_config", {
        "EndpointConfigName": f"{endpoint}-config",
        "ProductionVariants": [{
            "VariantName": v.name, "ModelName": f"{endpoint}-{v.name}",
            "InitialInstanceCount": v.instance_count, "InstanceType": v.instance_type,
            "InitialVariantWeight": v.weight,
        } for v in variants],
        "Tags": _tags(),
    }))  # fmt: skip
    calls.append(("create_endpoint", {
        "EndpointName": endpoint, "EndpointConfigName": f"{endpoint}-config", "Tags": _tags(),
    }))  # fmt: skip
    return calls


def teardown(endpoint: str, variant_names: Sequence[str]) -> list[Call]:
    calls: list[Call] = [
        ("delete_endpoint", {"EndpointName": endpoint}),
        ("delete_endpoint_config", {"EndpointConfigName": f"{endpoint}-config"}),
    ]
    calls += [("delete_model", {"ModelName": f"{endpoint}-{n}"}) for n in variant_names]
    return calls


def _tags() -> list[dict[str, str]]:
    return [{"Key": "project", "Value": "riskpulse"}]


# --------------------------------------------------------------------------- execution
def plan_json(calls: Sequence[Call]) -> str:
    return json.dumps([{"api": api, "params": params} for api, params in calls], indent=2)


def execute(calls: Sequence[Call], client: Any, *, approved_check: bool = False) -> list[Any]:
    """Send the calls in order. With ``approved_check``, every ``create_model`` must name an
    ``Approved`` package; the policy's decision and a human's approval precede any endpoint."""
    if approved_check:
        for api, params in calls:
            if api != "create_model":
                continue
            arn = params["Containers"][0]["ModelPackageName"]
            status = client.describe_model_package(ModelPackageName=arn)["ModelApprovalStatus"]
            if status != "Approved":
                raise PermissionError(f"model package {arn} is {status}, not Approved")
    return [getattr(client, api)(**params) for api, params in calls]
