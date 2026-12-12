"""ADR-0029 model tier: contract, app, backends, artifact, AWS plans, entry points.

Nothing here touches AWS: SageMaker calls are checked as planned requests and against a
fake client.
"""

from __future__ import annotations

import io
import json
import socket
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from riskpulse.features.spec import FEATURE_SPEC_VERSION, N_FEATURES
from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.decision import DecisionPolicy
from riskpulse.ml.registry import MODEL_FILE, Registry, RegistryError, Stage
from riskpulse.ml.scorer import Scorer
from riskpulse.serving import aws, sagemaker_entry
from riskpulse.serving.app import create_app
from riskpulse.serving.backend import HttpBackend, InProcessBackend, SageMakerBackend
from riskpulse.serving.contract import (
    MAX_ROWS,
    ContractError,
    ScoreRequest,
    request_body,
    rows_of,
)
from riskpulse.serving.model import ServedModel


class Logistic:
    """A tiny picklable model: a logistic score of the first two features."""

    name = "toy"
    features = ("f0", "f1")

    def score(self, X: np.ndarray) -> np.ndarray:
        z = 2.0 * X[:, 0].astype(np.float64) - X[:, 1].astype(np.float64)
        return 1.0 / (1.0 + np.exp(-z))


def _registry(root: Path) -> Registry:
    reg = Registry(root)
    scorer = Scorer(Logistic(), Calibrator("none"), policy=DecisionPolicy(0.9, 0.6))
    card = {"model": "toy", "feature_spec_version": FEATURE_SPEC_VERSION}
    champ = reg.register(scorer, card).bundle_id
    reg.promote(champ, Stage.CHAMPION, reason="test")
    degraded = reg.register(
        Scorer(Logistic(), Calibrator("none"), policy=DecisionPolicy(0.95, 0.7)), card
    ).bundle_id
    reg.promote(degraded, Stage.DEGRADED, reason="test")
    return reg


def _rows(n: int = 64, seed: int = 0) -> np.ndarray:
    X = np.random.default_rng(seed).normal(size=(n, N_FEATURES)).astype(np.float32)
    X[:, 0] *= 2
    return X


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    _registry(tmp_path / "model")
    return tmp_path / "model"


# ---------------------------------------------------------------------------- contract
def test_contract_validates_every_row() -> None:
    ok = ScoreRequest(feature_spec_version=FEATURE_SPEC_VERSION, instances=_rows(3).tolist())
    assert rows_of(ok).shape == (3, N_FEATURES)
    cases = [
        (ScoreRequest(feature_spec_version="2-old", instances=[[0.0] * N_FEATURES]), 409),
        (
            ScoreRequest(
                feature_spec_version=FEATURE_SPEC_VERSION,
                instances=[[0.0] * N_FEATURES] * (MAX_ROWS + 1),
            ),
            413,
        ),
        (ScoreRequest(feature_spec_version=FEATURE_SPEC_VERSION, instances=[[0.0]]), 400),
        (
            ScoreRequest(
                feature_spec_version=FEATURE_SPEC_VERSION, instances=[[float("nan")] * N_FEATURES]
            ),
            400,
        ),
    ]
    for req, status in cases:
        with pytest.raises(ContractError) as e:
            rows_of(req)
        assert e.value.status == status


def test_request_body_carries_float32_values_exactly() -> None:
    X = _rows(50)
    back = rows_of(ScoreRequest.model_validate_json(request_body(X)))
    assert np.array_equal(back, X)
    assert back.dtype == np.float32


# ---------------------------------------------------------------------------- app
def test_app_scores_exactly_as_in_process(model_dir: Path) -> None:
    client = TestClient(create_app(model_dir, "python"))
    assert client.get("/ping").status_code == 200
    X = _rows(200)
    r = client.post("/invocations", content=request_body(X),
                    headers={"Content-Type": "application/json"})  # fmt: skip
    assert r.status_code == 200
    body = r.json()
    model = ServedModel.from_dir(model_dir, "python")
    p, codes = model.score(X)
    assert body["model_version"] == model.bundle_id == Registry(model_dir).champion()
    assert body["feature_spec_version"] == FEATURE_SPEC_VERSION
    got = np.array([x["score"] for x in body["predictions"]])
    assert np.array_equal(got, p)  # bit for bit, through JSON
    names = {0: "approve", 1: "review", 2: "decline"}
    assert [x["decision"] for x in body["predictions"]] == [names[int(c)] for c in codes]
    assert {x["decision"] for x in body["predictions"]} >= {"approve", "decline"}


def test_app_rejects_what_breaks_the_contract(model_dir: Path) -> None:
    client = TestClient(create_app(model_dir, "python"))
    good = request_body(_rows(2))
    assert client.post("/invocations", content=good,
                       headers={"Content-Type": "text/csv"}).status_code == 415  # fmt: skip
    j = {"Content-Type": "application/json"}
    assert client.post("/invocations", content=b"{not json", headers=j).status_code == 400
    extra = json.dumps({"feature_spec_version": FEATURE_SPEC_VERSION, "instances": [[0.0]],
                        "x": 1})  # fmt: skip
    assert client.post("/invocations", content=extra, headers=j).status_code == 400
    old = json.dumps({"feature_spec_version": "2-old", "instances": [[0.0] * N_FEATURES]})
    r = client.post("/invocations", content=old, headers=j)
    assert r.status_code == 409
    assert "does not match" in r.json()["error"]


def test_a_tampered_artifact_never_starts(model_dir: Path) -> None:
    cid = Registry(model_dir).champion()
    (model_dir / "bundles" / str(cid) / MODEL_FILE).write_bytes(b"not a model")
    with pytest.raises(RegistryError, match="integrity"):
        create_app(model_dir, "python")


# ---------------------------------------------------------------------------- backends
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_http_backend_matches_in_process_over_a_real_socket(model_dir: Path) -> None:
    import uvicorn

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(model_dir, "python"), host="127.0.0.1",
                                           port=port, log_level="warning"))  # fmt: skip
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    try:
        http = HttpBackend(f"http://127.0.0.1:{port}")
        deadline = time.monotonic() + 10
        while not http.ping():
            assert time.monotonic() < deadline, "server did not start"
            time.sleep(0.05)
        local = InProcessBackend(ServedModel.from_dir(model_dir, "python"))
        for n in (1, 256):
            X = _rows(n, seed=n)
            p1, c1, v1 = local.score(X)
            p2, c2, v2 = http.score(X)
            assert np.array_equal(p1, p2)
            assert np.array_equal(c1, c2)
            assert v1 == v2
        http.close()
    finally:
        server.should_exit = True
        t.join(5)
    with pytest.raises(ValueError, match="http://host:port"):
        HttpBackend("https://example.invalid")


class _FakeRuntime:
    def __init__(self, client: TestClient) -> None:
        self.client, self.calls = client, []

    def invoke_endpoint(self, **kw: Any) -> dict[str, Any]:
        self.calls.append(kw)
        r = self.client.post("/invocations", content=kw["Body"],
                             headers={"Content-Type": kw["ContentType"]})  # fmt: skip
        return {"Body": io.BytesIO(r.content)}


def test_sagemaker_backend_sends_the_same_contract(model_dir: Path) -> None:
    fake = _FakeRuntime(TestClient(create_app(model_dir, "python")))
    sm = SageMakerBackend("rp-endpoint", client=fake)
    X = _rows(10)
    p, _codes, _version = sm.score(X)
    assert np.array_equal(p, ServedModel.from_dir(model_dir, "python").score(X)[0])
    assert fake.calls[0]["EndpointName"] == "rp-endpoint"
    assert fake.calls[0]["ContentType"] == "application/json"


# ---------------------------------------------------------------------------- artifact
def test_package_is_deterministic_and_loadable(model_dir: Path, tmp_path: Path) -> None:
    a, b = tmp_path / "a" / "model.tar.gz", tmp_path / "b" / "model.tar.gz"
    info = aws.package_registry(model_dir, a)
    aws.package_registry(model_dir, b)
    assert a.read_bytes() == b.read_bytes()
    assert len(info["bundles"]) == 2
    out = tmp_path / "extracted"
    with tarfile.open(a) as tar:
        names = tar.getnames()
        tar.extractall(out, filter="data")
    assert names[0] == "bundles/" + sorted(info["bundles"])[0] + "/model.joblib"
    assert "registry.json" in names
    assert ServedModel.from_dir(out, "python").bundle_id == Registry(model_dir).champion()


def test_package_refuses_a_tampered_bundle(model_dir: Path, tmp_path: Path) -> None:
    cid = Registry(model_dir).champion()
    (model_dir / "bundles" / str(cid) / MODEL_FILE).write_bytes(b"x")
    with pytest.raises(RegistryError):
        aws.package_registry(model_dir, tmp_path / "m.tar.gz")


# ---------------------------------------------------------------------------- aws plans
T = aws.AwsTarget(region="eu-west-1", role_arn="arn:aws:iam::000000000000:role/rp",
                  image_uri="000000000000.dkr.ecr.eu-west-1.amazonaws.com/rp:1",
                  bucket="rp-artifacts")  # fmt: skip


def test_training_job_plan() -> None:
    api, p = aws.training_job(T, "rp-train-1", features_s3="s3://rp-artifacts/f/",
                              as_of_day=98, incumbent_s3="s3://rp-artifacts/reg/")  # fmt: skip
    assert api == "create_training_job"
    assert p["HyperParameters"] == {"as_of_day": "98", "policy_major": "3"}
    assert [c["ChannelName"] for c in p["InputDataConfig"]] == ["features", "incumbent"]
    assert p["StoppingCondition"]["MaxRuntimeInSeconds"] == 3600
    with pytest.raises(ValueError, match="s3://"):
        aws.training_job(T, "x", features_s3="/local/path", as_of_day=1)


def test_model_package_awaits_a_human() -> None:
    summary = {"outcome": "promoted", "champion_after": "abc", "x": None}
    _api, p = aws.model_package(T, "rp", "s3://rp-artifacts/m.tar.gz", summary)
    assert p["ModelApprovalStatus"] == "PendingManualApproval"
    assert p["CustomerMetadataProperties"] == {"outcome": "promoted", "champion_after": "abc"}


def test_deploy_and_teardown_plans() -> None:
    calls = aws.deploy(T, "rp-ep", [aws.Variant("champion", "arn:pkg/1", 0.95),
                                    aws.Variant("challenger", "arn:pkg/2", 0.05)])  # fmt: skip
    assert [c[0] for c in calls] == ["create_model", "create_model",
                                     "create_endpoint_config", "create_endpoint"]  # fmt: skip
    weights = [v["InitialVariantWeight"] for v in calls[2][1]["ProductionVariants"]]
    assert weights == [0.95, 0.05]
    with pytest.raises(ValueError, match="unique"):
        aws.deploy(T, "rp-ep", [aws.Variant("a", "x"), aws.Variant("a", "y")])
    assert [c[0] for c in aws.teardown("rp-ep", ["champion"])] == [
        "delete_endpoint", "delete_endpoint_config", "delete_model"]  # fmt: skip


class _FakeSageMaker:
    def __init__(self, status: str) -> None:
        self.status, self.sent = status, []

    def describe_model_package(self, ModelPackageName: str) -> dict[str, str]:
        return {"ModelApprovalStatus": self.status}

    def __getattr__(self, api: str) -> Any:
        return lambda **kw: self.sent.append(api) or {"api": api}


def test_execute_refuses_unapproved_packages_before_sending_anything() -> None:
    calls = aws.deploy(T, "rp-ep", [aws.Variant("champion", "arn:pkg/1")])
    pending = _FakeSageMaker("PendingManualApproval")
    with pytest.raises(PermissionError, match="not Approved"):
        aws.execute(calls, pending, approved_check=True)
    assert pending.sent == []
    approved = _FakeSageMaker("Approved")
    aws.execute(calls, approved, approved_check=True)
    assert approved.sent == ["create_model", "create_endpoint_config", "create_endpoint"]


def test_cli_plans_by_default_and_needs_the_charges_flag(model_dir: Path, tmp_path: Path) -> None:
    from riskpulse.cli import app

    runner = CliRunner()
    common = ["--region", "eu-west-1", "--role-arn", T.role_arn, "--image-uri", T.image_uri,
              "--bucket", T.bucket]  # fmt: skip
    r = runner.invoke(app, ["sagemaker", "plan-train", "--name", "j", "--features-s3",
                            "s3://b/f/", "--as-of-day", "98", *common])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert '"create_training_job"' in r.output
    r = runner.invoke(app, ["sagemaker", "plan-train", "--name", "j", "--features-s3",
                            "s3://b/f/", "--as-of-day", "98", *common, "--execute"])  # fmt: skip
    assert r.exit_code == 2
    r = runner.invoke(app, ["sagemaker", "package", str(tmp_path / "m.tar.gz"),
                            "--registry", str(model_dir)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert (tmp_path / "m.tar.gz").exists()


# ---------------------------------------------------------------------------- entry points
def test_train_entry_point_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = tmp_path / "ml"
    with pytest.raises(FileNotFoundError, match="features channel"):
        sagemaker_entry.train(prefix)
    feats = prefix / "input" / "data" / "features"
    feats.mkdir(parents=True)
    (feats / "features_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="as_of_day"):
        sagemaker_entry.train(prefix)
    cfg_dir = prefix / "input" / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "hyperparameters.json").write_text(json.dumps({"as_of_day": 98,
                                                              "policy_major": "4"}))  # fmt: skip
    inc = prefix / "input" / "data" / "incumbent"
    _registry(inc)
    seen: dict[str, Any] = {}

    def fake_step(features: Path, registry: Path, day: int, **kw: Any) -> dict[str, Any]:
        seen.update(features=features, registry=registry, day=day, **kw)
        return {"as_of_day": day, "outcome": "kept_incumbent", "policy_version": "4-x"}

    monkeypatch.setattr("riskpulse.retraining.controller.step", fake_step)
    out = sagemaker_entry.train(prefix)
    assert seen["day"] == 98
    assert seen["cfg"].policy_major == 4
    assert seen["force"] is True
    assert Registry(prefix / "model").champion() == Registry(inc).champion()  # incumbent copied
    assert out["outcome"] == "kept_incumbent"
    assert json.loads((prefix / "model" / "training_summary.json").read_text()) == out


def test_main_writes_the_failure_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SM_PREFIX", str(tmp_path))
    assert sagemaker_entry.main(["nonsense"]) == 2
    with pytest.raises(FileNotFoundError):
        sagemaker_entry.main(["train"])
    assert "features channel" in (tmp_path / "output" / "failure").read_text()
