# ADR-0029: SageMaker model tier: BYOC contract, governance mapping, no deployment by default

- **Status:** Accepted (2026-12-12), for everything local. No AWS resource has been created.
- **Phase:** 7
- **Builds on:** ADR-0007 (registry), ADR-0019 (engine parity), ADR-0026 (controller, guard),
  ARCHITECTURE §8
- **Owner's constraints:** AWS is optional; no paid infrastructure; deploy nothing without an
  explicit request.

## Context

ARCHITECTURE §8 plans one scoring core with three callers: the Kafka scorer, a synchronous
HTTP API, and a SageMaker container. Phase 7's exit criterion has two parts:
- the container passes local contract tests;
- *with AWS credentials and explicit approval*, one training job and one endpoint run, are
  benchmarked, and are torn down.

The second part has no approval yet. This ADR builds everything up to that point, makes
every billable call inspectable before it is sent, and records what is measured only
locally.

## Decision

### 1. What SageMaker serves: the model tier, not the feature path

`POST /invocations` takes rows built under the bundle's feature spec and returns, for each
row:
- the calibrated score;
- the decision of the bundle's own policy;
- the bundle ID.

Online feature computation (Redis T1/T2, ADR-0016) stays with the caller.
- **Why:** a SageMaker endpoint has no network path to the project's Redis, and moving T1/T2
  into it would split the point-in-time feature logic in two.
- **Same path everywhere:** the container's decision is the same `predict_proba` and
  `decide` the streaming scorer runs, on the engine ADR-0019 selects.

### 2. The contract (`riskpulse.serving.contract`)

- **Format:** JSON (`application/json`), `{"feature_spec_version", "instances"}`.
- **Strict validation**, because a wrong row scored silently is the failure that matters:

  | refusal | HTTP status |
  |---|---|
  | another feature spec | 409 |
  | more than 1,000 rows | 413 |
  | wrong row length, non-finite values, unknown fields, bad JSON | 400 |
  | another content type | 415 |
- **Exact values.** float32 values survive JSON exactly (float64's shortest round-trip
  form), so a remote score is comparable bit for bit with an in-process score. In one
  process the test asserts equality. Across platforms (macOS host, Linux image) it asserts
  ADR-0019's contract: |Δp| ≤ 1e-5, and identical decisions except within Δp of a threshold.

### 3. The artifact is a registry, loaded through the registry

`model.tar.gz` (`riskpulse sagemaker package`, deterministic bytes) contains:
- `registry.json`;
- the champion and degraded bundles.

The container loads it with `Registry.load`. The model file's SHA-256 must match its card
*before* anything is unpickled, and the feature spec must match the code. A tampered artifact
stops the container at start, before `/ping` answers (tested).
- **Why the pickle stays:** ADR-0007's warning about it remains. The chain of custody is our
  training job, then a versioned, encrypted, TLS-only, private bucket, then the hash check.
- **Superseded:** the registry docstring's plan of a SavedModel for SageMaker is dropped.
  Bundles hold NumPy weights, and one format means one parity contract.

### 4. Training is the controller's decision step

`riskpulse-sagemaker train` runs `retraining.controller.step` on the `features` channel (a
backfill: manifest plus Parquet).
- **Inputs:** the `as_of_day` and `policy_major` hyperparameters, and an optional `incumbent`
  channel (a registry to challenge).
- **Outputs:**
  - the resulting registry is the model directory, so it becomes `model.tar.gz`;
  - `controller.jsonl` and `training_summary.json` are the evidence;
  - a failure's reason goes to `/opt/ml/output/failure`.

There is no second training implementation to keep in step with the first.

- **Caveat:** G6, single-row latency, is then measured on the training instance, not on the
  serving instance. A real run must record both.

### 5. Governance maps onto SageMaker without weakening it

| Project | SageMaker |
|---|---|
| Policy decision (ADR-0015/0020) | Inside the training job; its outcome becomes the package's `CustomerMetadataProperties` |
| Registry | Model Package Group. Packages are created **`PendingManualApproval`** |
| Promotion | A human approves the package. `deploy` checks every package is `Approved` and refuses otherwise, before sending any call (tested) |
| Canary / shadow | A second production variant at a small weight (default 5 %) |
| Rollback | Shifting variant weights, or redeploying the previous approved package |

### 6. Every AWS call is planned before it is made

`riskpulse sagemaker plan-train | plan-deploy | plan-teardown` print the exact boto3 calls
(API and parameters).
- **Sending:** only with `--execute --i-accept-aws-charges`. Teardown needs only `--execute`,
  because deleting stops charges.
- **Why boto3 and not the SageMaker Python SDK:** the low-level API keeps the planned calls
  literal and testable, and adds one optional dependency (the `aws` extra) instead of a
  framework. Serving never imports it.

### 7. Infrastructure (Terraform, `infra/terraform/sagemaker`)

- **S3:**
  - versioned, SSE-S3, ownership-enforced, all public access blocked;
  - TLS-only bucket policy;
  - non-current versions expire after 90 days.
- **ECR:** immutable tags, scan on push, keeps the last 10 images.
- **IAM execution role,** least privilege:
  - assumed only by SageMaker from this account;
  - this bucket's objects, this repository's pulls;
  - SageMaker's own log groups, and metrics in `/aws/sagemaker/*`.
- **Checked in CI and locally** (`make tf-validate`): `fmt`, `validate`, and the provider
  lock file. **Never planned or applied by this repository.**

### 8. The image

- **One Dockerfile with two targets:**
  - `runtime`: the service image. Every build now names its target, because the new last
    stage would otherwise become the default;
  - `sagemaker`: `ENTRYPOINT riskpulse-sagemaker`, port 8080, non-root.
- **CI:** the `image` job builds the `sagemaker` target and runs the container contract test.

### 9. Backends (`riskpulse.serving.backend`)

`InProcessBackend`, `HttpBackend` (the container), `SageMakerBackend` (`InvokeEndpoint`), all
with one `score(X) -> (p, codes, version)`. The Kafka scorer stays in-process (ARCHITECTURE
§8's default for the latency-critical path).
- **Why the scorer is not wired to a remote backend:** a remote model tier needs its own
  failure semantics (timeouts, the degraded model as fallback), and its latency below says
  whether it is worth having. That is OI-20, not done here.

## Consequences

- **Measured locally:** see BENCHMARKS, Phase 7.
  - container contract tests;
  - in-process vs HTTP (process) vs HTTP (container) latency on loopback;
  - a real `train` run of the entry point on the experiment's backfill.
- **Not measured: any SageMaker endpoint or training job.** No AWS latency, cost or
  behaviour is claimed or inferred. Loopback numbers are a lower bound on the HTTP overhead,
  not an estimate of SageMaker's.
- **Unverified on AWS (OI-19):**
  - the non-root user's access to `/opt/ml` as SageMaker mounts it;
  - instance-type sizing;
  - `InvokeEndpoint` limits;
  - the model package flow end to end.

  Each is listed for the first approved run.
- **Optional, not built:** a SageMaker Pipelines definition mirroring the controller.
- **A bundle ID names bytes, not behaviour.** The image's `train` at day 91 made the same
  decision as the macOS run, with identical gate values, scores and thresholds. Its pickle
  bytes differ, though, so its bundle ID differs too. Two consequences follow:
  - provenance must point at the artifact that was actually trained (the training job's
    output), never at a bundle rebuilt elsewhere;
  - "same model" across platforms is established by the parity check, not by the ID.
