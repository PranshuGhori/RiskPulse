"""The SageMaker container contract, locally (ADR-0029): ``docker run IMAGE serve``.

Builds a small registry from a real model class (the image must unpickle it), mounts it
read-only at ``/opt/ml/model`` as SageMaker does, and checks ``/ping``, ``/invocations``
and the contract's refusals.
- **Tolerance:** host and container are different platforms (macOS against Linux,
  different libm), so their scores are compared under ADR-0019's cross-engine contract
  rather than bit for bit. The image is `make sagemaker-image`.

Needs ``RISKPULSE_INTEGRATION=1``, Docker and the image. AWS is never contacted.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from riskpulse.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION, N_FEATURES
from riskpulse.ml import models as zoo
from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.decision import fit_policy
from riskpulse.ml.registry import Registry, Stage
from riskpulse.ml.scorer import Scorer
from riskpulse.serving.backend import HttpBackend
from riskpulse.serving.contract import request_body
from riskpulse.serving.model import ServedModel

IMAGE = os.environ.get("RISKPULSE_SAGEMAKER_IMAGE", "riskpulse-sagemaker:local")

pytestmark = [
    pytest.mark.skipif(not os.environ.get("RISKPULSE_INTEGRATION"), reason="integration"),
    pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed"),
]


def _image_present() -> bool:
    r = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False)  # noqa: S603, S607
    return r.returncode == 0


def _data(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, N_FEATURES)).astype(np.float32)
    X[:, FEATURE_NAMES.index("mcc")] = rng.integers(0, 40, n)  # categorical codes
    y = (rng.random(n) < 1 / (1 + np.exp(-(2 * X[:, 3] + X[:, 7] - 5)))).astype(np.int8)
    return X, y


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("sm") / "model"
    X, y = _data(20_000, 0)
    model = zoo.hgb(max_iter=30, seed=0).fit(X, y)
    cal = Calibrator("platt").fit(model.score(X), y)
    p = cal.predict(model.score(X))
    policy, _ = fit_policy(y, p, X, ())
    reg = Registry(root)
    card = {"model": "hgb", "feature_spec_version": FEATURE_SPEC_VERSION}
    bid = reg.register(Scorer(model, cal, policy=policy), card).bundle_id
    reg.promote(bid, Stage.CHAMPION, reason="contract test")
    os.chmod(root, 0o755)  # noqa: S103 - readable by the image's non-root user
    for path in root.rglob("*"):
        os.chmod(path, 0o755 if path.is_dir() else 0o644)
    return root


@pytest.fixture(scope="module")
def endpoint(model_dir: Path):  # type: ignore[no-untyped-def]
    if not _image_present():
        pytest.skip(f"image {IMAGE} not built (make sagemaker-image)")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    name = f"rp-sm-contract-{port}"
    subprocess.run(  # noqa: S603
        ["docker", "run", "-d", "--rm", "--name", name, "-p", f"127.0.0.1:{port}:8080",  # noqa: S607
         "-v", f"{model_dir}:/opt/ml/model:ro", IMAGE, "serve"],
        check=True, capture_output=True,
    )  # fmt: skip
    http = HttpBackend(f"http://127.0.0.1:{port}", timeout_s=5)
    try:
        deadline = time.monotonic() + 60
        while not http.ping():
            if time.monotonic() > deadline:
                logs = subprocess.run(["docker", "logs", name], capture_output=True,  # noqa: S603, S607
                                      text=True, check=False)  # fmt: skip
                pytest.fail(f"container did not answer /ping:\n{logs.stdout}{logs.stderr}")
            time.sleep(0.25)
        yield port, http
    finally:
        http.close()
        subprocess.run(["docker", "stop", name], capture_output=True, check=False)  # noqa: S603, S607


def _post(port: int, body: bytes, ctype: str = "application/json") -> tuple[int, dict]:  # type: ignore[type-arg]
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/invocations", data=body, headers={"Content-Type": ctype}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_container_answers_ping_and_scores_within_the_parity_contract(
    endpoint, model_dir: Path
) -> None:  # type: ignore[no-untyped-def]
    _port, http = endpoint
    X, _ = _data(2_000, 1)
    host = ServedModel.from_dir(model_dir)
    p_host, c_host = host.score(X)
    got = [http.score(X[i : i + 500]) for i in range(0, len(X), 500)]
    p = np.concatenate([g[0] for g in got])
    codes = np.concatenate([g[1] for g in got])
    assert {g[2] for g in got} == {Registry(model_dir).champion()}
    # ADR-0019: |dp| <= 1e-5; decisions identical except rows that close to a threshold
    assert float(np.abs(p - p_host).max()) <= 1e-5
    t = host.scorer.policy
    near = np.minimum(np.abs(p_host - t.review_threshold), np.abs(p_host - t.decline_threshold))
    differ = codes != c_host
    assert not (differ & (near > 1e-5)).any()


def test_container_refuses_what_breaks_the_contract(endpoint) -> None:  # type: ignore[no-untyped-def]
    port, _ = endpoint
    assert _post(port, request_body(np.zeros((1, N_FEATURES))), "text/csv")[0] == 415
    old = json.dumps({"feature_spec_version": "2-old", "instances": [[0.0] * N_FEATURES]})
    assert _post(port, old.encode())[0] == 409
    too_many = request_body(np.zeros((1001, N_FEATURES), np.float32))
    assert _post(port, too_many)[0] == 413
