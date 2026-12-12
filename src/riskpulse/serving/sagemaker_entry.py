"""SageMaker bring-your-own-container entry points: ``serve`` and ``train`` (ADR-0029).

SageMaker runs the image as ``docker run IMAGE serve`` or ``docker run IMAGE train`` and
exchanges everything else through ``/opt/ml`` (``SM_PREFIX`` moves it, for local tests):

* **serve.** The model artifact is extracted to ``/opt/ml/model``. Answer on port 8080.
* **train.**
  - **Inputs:** each input channel is a directory under ``/opt/ml/input/data/<channel>``.
    Hyperparameters are ``/opt/ml/input/config/hyperparameters.json``, every value a
    string. On failure the reason goes to ``/opt/ml/output/failure``.
  - **Output:** whatever is left in ``/opt/ml/model`` becomes ``model.tar.gz``.

Training is the retraining controller's own decision step (ADR-0026), not a second
implementation.
- **Inputs:** the ``features`` channel is a backfill directory (manifest plus Parquet).
  An optional ``incumbent`` channel is a registry whose champion the new candidates
  must beat.
- **Output:** the model directory is the resulting registry, with ``controller.jsonl`` as the
  decision's evidence.
- **Approval:** the policy decides whether a champion exists. Approving the model package is
  a separate, human step (``riskpulse sagemaker`` commands).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

from riskpulse.config.settings import get_settings
from riskpulse.observability.logging import configure_logging

PORT = 8080


def _prefix() -> Path:
    return Path(os.environ.get("SM_PREFIX", "/opt/ml"))


def hyperparameters(prefix: Path) -> dict[str, str]:
    path = prefix / "input" / "config" / "hyperparameters.json"
    if not path.exists():
        return {}
    raw: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return {k: str(v) for k, v in raw.items()}


def train(prefix: Path | None = None) -> dict[str, Any]:
    """One controller decision on the ``features`` channel, into ``/opt/ml/model``."""
    from dataclasses import replace  # noqa: PLC0415

    from riskpulse.retraining.controller import ControllerConfig, step  # noqa: PLC0415

    root = prefix or _prefix()
    hp = hyperparameters(root)
    features = root / "input" / "data" / "features"
    incumbent = root / "input" / "data" / "incumbent"
    model_dir = root / "model"
    if not (features / "features_manifest.json").exists():
        raise FileNotFoundError(f"no backfill in the features channel ({features})")
    if "as_of_day" not in hp:
        raise ValueError("hyperparameter as_of_day is required")
    if incumbent.exists() and any(incumbent.iterdir()):
        shutil.copytree(incumbent, model_dir, dirs_exist_ok=True)
    cfg = replace(ControllerConfig(), policy_major=int(hp.get("policy_major", "3")))
    if "n_jobs" in hp:
        cfg = replace(cfg, n_jobs=int(hp["n_jobs"]))
    record = step(
        features, model_dir, int(hp["as_of_day"]), strategy="scheduled", cfg=cfg, force=True
    )
    summary = {k: record.get(k) for k in ("as_of_day", "policy_version", "outcome",
                                          "champion_before", "champion_after")}  # fmt: skip
    (model_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def serve(prefix: Path | None = None) -> None:
    import uvicorn  # noqa: PLC0415

    from riskpulse.serving.app import create_app  # noqa: PLC0415

    root = prefix or _prefix()
    engine = os.environ.get("RISKPULSE_SCORING__ENGINE", "auto")
    app = create_app(root / "model", engine)  # type: ignore[arg-type]
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("SM_PORT", PORT)),  # noqa: S104
                workers=1, access_log=False)  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    # Without this, structlog's default prints every per-request debug line (ADR-0029).
    obs = get_settings().observability
    configure_logging("riskpulse-sagemaker", obs.log_level, obs.log_json)
    if args[:1] == ["serve"]:
        serve()
        return 0
    if args[:1] == ["train"]:
        root = _prefix()
        try:
            print(json.dumps(train(root)))
        except Exception as exc:  # SageMaker reads the reason from this file
            out = root / "output"
            out.mkdir(parents=True, exist_ok=True)
            (out / "failure").write_text(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            raise
        return 0
    print("usage: riskpulse-sagemaker serve|train", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
