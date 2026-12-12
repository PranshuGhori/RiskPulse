"""Post-hoc diagnostic for ADR-0027 H6(a), NOT pre-registered.

The experiment promoted no retrained model, so no legitimate bake ever ran and the
false-rollback rate was not measured. This retrains (deterministically, as the controller
did) the HGB challenger at each decision day of the drift arm and replays the bake the
guard would have run: challenger against the bootstrap champion, on the first 3 days after
the decision, with ADR-0026's band unchanged. It decides nothing.

    uv run --extra ml python scripts/exp6b_posthoc_canary.py MODELS_RUN_DIR OUT_JSON
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

from riskpulse.ml.data import load_split
from riskpulse.ml.registry import Registry
from riskpulse.retraining.canary import paired_check
from riskpulse.retraining.controller import NO_CUTOFF, ControllerConfig, train_at

warnings.filterwarnings("ignore", category=UserWarning)


def main(run_dir: Path, out: Path) -> None:
    feats = Path("data/features/exp6b-drift")
    reg = Registry(run_dir / "drift" / "static" / "registry")
    champion = reg.load(reg.champion()).single_threaded()
    cfg = ControllerConfig()
    rows = []
    for day in range(98, 155, 7):
        scorers, *_ = train_at(feats, day, cfg)
        rows_x = load_split(feats, "bake", (day, day + 3), NO_CUTOFF).X
        v = paired_check(scorers["hgb"].single_threaded(), champion, rows_x, cfg.guardrails)
        rows.append({"day": day, **v.to_dict()})
        print(json.dumps(rows[-1]), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"diagnostic": "post-hoc, not pre-registered", "rows": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
