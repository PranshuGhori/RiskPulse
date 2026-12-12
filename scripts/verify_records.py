"""Verify the project's evaluation records: one command, exit code 1 on any failure.

Checks:
1. **Pre-registrations** (ADR-0024, 0027, 0028, 0030). Every hashed file still hashes as
   recorded. An ADR whose results were appended after its hashed text is checked on its
   recorded prefix (byte count). The manifests themselves are committed.
2. **The evaluation ledger is append-only.**
   - The committed version (``git show HEAD:``) is a byte prefix of the working file.
   - Every line is a JSON object with the required keys.
   - No set is opened twice without ``already_burned``.

    uv run python scripts/verify_records.py        (or: make verify-records)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (manifest, {path: prefix bytes}) — a path listed here is checked on its first N bytes.
MANIFESTS: list[tuple[str, dict[str, int]]] = [
    ("reports/phase6b/preregistration-0027.sha256",
     {"docs/adr/0027-controlled-drift-experiment.md": 6711}),
    ("reports/policy-v4/proposal-0028.sha256",
     {"docs/adr/0028-promotion-policy-v4-proposal.md": 7863}),
    ("reports/phase8/preregistration-0030.sha256",
     {"docs/adr/0030-policy-v4-independent-validation.md": 5268}),
]  # fmt: skip
# ADR-0024's manifest is a bare hash of the ADR's first 5,036 bytes (its "up to the line
# above" convention, before byte counts were recorded).
BARE = [("reports/phase6/preregistration-0024.sha256",
         "docs/adr/0024-fresh-holdout-evaluation-under-policy-v3.md", 5036)]  # fmt: skip
LEDGER = "reports/evaluation_ledger.jsonl"
LEDGER_KEYS = {"at", "set", "already_burned", "policy_version", "feature_spec_version", "note"}


def _sha(path: Path, prefix: int | None = None) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data if prefix is None else data[:prefix]).hexdigest()


def check_manifests() -> list[str]:
    errors = []
    for manifest, prefixes in MANIFESTS:
        lines = (ROOT / manifest).read_text().splitlines()
        for line in lines:
            if not line.strip() or line.startswith("#"):
                continue
            want, rel = line.split(maxsplit=1)
            got = _sha(ROOT / rel, prefixes.get(rel))
            if got != want:
                errors.append(f"{manifest}: {rel} changed")
    for manifest, rel, n in BARE:
        want = (ROOT / manifest).read_text().split()[0]
        if _sha(ROOT / rel, n) != want:
            errors.append(f"{manifest}: {rel} (first {n} bytes) changed")
    return errors


def check_ledger() -> list[str]:
    errors = []
    work = (ROOT / LEDGER).read_bytes()
    head = subprocess.run(["git", "show", f"HEAD:{LEDGER}"], cwd=ROOT,  # noqa: S603, S607
                          capture_output=True, check=False)  # fmt: skip
    if head.returncode == 0 and not work.startswith(head.stdout):
        errors.append(f"{LEDGER}: committed entries were edited or removed (not append-only)")
    seen: set[str] = set()
    for i, line in enumerate(work.decode().splitlines(), 1):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"{LEDGER}:{i}: not JSON")
            continue
        missing = LEDGER_KEYS - set(e)
        if missing:
            errors.append(f"{LEDGER}:{i}: missing {sorted(missing)}")
        if e.get("set") in seen and not e.get("already_burned"):
            errors.append(f"{LEDGER}:{i}: {e['set'][:24]}… reopened without already_burned")
        seen.add(e.get("set", ""))
    return errors


def main() -> int:
    errors = check_manifests() + check_ledger()
    n_ledger = len((ROOT / LEDGER).read_text().splitlines())
    print(json.dumps({"manifests": len(MANIFESTS) + len(BARE), "ledger_entries": n_ledger,
                      "errors": errors}, indent=2))  # fmt: skip
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
