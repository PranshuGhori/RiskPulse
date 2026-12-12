# Contributing to RiskPulse

## Development setup

Prerequisites: [uv](https://docs.astral.sh/uv/) and Docker (Compose v2). uv installs the
pinned Python (3.12) itself.

```bash
make install          # deps + dev tools + git hooks
make check            # format check, lint, mypy --strict, unit tests (coverage gate 85%)
make up               # Kafka + Redis + Cassandra (about 1.6 GB of RAM when idle)
make bootstrap        # topics + Cassandra migrations (idempotent)
make test-integration
```

If a host port clashes with another local service, override it in `infra/.env`, for example
`RISKPULSE_REDIS_PORT=6380`, and point the app at it in `.env`
(`RISKPULSE_REDIS__URL=redis://localhost:6380/0`). Both files are gitignored. See
`.env.example`.

The heavy ML and Spark stacks are optional extras: `make install-all`.

**Keep the clone out of synced folders** (iCloud Desktop & Documents, Dropbox, OneDrive).
iCloud sets the macOS `hidden` flag on files in dot-directories, including `.venv`. Python
3.12 skips hidden `.pth` files, so the editable install disappears and `riskpulse` fails
with `No module named 'riskpulse'`. Sync clients also create conflict copies such as
`registry 2.json` next to the registry pointer. Use a local path such as `~/Developer`.

## Workflow

- Branch from `main`. Use [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `perf:`, `docs:`, `test:`, `refactor:`, `ci:`, `chore:`).
- Keep pull requests focused. The PR template lists the checks reviewers expect.
- Record any significant design decision as an ADR in `docs/adr/` (copy
  `docs/adr/0000-template.md`).
- Update `CHANGELOG.md` under *Unreleased*.

## Engineering rules

These come from the architecture, and CI enforces most of them.

1. **Event contracts are versioned** (`src/riskpulse/schemas/events.py`, ADR-0004). Add
   optional fields freely. Removing or re-typing a field means bumping `schema_version`.
2. **Money is integer cents.** Never use floats for amounts.
3. **Determinism:** all randomness comes from seeded `numpy.random.Generator` streams. Never
   use the global RNG or wall-clock time inside generation or feature logic.
4. **Replay safety:** every state mutation must be idempotent under re-delivery, keyed by
   `txn_id` (ARCHITECTURE §10).
5. **No silent skips in CI:** integration tests skip locally unless `RISKPULSE_INTEGRATION=1`,
   but CI sets it, so a missing service fails the build.
6. **Warnings are errors** in tests (`filterwarnings = error`), so deprecations are caught
   early.
7. **Measured claims only:** performance numbers in docs must link to a JSON result produced
   by `benchmarks/`.

## Recommended repository settings (on GitHub)

- Protect `main`: require pull requests, and require the status checks *Lint & type-check*,
  *Unit tests*, *Integration tests* and *Build service image*.
- Enable private vulnerability reporting, secret scanning and push protection.
- Add a `CODEOWNERS` file once there are maintainers to name.
