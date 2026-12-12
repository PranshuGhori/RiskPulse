#!/usr/bin/env bash
# `make demo`: the whole streaming system on one machine, from an empty checkout.
#
# 1. Demo models: a small simulated population (seed 1001), point-in-time features, and the
#    model zoo under promotion policy v2, registered into data/demo/<feature spec>/registry.
#    Done once per feature spec; delete that directory to redo it. A registry is reused only
#    if `riskpulse models check` says this code can serve it. It never touches the project's
#    registries or evaluation ledger (reports/evaluation_ledger.jsonl).
# 2. The service image, with the rp_native engine compiled in (ADR-0019).
# 3. The stack, as its own compose project (riskpulse-demo) with its own volumes, so a demo
#    always starts from empty topics and state and never touches the development stack's
#    data: Kafka, Redis, Cassandra, Prometheus, Grafana, plus the services. The simulator
#    streams another population (seed 2002) the models have not seen; T2 aggregator; scorer
#    (native engine after its load-time self-check); persistence writer.
# 4. Wait for scored transactions, then print a summary read from Prometheus.
#
#   scripts/demo.sh          run it
#   scripts/demo.sh status   summary of the running demo
#   scripts/demo.sh down     remove the demo's containers and volumes (demo data only)
#
# Knobs: DEMO_CUSTOMERS (5000), DEMO_RATE events/s (500), DEMO_WAIT seconds (300),
# DEMO_ENGINE auto|native|python (auto).
set -euo pipefail

cd "$(dirname "$0")/.."
spec="$(uv run python -c 'from riskpulse.features.spec import FEATURE_SPEC_VERSION as v; print(v)')"
demo_dir="${DEMO_DIR:-data/demo/$spec}"  # per feature spec: an older spec's demo is kept
customers="${DEMO_CUSTOMERS:-5000}"
rate="${DEMO_RATE:-500}"
wait_s="${DEMO_WAIT:-300}"
project=riskpulse-demo
compose=(docker compose -f infra/docker-compose.yml -p "$project")
dev=(docker compose -f infra/docker-compose.yml)
profiles=(--profile core --profile observability --profile app)

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

# The ports compose actually published (infra/.env may move them off the defaults).
url_of() { echo "http://localhost:$("${compose[@]}" "${profiles[@]}" port "$1" "$2" | sed 's/.*://')"; }
status() {
  uv run riskpulse demo status --prometheus "$(url_of prometheus 9090)" \
    --grafana "$(url_of grafana 3000)" "$@"
}

case "${1:-up}" in
  status)
    status
    exit
    ;;
  down)
    "${compose[@]}" "${profiles[@]}" down --volumes
    exit
    ;;
  up) ;;
  *)
    echo "usage: $0 [up|status|down]" >&2
    exit 2
    ;;
esac

for tool in docker uv; do
  command -v "$tool" >/dev/null || { echo "make demo needs $tool" >&2; exit 1; }
done
docker info >/dev/null 2>&1 || { echo "Docker is not running" >&2; exit 1; }
if [[ -n "$("${dev[@]}" "${profiles[@]}" ps -q 2>/dev/null)" ]]; then
  echo "The development stack is running and uses the same ports. Stop it first (make down);" >&2
  echo "its data volumes are kept." >&2
  exit 1
fi

if [[ -f "$demo_dir/registry/registry.json" ]] &&
  ! uv run riskpulse models check --registry "$demo_dir/registry" >/dev/null; then
  echo "$demo_dir/registry cannot be served by this code (riskpulse models check);" >&2
  echo "set DEMO_DIR to a new directory, or move this one aside." >&2
  exit 1
fi
if [[ ! -f "$demo_dir/registry/registry.json" ]]; then
  step "1/4 Demo models: $customers customers, 56 days, seed 1001 -> $demo_dir/registry"
  uv run --extra ml riskpulse sim generate -c configs/simulator/default.yaml \
    -o "$demo_dir/sim" --seed 1001 --customers "$customers" --overwrite
  uv run --extra ml riskpulse features backfill "$demo_dir/sim" -o "$demo_dir/features"
  uv run --extra ml riskpulse train baselines "$demo_dir/features" --policy 2 \
    --no-ablations --n-boot 100 --registry "$demo_dir/registry" \
    --report-dir "$demo_dir/report" --ledger "$demo_dir/ledger.jsonl"
else
  step "1/4 Demo models: reusing $demo_dir/registry (delete $demo_dir to retrain)"
fi

step "2/4 Service image (compiles rp_native)"
"${compose[@]}" "${profiles[@]}" build

step "3/4 Stack ($project): core + observability + services"
export RISKPULSE_REGISTRY="$PWD/$demo_dir/registry"
export RISKPULSE_SIM_SEED=2002 RISKPULSE_SIM_CUSTOMERS="$customers" RISKPULSE_SIM_RATE="$rate"
export RISKPULSE_SCORING_ENGINE="${DEMO_ENGINE:-auto}"
"${compose[@]}" "${profiles[@]}" up -d

step "4/4 Waiting for scored transactions (up to ${wait_s}s)"
status --wait "$wait_s"
printf '\nRe-check with `make demo-status`. `make demo-down` removes the demo containers and\n'
printf 'volumes (demo data only; the development stack is not touched).\n'
