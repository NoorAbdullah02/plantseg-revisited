#!/usr/bin/env bash
# Wait until no run_queue.sh is active, then run the given configs: scripts/chain_after.sh cfg1.yaml ...
cd "$(dirname "$0")/.."
sleep 30
while pgrep -f "bash scripts/run_queue.sh" > /dev/null; do sleep 120; done
scripts/run_queue.sh "$@"
