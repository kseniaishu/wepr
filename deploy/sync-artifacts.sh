#!/usr/bin/env bash
# Copy the generated artifacts to the server.
#
#     deploy/sync-artifacts.sh root@203.0.113.10
#
# The app needs about 32 MB that is deliberately not in git: 60 trained models,
# the metrics they are keyed to, the processed city series the startup feature
# rows are built from, and the figures the map and trends pages serve. Run this
# after re-running the pipeline, then restart the container.
#
# rsync rather than scp: it sends only what changed, so a retrain that touches
# the models but not the figures moves 800 KB instead of 32 MB.
set -euo pipefail

TARGET="${1:-}"
REMOTE_DIR="${REMOTE_DIR:-/srv/wepr/repo/deploy/artifacts}"

if [[ -z "$TARGET" ]]; then
    echo "usage: $0 user@host" >&2
    echo "       REMOTE_DIR=/srv/wepr/repo/deploy/artifacts (override with the env var)" >&2
    exit 2
fi

cd "$(dirname "$0")/.."

# Refuse to sync an incomplete set. Shipping models without the metrics they are
# keyed to would be served as a refusal rather than a wrong number -- the store
# will not serve a model with no metrics entry -- but it is a confusing way to
# find that out, and the check is one line.
for required in models reports/metrics.json data/processed app/static/figures; do
    if [[ ! -e "$required" ]]; then
        echo "missing: $required -- run the pipeline before syncing" >&2
        exit 1
    fi
done

model_count=$(find models -name '*.joblib' | wc -l | tr -d ' ')
if [[ "$model_count" -eq 0 ]]; then
    echo "models/ holds no .joblib files -- run scripts/train_all.py" >&2
    exit 1
fi
echo "syncing $model_count models, metrics, processed series and figures to $TARGET"

# macOS still ships rsync 2.6.9, which predates --info=. Detect rather than
# assume: the script is run from a laptop more often than from a CI box.
if rsync --help 2>&1 | grep -q -- '--info'; then
    STATS=(--info=stats1)
else
    STATS=(--stats)
fi

ssh "$TARGET" "mkdir -p $REMOTE_DIR/{models,reports,processed,figures}"

# --delete so a stale artifact cannot outlive the run that produced it: when the
# map was rekeyed by month, the old map_tavg.json would otherwise have sat on the
# server being served indefinitely.
rsync -az --delete "${STATS[@]}" models/             "$TARGET:$REMOTE_DIR/models/"
rsync -az --delete "${STATS[@]}" reports/            "$TARGET:$REMOTE_DIR/reports/"
rsync -az --delete "${STATS[@]}" data/processed/     "$TARGET:$REMOTE_DIR/processed/"
rsync -az --delete "${STATS[@]}" app/static/figures/ "$TARGET:$REMOTE_DIR/figures/"

echo
echo "done. restart the app so it reloads them at startup:"
echo "    ssh $TARGET 'cd /srv/wepr/repo && docker compose -f deploy/compose.yaml restart wepr'"
