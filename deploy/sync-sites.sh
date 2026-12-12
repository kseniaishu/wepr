#!/usr/bin/env bash
# Copy the static sites to the server.
#
#     deploy/sync-sites.sh root@203.0.113.10
#
# Two sites are served straight off disk by Caddy rather than by a container:
# the apex landing page and the refcat write-up. Caddy mounts the destination
# read-only, and it re-reads files per request, so there is nothing to restart
# after a sync — a reload is only needed when the Caddyfile itself changes.
#
# The Smart Move demo is deliberately NOT synced. It is being hosted elsewhere,
# and `sites/smartmove/` is both gitignored and excluded below, so a local build
# left lying around cannot be pushed to this server by accident.
set -euo pipefail

TARGET="${1:-}"
REMOTE_DIR="${REMOTE_DIR:-/srv/wepr/repo/sites}"

if [[ -z "$TARGET" ]]; then
    echo "usage: $0 user@host" >&2
    echo "       REMOTE_DIR=/srv/wepr/repo/sites (override with the env var)" >&2
    exit 2
fi

cd "$(dirname "$0")"

# Refuse to sync a half-built set. An empty directory behind a live subdomain
# serves a 404 to whoever clicked the link on a CV, which is worse than the
# link not existing.
for site in landing refcat; do
    if [[ ! -f "sites/$site/index.html" ]]; then
        echo "missing: sites/$site/index.html -- run deploy/build-sites.sh" >&2
        exit 1
    fi
done

# The stylesheet is copied into each site by build-sites.sh. If it is missing,
# the pages render as unstyled markup — which still returns 200, so nothing
# downstream would catch it.
for site in landing refcat; do
    [[ -f "sites/$site/css/site.css" ]] || {
        echo "missing: sites/$site/css/site.css -- run deploy/build-sites.sh" >&2; exit 1; }
done

echo "syncing landing + refcat to $TARGET"

ssh "$TARGET" "mkdir -p $REMOTE_DIR"

# --delete so a page removed locally stops being served. _shared/ is the source
# the build copies from, not something to publish; smartmove/ is hosted
# elsewhere and must never be pushed here.
rsync -az --delete --info=stats1 \
    --exclude '_shared/' --exclude 'smartmove/' --exclude '.DS_Store' \
    sites/ "$TARGET:$REMOTE_DIR/"

echo
echo "done. Caddy picks up file changes immediately."
echo "If the Caddyfile changed, validate and reload it:"
echo "    ssh $TARGET 'cd /srv/wepr/repo && docker compose -f deploy/compose.yaml exec caddy caddy validate --config /etc/caddy/Caddyfile'"
echo "    ssh $TARGET 'cd /srv/wepr/repo && docker compose -f deploy/compose.yaml exec caddy caddy reload --config /etc/caddy/Caddyfile'"
