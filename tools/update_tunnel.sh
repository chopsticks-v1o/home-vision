#!/usr/bin/env bash
# update_tunnel.sh - point the Vercel remote page at a new Cloudflare quick-tunnel address (run on the box).
#
#   VERCEL_TOKEN=... tools/update_tunnel.sh https://<words>.trycloudflare.com [build folder]
#
# The build folder (default /workspace/hv-vercel-remote) is rebuilt with tools/build_vercel_remote.py, linked to
# the Vercel project home-vision (scope mzx-6838s-projects) if it isn't yet, gets the new production
# HV_TUNNEL_URL (old one removed first, value sent on stdin) and is deployed with --prod.
# Prints no secrets: not the token, not the address (vercel only shows the deployment URL).
set -euo pipefail

SCOPE="mzx-6838s-projects"
PROJECT="home-vision"
HERE="$(cd "$(dirname "$0")" && pwd)"

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
  echo "usage: VERCEL_TOKEN=... $0 <https://xxx.trycloudflare.com> [build folder]" >&2
  exit 2
fi
URL="$1"
DIR="${2:-/workspace/hv-vercel-remote}"
if ! [[ "$URL" =~ ^https://[a-z0-9-]+\.trycloudflare\.com$ ]]; then
  echo "not a quick-tunnel address (want https://<words>.trycloudflare.com, nothing after .com)" >&2
  exit 2
fi
if [ -z "${VERCEL_TOKEN:-}" ]; then
  echo "VERCEL_TOKEN is not set" >&2
  exit 2
fi
command -v vercel >/dev/null || { echo "the vercel CLI is not installed" >&2; exit 2; }

python3 "$HERE/build_vercel_remote.py" "$DIR"

v() { vercel "$@" --token "$VERCEL_TOKEN" --scope "$SCOPE" --cwd "$DIR"; }

if [ ! -f "$DIR/.vercel/project.json" ]; then
  v link --yes --project "$PROJECT" >/dev/null
fi
v env rm HV_TUNNEL_URL production -y >/dev/null 2>&1 || true        # not there yet: fine
printf '%s' "$URL" | v env add HV_TUNNEL_URL production >/dev/null
v deploy --prod --yes
echo "HV_TUNNEL_URL updated and production deployed."
