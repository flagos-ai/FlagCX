#!/usr/bin/env bash
# Each app context gets a distinct UTS hostname as well as library HOSTID
# overrides. The native CCL must independently demonstrate NET data edges.
set -euo pipefail
topology=$1
node=$2
shift 2
case "$topology" in
  intra) exec "$@" ;;
  simulated-2x4)
    exec unshare --uts -- bash -ec 'hostname "$1"; shift; exec "$@"' _ "$node" "$@"
    ;;
  *) echo "Unknown UniRunner topology: $topology" >&2; exit 2 ;;
esac
