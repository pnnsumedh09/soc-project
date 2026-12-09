#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /etc/profile.d/xrt_setup.sh ]]; then
  source /etc/profile.d/xrt_setup.sh
fi
exec python3 ./run_prefetch_ab.py "$@"
