#!/usr/bin/env bash
set -euo pipefail
if [ -f /etc/profile.d/xrt_setup.sh ]; then . /etc/profile.d/xrt_setup.sh; fi
exec python3 "$(dirname "$0")/run_register_value.py"
