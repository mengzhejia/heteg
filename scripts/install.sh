#!/usr/bin/env bash
# Install into the already activated environment; never replace another env.
set -euo pipefail
HETEG_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HETEG_REPO"
HETEG_PYTHON="${HETEG_PYTHON:-python}"
"$HETEG_PYTHON" -m pip install -r requirements.txt
"$HETEG_PYTHON" -m pip install --no-build-isolation --no-deps -e .
"$HETEG_PYTHON" -m pip check
