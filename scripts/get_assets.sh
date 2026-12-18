#!/usr/bin/env bash
# RoboLab's scene/object assets (~7 GB, git LFS) from upstream RoboLab at the commit this copy is based on.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=${1:-$ROOT/.cache/RoboLab}
if [ ! -d "$SRC/.git" ]; then git clone https://github.com/NVlabs/RoboLab.git "$SRC"; fi
git -C "$SRC" checkout -q 0aef241 && git -C "$SRC" lfs pull
ln -sfn "$SRC/assets" "$ROOT/robolab/assets"
echo "assets -> $ROOT/robolab/assets"
