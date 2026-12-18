#!/usr/bin/env bash
# Download π0.5 DROID joint-position (JAX, as served in RoboLab) and convert it to PyTorch.
#   checkpoints/pi05_droid_jointpos          JAX checkpoint: the base model in evaluation
#   $MOSAR_BASE_CKPT (…_pytorch)             PyTorch checkpoint: the starting point of training
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
JAX=$ROOT/checkpoints/pi05_droid_jointpos
if [ ! -d "$JAX/params" ]; then
  mkdir -p "$ROOT/checkpoints"
  P=$(cd "$ROOT/openpi" && "$OPENPI_PY" -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets-simeval/pi05_droid_jointpos'))" | tail -1)
  ln -sfn "$P" "$JAX"
fi
OUT=$MOSAR_BASE_CKPT; mkdir -p "$OUT"
( cd "$ROOT/openpi" && JAX_PLATFORMS=cpu PYTHONPATH="$ROOT/openpi/src" "$TRAIN_PY" examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir "$JAX" --config_name pi05_droid_jointpos --output_path "$OUT" --precision bfloat16 )
# norm stats next to the weights (RLinf and the policy server read <ckpt>/droid/norm_stats.json)
rm -rf "$OUT/assets"; cp -rL "$JAX/assets" "$OUT/assets"
for d in "$OUT/assets"/*/; do rm -rf "$OUT/$(basename "$d")"; cp -r "$d" "$OUT/$(basename "$d")"; done
[ -f "$OUT/droid/norm_stats.json" ] || { echo "norm stats missing: $OUT/droid/norm_stats.json" >&2; exit 1; }
echo "base checkpoint: $JAX (JAX), $OUT (PyTorch)"
