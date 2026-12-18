#!/usr/bin/env bash
# Training environment = RoboLab's Isaac Sim venv + RLinf/openpi dependencies on top (overlay venv).
# Isaac Sim pins several packages; the overlay removes its own copies of those so RoboLab's win.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RB_PY=$ROOT/robolab/.venv/bin/python
[ -x "$RB_PY" ] || { echo "RoboLab venv missing — run 'cd robolab && uv sync' first" >&2; exit 1; }
VENV=$ROOT/.venv-train
[ -d "$VENV" ] || "$RB_PY" -m venv "$VENV"
SITE=$("$VENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')
"$RB_PY" -c 'import site; print(site.getsitepackages()[0])' > "$SITE/_robolab_overlay.pth"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q \
  "ray[default]" "transformers==4.53.2" "jax[cpu]==0.5.3" "flax==0.10.2" \
  augmax beartype sentencepiece dm-tree equinox ml_collections "jaxtyping==0.2.36" \
  "orbax-checkpoint==0.11.13" numpydantic treescope chex tqdm-loggable polars rich \
  accelerate tyro tensorboard wandb
for pkg in numpy filelock fsspec networkx packaging aiohappyeyeballs aiohttp aiosignal click requests websockets; do
  "$VENV/bin/pip" uninstall -y -q "$pkg" >/dev/null 2>&1 || true
done
# openpi's PyTorch π0.5 needs its patched transformers modules
cp -r "$ROOT/openpi/src/openpi/models_pytorch/transformers_replace/"* "$SITE/transformers/"
echo "training environment ready: $VENV"
