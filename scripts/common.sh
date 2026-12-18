# Sourced by the other scripts: repository paths and mosar.env.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MOSAR_ROOT=$ROOT
[ -f "$ROOT/mosar.env" ] || { echo "mosar.env missing — cp mosar.env.example mosar.env" >&2; exit 1; }
set -a; source "$ROOT/mosar.env"; set +a
export MOSAR_ROOT MOSAR_DATA=$ROOT/data
export OMNI_KIT_ACCEPT_EULA=YES TOKENIZERS_PARALLELISM=false PYTORCH_JIT=0
