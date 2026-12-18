#!/usr/bin/env bash
# Evaluate a policy on the four RoboLab tasks under many phrasings (Table 1).
#   scripts/eval.sh <checkpoint_dir | base> <trained | unseen> [gpus]
#     trained: the 10 training prompts per task  (data/prompt_final_indist.json)
#     unseen:  25 held-out paraphrases per task  (data/prompt_final_eval100.json)
# Each (task, layout seed) cell runs one environment per prompt slot, in parallel, with that slot's prompt;
# seeds 7-10 give 80 (trained) / 100 (unseen) episodes per task. Output: runs/eval/<name>_<split>.tsv
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
CKPT=${1:?checkpoint dir or 'base'}; SPLIT=${2:?trained or unseen}
read -r -a GPUA <<< "${3:-${MOSAR_GPUS//,/ }}"
SEEDS=(7 8 9 10)
case "$SPLIT" in
  trained) SPLITF=$MOSAR_DATA/prompt_final_indist.json; KEY=train ;;
  unseen)  SPLITF=$MOSAR_DATA/prompt_final_eval100.json; KEY=eval ;;
  *) echo "split must be trained or unseen" >&2; exit 1 ;;
esac
if [ "$CKPT" = base ]; then
  CKPT=$ROOT/checkpoints/pi05_droid_jointpos; NAME=base
else
  CKPT=$(cd "$CKPT" && pwd); NAME=$(basename "$(dirname "$CKPT")")_$(basename "$CKPT")
fi
OUT=$MOSAR_OUT/eval/${NAME}_$SPLIT; mkdir -p "$OUT"
# PyTorch checkpoints (exports) are served from the training env, JAX checkpoints from openpi's env
SERVE_PY=$OPENPI_PY; [ -f "$CKPT/model.safetensors" ] && SERVE_PY=$TRAIN_PY

serve(){  # gpu port -> starts an openpi policy server, waits until it accepts connections
  ( cd "$ROOT/openpi" && CUDA_VISIBLE_DEVICES=$1 PYTHONPATH=$ROOT/openpi/src XLA_PYTHON_CLIENT_MEM_FRACTION=0.20 \
      TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 \
      setsid "$SERVE_PY" scripts/serve_policy.py --port "$2" policy:checkpoint \
        --policy.config=pi05_droid_jointpos --policy.dir="$CKPT" > "$OUT/server_gpu$1.log" 2>&1 & echo $! > "$OUT/server_gpu$1.pid" )
  for _ in $(seq 120); do (exec 3<>/dev/tcp/127.0.0.1/$2) 2>/dev/null && return 0; sleep 10; done
  echo "policy server on GPU $1 did not start (see $OUT/server_gpu$1.log)" >&2; return 1
}
stop(){ for f in "$OUT"/server_gpu*.pid; do [ -f "$f" ] && kill -- -"$(cat "$f")" 2>/dev/null; rm -f "$f"; done; }
trap stop EXIT
declare -A PORT
for i in "${!GPUA[@]}"; do PORT[${GPUA[$i]}]=$((8800 + 2 * i)); serve "${GPUA[$i]}" "${PORT[${GPUA[$i]}]}" || exit 1; done

# prompt slots per (task, seed): slot e of seed r gets prompt (e + r*floor(n/4)) mod n
"$TRAIN_PY" - "$SPLITF" "$KEY" "$OUT" "${SEEDS[@]}" <<'PY'
import json, sys
sp, key, out, seeds = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4:]]
for t in sp["_meta"]["tasks"]:
    rows = sp[t][key]; n = len(rows)
    for r, seed in enumerate(seeds):
        off = r * max(1, n // 4)
        pick = [rows[(e + off) % n] for e in range(n)]
        json.dump({"task": t, "seed": seed, "n": n, "prompts": [p["text"] for p in pick],
                   "labs": [p["lab"] for p in pick], "types": [p["type"] for p in pick]},
                  open(f"{out}/{t}_s{seed}.json", "w"), ensure_ascii=False, indent=1)
PY

cell(){  # task seed gpu
  local map=$OUT/$1_s$2.json folder=mosar_${NAME}_${SPLIT}_$1_s$2 n
  n=$(python3 -c "import json;print(json.load(open('$map'))['n'])")
  rm -rf "$ROOT/robolab/output/$folder"
  ( cd "$ROOT/robolab" && env $("$ROBOLAB_PY" "$ROOT/mosar/opsd_rl/perturb.py" pose7_perenv_train "$2") \
      OPSD_EVAL_INSTRUCTIONS_JSON="$map" ROBOLAB_CAM_H=360 ROBOLAB_CAM_W=640 ROBOLAB_RENDER_INTERVAL=60 \
      PYTHONPATH="$ROOT/mosar/eval_site:$ROOT/mosar" PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$3 \
      timeout 5400 "$ROBOLAB_PY" policies/pi0_family/run.py --policy pi05 --task "$1" --num-envs "$n" \
        --headless --remote-port "${PORT[$3]}" --seed "$2" --instruction-type default \
        --rendering-type balanced --video-mode none --output-folder-name "$folder" --device cuda:0 \
      > "$OUT/$1_s$2.log" 2>&1 )
  python3 - "$ROOT/robolab/output/$folder/episode_results.jsonl" "$map" "$OUT/$1_s$2.tsv" <<'PY'
import json, sys, collections
jl, mp, out = sys.argv[1:4]; m = json.load(open(mp)); n = m["n"]
succ, tot = collections.Counter(), collections.Counter()
for ln in open(jl):
    if not ln.strip(): continue
    ep = json.loads(ln)
    if ep.get("task_name") != m["task"] or ep.get("success") not in (True, False): continue  # null: no server reply
    e = int(ep["env_id"]) % n; tot[e] += 1; succ[e] += int(ep["success"])
with open(out, "w") as f:
    for e in range(n):
        f.write(f"{m['task']}\t{m['types'][e]}\t{m['labs'][e]}\t{m['seed']}\t{succ[e]}\t{tot[e]}\t{m['prompts'][e]}\n")
print(f"{m['task']} seed {m['seed']}: {sum(succ.values())}/{sum(tot.values())}")
PY
}

mapfile -t TASKS < <(python3 -c "import json;print('\n'.join(json.load(open('$SPLITF'))['_meta']['tasks']))")
i=0; PAR=$(( 2 * ${#GPUA[@]} ))     # two cells per GPU
for t in "${TASKS[@]}"; do for s in "${SEEDS[@]}"; do
  cell "$t" "$s" "${GPUA[$(( i % ${#GPUA[@]} ))]}" & i=$((i + 1))
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 20; done
  sleep 20                          # stagger Isaac Sim start-ups
done; done
wait

# per prompt, summed over seeds (the format scripts/score.py reads)
python3 - "$OUT" "$NAME" "$MOSAR_OUT/eval/${NAME}_$SPLIT.tsv" <<'PY'
import glob, sys
out, name, res = sys.argv[1:4]; rows = {}
for f in sorted(glob.glob(f"{out}/*_s*.tsv")):
    for ln in open(f):
        task, ty, lab, seed, s, t, text = ln.rstrip("\n").split("\t")
        r = rows.setdefault((task, ty, lab), [0, 0, text, set()]); r[0] += int(s); r[1] += int(t); r[3].add(seed)
with open(res, "w") as f:
    f.write("policy\ttask\ttype\tlab\tsucc\ttotal\trate\tseeds\tprompt\n")
    for (task, ty, lab), (s, t, text, seeds) in sorted(rows.items()):
        f.write(f"{name}\t{task}\t{ty}\t{lab}\t{s}\t{t}\t{s / t if t else float('nan'):.3f}\t{len(seeds)}\t{text}\n")
print(res)
PY
python3 "$ROOT/scripts/score.py" "$MOSAR_OUT/eval/${NAME}_$SPLIT.tsv"
