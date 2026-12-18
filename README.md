# MOSAR

**M**ulti-student **O**n-policy **S**elf-distillation with **A**lternating **R**einforcement learning.
MOSAR post-trains a vision-language-action policy (π0.5) so that it succeeds under *any* phrasing of
an instruction, not only the phrasings it happens to like.

## Motivation: the same task, very different success rates

![Motivation](docs/fig1_motivation.png)

Semantically equivalent instructions can lead to very different success rates for the same task and
scene (6% vs 66% in (a)), and to visibly different trajectories (b). This gap is also an opportunity:
a strong phrasing already elicits the right behavior from the *same* weights. That behavior can be
transferred to weaker phrasings without demonstrations or an external teacher.

Existing post-training handles only part of the problem (c):

- **RL (PPO)** raises the ceiling, but mostly for prompts that already work (low prompts −9.0%).
- **On-policy self-distillation (OPSD)** narrows the gap, but cannot exceed its teacher.
- **MOSAR** combines the two, raising both low- and high-success prompts (+13.0% / +22.9%).

## Method

![Overview](docs/fig2_overview.png)

| Component | What it does |
|---|---|
| **Multi-student OPSD** | For each task, a high-performing prompt is the **teacher**. Three **student** prompts are drawn each iteration from the task's training prompts. Students learn the teacher's action at the observations *they* visit. |
| **Discrepancy-weighted multi-task OPSD** | Each task's distillation weight grows with its teacher–student success gap. The weight is zero when the gap is within noise, and shrinks when the teacher itself declines. |
| **Decoupled alternating RL** | Each mini-batch takes one PPO step, then one distillation step. Each step has its own AdamW state and step size. RL lifts the teacher, and distillation carries the gain to the students. |

## Results

RoboLab, success rate (%, ↑ higher is better). **Trained**: the 10 training prompts per task (80 episodes per task).
**Unseen**: 25 held-out paraphrases per task (100 episodes per task). Bold marks the best result in each column.
All trained methods start from π0.5.

| Model | Sauce Trained | Sauce Unseen | Mustard Trained | Mustard Unseen | RaisinBox Trained | RaisinBox Unseen | BowlStacking Trained | BowlStacking Unseen | **Avg Trained** | **Avg Unseen** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| π0.5 | 55.1 | 42.9 | 49.4 | 41.0 | 34.6 | 34.0 | 12.5 | 11.0 | 37.9 | 32.2 |
| CosmosEdge | 67.1 | **78.0** | **64.1** | **62.0** | 3.8 | 1.0 | 12.5 | 8.0 | 36.9 | 37.3 |
| CosmosNano | 71.2 | 73.5 | 33.8 | 33.0 | 12.7 | 16.5 | 23.8 | 27.0 | 35.4 | 37.5 |
| PPO | 63.8 | 49.5 | 48.1 | 40.4 | 41.2 | 40.8 | 18.8 | 4.0 | 43.0 | 33.7 |
| GRPO | 50.8 | 49.0 | 38.5 | 47.5 | 32.9 | 29.6 | 3.8 | 6.0 | 31.5 | 33.0 |
| OPSD-S | 59.5 | 58.0 | 56.4 | 50.0 | 41.8 | 43.9 | 16.2 | 13.0 | 43.5 | 41.2 |
| OPSD-M | 53.2 | 38.8 | 48.7 | 47.0 | 38.0 | 36.0 | 13.8 | 16.0 | 38.4 | 34.4 |
| **MOSAR (ours)** | **75.0** | **78.0** | 54.4 | **62.0** | **46.2** | **54.1** | **36.2** | **33.0** | **53.0** | **56.8** |

## Setup

The code runs on one node with 4 GPUs. The reported run used 4× B300 and took about 8 hours.

```bash
# 1. Simulator: RoboLab on Isaac Sim 5.1 / Isaac Lab 2.3
cd robolab && uv sync --extra isaac51 && uv pip install -e ../openpi/packages/openpi-client && cd ..
scripts/get_assets.sh                 # RoboLab scene and object assets (git LFS, ~7 GB)

# 2. Training environment: RLinf and openpi on top of the RoboLab environment
scripts/setup_train_env.sh

# 3. Policy server for evaluation: openpi
cd openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && cd ..

# 4. Paths, then the base checkpoint: π0.5 DROID joint-position, downloaded and converted to PyTorch
cp mosar.env.example mosar.env
scripts/convert_ckpt.sh
```

## Usage

```bash
scripts/train.sh                          # 15 iterations on GPUs 0-3 → runs/mosar/
scripts/export.sh runs/mosar 15           # RLinf checkpoint → openpi checkpoint
scripts/eval.sh runs/mosar/export_s15 trained
scripts/eval.sh runs/mosar/export_s15 unseen
python3 scripts/score.py runs/eval/*.tsv  # results table
```

- **Evaluation:** layout seeds 7–10.
  - `trained` runs 10 prompts × 8 trials per task.
  - `unseen` runs 25 prompts × 4 trials per task.
- **Base model:** `scripts/eval.sh base trained` evaluates the π0.5 base model.

## Repository structure

```
configs/mosar_robolab.yaml   training configuration of the reported run
data/                        prompt sets: teacher / training / held-out paraphrases per task
mosar/                       MOSAR glue: RoboLab environment for RLinf, prompt assignment, export
  sitecustomize.py           installs the RoboLab environment and layout hooks in every Ray worker
  eval_site/                 the same hooks for the evaluation client
RLinf/                       RLinf with the MOSAR actor
  rlinf/workers/actor/fsdp_actor_worker.py   multi-student OPSD, task weights, alternating updates
openpi/                      openpi (π0.5 model and policy server)
robolab/                     RoboLab with per-environment layouts and per-environment prompts
scripts/                     setup, train, export, evaluate, score
```

## Acknowledgements

MOSAR builds on [RLinf](https://github.com/RLinf/RLinf), [openpi](https://github.com/Physical-Intelligence/openpi)
and [RoboLab](https://github.com/NVlabs/RoboLab). Each keeps its own license in its directory.
