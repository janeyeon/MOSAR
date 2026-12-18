# SPDX-License-Identifier: Apache-2.0
"""RLinf 용 RoboLab 환경 어댑터.

RoboLab 은 IsaacLab(`ManagerBasedRLEnv`) 위에 올라가 있어서 RLinf 의 IsaacLab 경로를
거의 그대로 쓸 수 있다. 이 파일이 채우는 건 두 층이다.

1. :class:`RoboLabRLEnv` — **학습 프로세스 쪽**. `rlinf.envs.isaaclab.IsaaclabBaseEnv`
   를 상속해 chunk 실행/auto-reset/metric 집계를 그대로 물려받고, 시뮬 생성과
   관측 변환만 RoboLab 용으로 바꾼다.
2. :class:`_RoboLabBackend` — **Isaac 서브프로세스 쪽**. RoboLab 의 평가용 semantic
   (성공한 env 를 얼려 두기)을 RL semantic (성공하면 보상 주고 즉시 리셋)으로 바꾼다.

## RoboLab 평가 env 를 RL 에 그대로 쓰면 안 되는 이유

`RobolabEnv._reset_idx` 는 **stepping 중에는 리셋하지 않고 env 를 얼린다**(평가에서는
에피소드가 끝난 env 가 최종 상태를 유지해야 결과를 뽑을 수 있다). RL 은 반대로 끝나면
바로 다시 시작해야 한다. 백엔드가 리셋 직전에 `_has_stepped` 를 잠시 내려 정상 리셋
경로를 타게 하고, 얼린 표시와 결과 기록을 해당 env 만 지운다.

## 보상

RoboLab 태스크에는 shaping 보상이 없다(termination 만 있다). 그래서 보상은
**성공 종료 시 1회 +1** 이다 — `termination_manager.terminated` 는 `time_out` 을
제외한 성공 항만 잡는다(`RobolabEnv` 가 성공 판정에 쓰는 것과 같은 신호).
성공 후 env 가 얼려진 상태에서도 조건은 계속 참이라 매 스텝 보상이 또 나갈 수 있어
`_rewarded` 마스크로 에피소드당 한 번만 준다.

## 관측

정책이 평가 때 보는 것과 **바이트 단위로 같아야** SFT/base 체크포인트가 의미를 갖는다.
`policies/pi0_family/client.py` 가 하는 일을 그대로 한다:

    over_shoulder_left_camera → resize_with_pad 224x224 → observation/image
    wrist_cam                 → resize_with_pad 224x224 → observation/wrist_image
    arm_joint_pos(7) + gripper_pos(1)                   → observation/state

`resize_with_pad` 는 openpi_client 의 numpy 판과 같은 결과를 내는 torch 판을 쓴다
(GPU 에서 배치로 처리해야 롤아웃이 CPU 왕복에 묶이지 않는다). 두 구현이 실제로 같은지는
`smoke_test.py --check-resize` 가 검증한다.
"""

from __future__ import annotations

import copy
import pathlib

import numpy as np
import torch
import os   # ⚠ 이 파일은 그동안 모듈 수준 import os 가 없었다(__init__ 안 지역 import 만). _make_env_function 이 쓴다 (2026-09-19)
from omegaconf import open_dict

from rlinf.envs.isaaclab.isaaclab_env import IsaaclabBaseEnv

from opsd_rl.image_utils import resize_with_pad_torch
from opsd_rl.perturb import resolve as resolve_perturb
from opsd_rl import prompt_assign as _prompt_assign   # multi-prompt: 회차별 배정 파일 (2026-09-19)


# RoboLab 태스크 정의에 있는 지시문 변형. 정책 프롬프트와 시뮬 양쪽이 **같은 문자열**을
# 써야 해서 여기에 옮겨 둔다(시뮬은 서브프로세스라 부모가 값을 직접 못 읽는다).
#   vague 는 언어 접지를 어렵게 만드는 축이다 — 같은 씬에서도 무엇을 하라는지가
#   덜 명시적이라 정책이 더 자주 틀린다. 난이도를 올리는 손잡이 중 하나(2026-08-12 지시).
def _load_task_table() -> dict:
    """RoboLab 태스크 120개의 지시문·길이·속성 표.

    `opsd_rl/task_instructions.json` 은 RoboLab 의 태스크 정의에서 뽑아 둔 것이다
    (`tools` 없이 재생성하려면 README 참조). 시뮬은 서브프로세스라 부모가 env_cfg 를
    직접 못 읽으므로, 정책 프롬프트를 정하려면 이 표가 필요하다.
    """
    import json

    f = pathlib.Path(__file__).with_name("task_instructions.json")
    return json.loads(f.read_text()) if f.is_file() else {}


TASK_TABLE = _load_task_table()

INSTRUCTIONS = {
    "BananasInBinThreeTotalTask": {
        "default": "Make sure there are 3 (three) bananas in the grey bin.",
        "vague": "3 bananas in the bin",
        "specific": ("In addition to bananas in the bin, add one more banana to the grey bin "
                     "until there are exactly three bananas inside"),
    },
    "BowlStackingRightOnLeftTask": {
        "default": "Stack the right bowl on the left bowl",
        "vague": "Stack the right bowl on the left",
        "specific": ("Pick up the bowl to the right of the robot and place it on top of the "
                     "bowl to the left of the robot"),
    },
}


# ────────────────────────────────────────────── Isaac 서브프로세스 쪽 백엔드
# ── 그리퍼 이진화 (2026-09-22 23:5x). 평가 클라이언트(RoboLab policies/pi0_family/client.py `_postprocess_chunk`)는
#   매 청크 그리퍼 명령을 (>0.5 → 1, 아니면 0)으로 이진화해 env 에 넣는다. 이 래퍼는 지금까지 정책의 연속값을 그대로 넣었다 —
#   **학습과 평가의 행동 공간이 달랐다.** Bowl(그릇 테두리 파지·놓기 판정)은 반쯤 닫힌 그리퍼로는 못 잡고 못 놓아
#   학습 롤아웃 ~10% vs 평가 ~38% 로 갈렸다(노이즈·배치·문장·한도·렌더·LoRA 는 전부 실측 배제).
#   OPSD_GRIPPER_BINARIZE=1 이면 평가와 같은 규칙으로 마지막 차원(그리퍼)을 0/1 로 만든다. 기본 0 = 종전 동작.
_GRIP_BIN = False
_grip_logged = {"n": 0}

def _binarize_gripper(action):
    """action[..., -1] ← (action[..., -1] > 0.5). 텐서/ndarray 모두. 처음 두 번만 로그."""
    return action

class _RoboLabBackend:
    """RoboLab 평가 env 를 RL semantic 으로 감싼다. **서브프로세스 안에서만 산다.**

    `rlinf.envs.isaaclab.venv._torch_worker` 가 요구하는 인터페이스는
    ``.device`` / ``reset(seed, env_ids)`` / ``step(action)`` / ``close()`` 뿐이다.
    """

    def __init__(self, env, task: str, instruction: str, success_reward: float = 1.0,
                 stats_path: str | None = None):
        self.env = env
        self.task = task
        self.instruction = instruction
        self.success_reward = float(success_reward)
        self.device = env.device
        self._rewarded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # 에피소드별 결과 기록 파일. 태스크 8종을 섞어 돌리면 RLinf 지표는 **평균**만 주므로
        # 어떤 태스크가 죽어 평균을 누르는지 안 보인다. 여기서 태스크별로 남긴다.
        self._stats_path = stats_path
        self._prev_done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    # -- 내부 --------------------------------------------------------------
    def _unfreeze(self, env_ids=None):
        """평가용 '얼림' 상태를 해제한다. 리셋 대상 env 만 건드린다."""
        e = self.env
        if env_ids is None:
            e._frozen_envs[:] = False
            e._pre_step_frozen[:] = False
            e._env_results.clear()
            e._env_term_step.clear()
            self._rewarded[:] = False
        else:
            ids = torch.as_tensor(env_ids, device=e.device).reshape(-1)
            e._frozen_envs[ids] = False
            e._pre_step_frozen[ids] = False
            for i in ids.tolist():
                e._env_results.pop(i, None)
                e._env_term_step.pop(i, None)
            self._rewarded[ids] = False

    # -- venv 인터페이스 ----------------------------------------------------
    def reset(self, seed=None, env_ids=None):
        e = self.env
        self._unfreeze(env_ids)
        # `_has_stepped` 를 내려야 `RobolabEnv._reset_idx` 가 '얼리기' 대신 진짜
        # 리셋 경로를 탄다. 스텝 이력 자체는 리셋 뒤에 복구한다.
        prev = e._has_stepped
        e._has_stepped = False
        try:
            obs, info = e.reset(seed=seed, env_ids=env_ids)
        finally:
            e._has_stepped = prev
        return obs, info

    def step(self, action):
        """액션이 [N, dim] 이면 1스텝, **[N, C, dim] 이면 청크 C 스텝을 여기서 다 돈다.**

        왜 청크를 여기서 도는가 (2026-08-12)
            원래는 부모(랭크 프로세스)가 1스텝씩 보내고 관측을 돌려받기를 15번 반복했다.
            그런데 RLinf 는 **청크의 마지막 관측만 쓴다**(`env_worker`: obs_list[-1]).
            즉 왕복 15번 중 14번은 만들어서 버리는 관측을 실어 나른 것이다.
            여기서 다 돌면 왕복이 1번이 되고, 부모의 `_wrap_obs`(GPU 리사이즈)도 1번만 돈다.
            보상·종료 플래그는 스텝마다 필요하지만 [N] 크기라 실어 나르는 비용이 없다.
        """
        if not getattr(self, "_step_logged", False):
            shp = tuple(action.shape) if torch.is_tensor(action) else type(action).__name__
            print(f"[opsd-rl] 자식 step() 최초 호출: shape={shp} "
                  f"액션차원={self.env.action_manager.total_action_dim}", flush=True)
            self._step_logged = True
        # ⚠ 액션은 numpy 로 도착한다(_step_once 주석 참조). 텐서 변환을 청크 분기
        #   **앞**에서 해야 한다 — is_tensor 가드 때문에 numpy 청크가 분기를 건너뛰고
        #   단일스텝 경로로 떨어져 "expected 8, received 15" 로 죽었다
        #   (2026-08-12 원인 = 2026-08-19 재현으로 확정).
        if not torch.is_tensor(action):
            action = torch.as_tensor(np.asarray(action))
        if action.ndim == 3:
            # ⚠ 축 순서를 가정하지 않는다. [N, C, dim] 로 오는 줄 알고 `action[:, i]` 로
            #   잘랐다가 실제로는 다른 배치여서 IsaacLab 이
            #   "Invalid action shape, expected: 8, received: 15" 로 죽었다(2026-08-12).
            #   **액션 차원이 몇인지는 env 가 안다** → 그걸로 어느 축이 액션인지 정한다.
            adim = self.env.action_manager.total_action_dim
            if action.shape[-1] == adim:
                steps = [action[:, i] for i in range(action.shape[1])]      # [N, C, dim]
            elif action.shape[1] == adim:
                steps = [action[:, :, i] for i in range(action.shape[2])]   # [N, dim, C]
            else:
                raise ValueError(
                    f"청크 액션 축을 못 찾았다: shape={tuple(action.shape)}, 액션 차원={adim}"
                )
            if not getattr(self, "_layout_logged", False):
                print(f"[opsd-rl] 청크 액션 {tuple(action.shape)} → 스텝 {len(steps)}개, "
                      f"스텝당 {tuple(steps[0].shape)} (액션 차원 {adim})")
                self._layout_logged = True

            rewards, terms, truncs = [], [], []
            obs = info = None
            for a in steps:
                obs, r, te, tr, info = self._step_once(a)
                rewards.append(r); terms.append(te); truncs.append(tr)
            return (
                obs,
                torch.stack(rewards, dim=1),   # [N, C]
                torch.stack(terms, dim=1),
                torch.stack(truncs, dim=1),
                info,
            )
        return self._step_once(action)

    def _step_once(self, action):
        # ⚠ 액션이 **numpy 로 온다.** openpi 의 출력 변환(`DroidOutputs`)이 numpy 를
        #   돌려주기 때문인데, IsaacLab 은 `action.to(device)` 를 호출하므로 그대로
        #   넣으면 `AttributeError: 'numpy.ndarray' object has no attribute 'to'` 로
        #   env 워커 하나가 죽고, 부모는 obs_queue 에서 영원히 기다린다(전체 정지).
        #   2026-08-12 실측 사고. 여기서 텐서로 맞춰 준다 — 상위 어디서 바뀌든 안전하게.
        if not torch.is_tensor(action):
            action = torch.as_tensor(np.asarray(action))
        action = action.to(device=self.env.device, dtype=torch.float32)

        action = _binarize_gripper(action)
        obs, _raw_reward, terminated, truncated, info = self.env.step(action)

        # 보상 = 성공 종료 1회 +1. `terminated` 는 time_out 을 뺀 성공 항이다.
        # 얼린 env 에서도 조건이 계속 참이라 중복 지급을 마스크로 막는다.
        success_now = terminated & (~self._rewarded)
        self._rewarded |= terminated
        reward = success_now.to(torch.float32) * self.success_reward

        # 이번 스텝에 끝난 에피소드를 태스크별로 기록한다(성공=terminated, 실패=truncated).
        if self._stats_path is not None:
            done = terminated | truncated
            if done.any():
                succ = int(terminated.sum().item()); tot = int(done.sum().item())
                try:
                    with open(self._stats_path, "a") as f:
                        f.write(f"{self.task}\t{succ}\t{tot}\n")
                except Exception:
                    self._stats_path = None   # 기록 실패가 학습을 막지 않게 한다

        if isinstance(info, dict):
            info = dict(info)
            info["success"] = terminated.clone()
        return obs, reward, terminated, truncated, info

    def close(self):
        self.env.close()


def _make_robolab_env_fn(
    task: str,
    num_envs: int,
    seed: int,
    perturb: str,
    perturb_seed: int,
    instruction_type: str,
    cam_h: int,
    cam_w: int,
    rendering_type: str,
    success_reward: float,
    render_interval: int,
    stats_path: str,
):
    """서브프로세스에서 실행될 env 생성 함수를 만든다(cloudpickle 로 전달된다).

    ⚠ 여기서 하는 모든 import 는 **서브프로세스 안에서** 일어나야 한다. 학습
    프로세스에 IsaacSim 을 올리면 GPU 메모리와 kit 확장이 통째로 중복된다.
    """

    def make_env_robolab():
        import os

        os.environ.pop("DISPLAY", None)  # GLX 오류 방지(헤드리스 강제)

        # perturbation 은 **env_cfg 를 만들기 전에** 환경변수로 올라와 있어야 한다.
        # (`runtime._opsd_eval_perturb` 가 cfg 조립 시점에 읽는다)
        for k, v in resolve_perturb(perturb, task=task, seed=perturb_seed).items():
            os.environ[k] = v
        os.environ["ROBOLAB_CAM_H"] = str(cam_h)
        os.environ["ROBOLAB_CAM_W"] = str(cam_w)
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        os.environ.setdefault("PYTORCH_JIT", "0")  # B300 에서 JIT 가 죽는다

        import cv2  # noqa: F401  — isaaclab 보다 먼저 import (RoboLab run.py 규칙)
        from isaaclab.app import AppLauncher

        sim_app = AppLauncher(headless=True, enable_cameras=True, kit_args='').app

        import robolab.constants  # noqa: F401
        from robolab.core.environments.runtime import create_env

        # ── 렌더를 **청크 경계에만** 하도록 정렬한다 (render_interval > 0 일 때).
        #
        # 왜: RLinf 는 청크의 마지막 관측만 쓴다(`env_worker.py`: extracted_obs = obs_list[-1]).
        #     그런데 RoboLab 은 매 제어 스텝마다 카메라 2대를 렌더한다
        #     (`base.py`: sim.render_interval = 8 = decimation). 청크가 15면
        #     **15장 렌더해서 1장만 쓰는 셈**이다. 롤아웃이 epoch 의 93%인데 그 안에서
        #     렌더가 지배적이므로, 여기가 가장 큰 낭비다.
        #
        # 정렬: physics dt=1/120, decimation=8 → 제어 스텝 = 8 physics step.
        #       render_interval = 8 x 15 = 120 이면 **15 제어 스텝마다 = 청크 경계마다**
        #       렌더가 떨어진다. 청크의 마지막 스텝에서 프레임이 새로 만들어지므로
        #       정책이 보는 그림은 지금과 같다. 중간 14 스텝의 관측은 낡지만 **쓰이지 않는다.**
        #
        # ⚠ 청크 길이(15)와 decimation(8)이 바뀌면 이 값도 같이 바꿔야 정렬이 유지된다.
        #   정렬이 깨지면 정책이 최대 14 스텝 낡은 그림을 보게 되어 **조용히 성능이 떨어진다.**
        if render_interval and render_interval > 0:
            from robolab.core.environments.base import RobolabDefaultEnvCfg

            _orig_post_init = RobolabDefaultEnvCfg.__post_init__

            def _post_init_with_render_interval(self, _orig=_orig_post_init, _ri=render_interval):
                _orig(self)
                self.sim.render_interval = _ri

            RobolabDefaultEnvCfg.__post_init__ = _post_init_with_render_interval
            print(f"[opsd-rl] render_interval={render_interval} (청크 경계에만 렌더)")
        from robolab.registrations.droid.auto_env_registrations_jointpos import (
            auto_register_droid_envs,
        )

        # jointpos 판 등록기를 써야 액션이 **관절 위치 목표**로 들어간다.
        # 속도판 등록기를 쓰면 pi0.5 jointpos 체크포인트가 전 셀 0% 가 된다.
        auto_register_droid_envs(task=[task])

        env, env_cfg = create_env(
            task,
            device="cuda:0",
            seed=seed,
            num_envs=num_envs,
            instruction_type=instruction_type,
            policy="pi05",
            rendering_mode=rendering_type,
        )
        instruction = getattr(env_cfg, "instruction", "")
        print(f"[opsd-rl] task={task} num_envs={num_envs} instruction={instruction!r}")
        return _RoboLabBackend(env, task, instruction, success_reward, stats_path), sim_app

    return make_env_robolab


# ─────────────────────────────────────────────────── RLinf 학습 프로세스 쪽
def _mixed_itype(seed_offset: int, n_tasks: int) -> str:
    """instruction_type=mixed 의 인스턴스별 유형. 태스크 배정(seed_offset % n)은 그대로, 바퀴(seed_offset // n)의 홀짝으로 정한다.
    n=4 → 인스턴스 0-3 vague, 4-7 specific, 8-11 vague, … 태스크마다 두 유형이 번갈아 붙는다.

    ⚠ **비율은 바꿀 수 없다 — 50:50 고정이다.** 2026-09-18 에 `OPSD_MIX_SPEC_FRAC` 으로 0.75 를 주려다
      실패했다. 이유는 구조다:
        · `instruction_type` 은 **인스턴스 생성 시 하나의 값**으로 들어가고 그 안의 16 env 가 전부 공유한다.
          env 단위로 나눌 수 없다.
        · 이 설정은 인스턴스가 **8개**(seed_offset 0..7)이고 과제가 4개다 → **과제당 인스턴스 2개**.
        · 따라서 과제당 표현 가능한 specific 비율은 **0 / 0.5 / 1** 뿐이다. 0.75 는 반올림되어 1 이 되고,
          그러면 그 과제에 vague 가 **하나도 없어** joint 자기증류가 성립하지 않는다(교사·학생이 같은 배치에
          있어야 한다). 실제로 그렇게 돌아 회차 1 을 버렸다.
      비율을 바꾸려면 **인스턴스 수를 늘려야 한다**(예: 16개 → 과제당 4개 → 0.25 단위). 그건 `total_num_envs`
      와 롤아웃 구조를 같이 건드리는 변경이라 별도 작업이다.
    ⚠ 교훈: 이 함수의 정의역은 **인스턴스 인덱스(0..7)** 이지 env 인덱스(0..127)가 아니다.
      env 인덱스로 시험해서 13항목이 전부 통과했지만 정의역이 틀려 **전부 무의미**했다.
    """
    n = max(1, int(n_tasks))
    return ("vague", "specific")[(int(seed_offset) // n) % 2]

class RoboLabRLEnv(IsaaclabBaseEnv):
    """RLinf ``env_type: robolab``.

    yaml 의 ``init_params`` 로 받는 것:
      ``id``               RoboLab 태스크 이름 (예: ``BananasInBinThreeTotalTask``)
      ``task_description`` 정책에 넣을 지시문. 시뮬이 만든 값과 다르면 경고만 하고
                           **yaml 값을 쓴다** — 학습/평가 프롬프트를 사람이 고정할 수
                           있어야 하기 때문이다.
      ``perturb``          `opsd_rl.perturb` 프리셋 이름
      ``perturb_seed``     perturbation 시드(워커마다 다르게 주면 배치가 더 다양해진다)
      ``cam_h`` / ``cam_w``  RoboLab 카메라 해상도(평가와 같은 360x640)
      ``rendering_type``   ``balanced`` 고정 — performance 는 그림자를 지워 성공률이
                           반토막 난다(util.md).
    """

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        # ── 멀티태스크: `init_params.id` 가 리스트면 **인스턴스마다 다른 태스크**를 준다.
        #
        # IsaacSim 프로세스 하나 = 씬 하나 = 태스크 하나다. 그래서 한 런에서 여러 태스크를
        # 돌리려면 env 인스턴스를 여러 개 띄우고 각각 다른 태스크를 줘야 한다.
        # RLinf 는 인스턴스마다 고유한 seed_offset 을 준다
        # (`env_worker.py`: seed_offset = rank * stage_num + stage_id) → 이걸 인덱스로 쓴다.
        # 인스턴스 수 = world_size(4) x pipeline_stage_num.
        #
        # PPO 업데이트는 모든 랭크의 데이터를 합쳐서 하므로, 한 gradient step 에
        # 여러 태스크가 섞여 들어간다 = 멀티태스크 RL.
        #
        # ⚠⚠ cfg 를 **제자리에서 고치면 안 된다.** RLinf 는 stage 루프에서
        #   `env_cls(cfg=env_cfg, ...)` 를 **같은 객체로** 반복 호출한다
        #   (env_worker.py `_setup_env_and_wrappers`). 제자리 수정하면 stage 0 이
        #   id 를 리스트 → 문자열로 바꿔 버리고, stage 1~3 은 아래 isinstance 검사에서
        #   "이미 문자열"로 판정돼 **배정을 통째로 건너뛴다** → 한 랭크의 인스턴스가
        #   전부 stage 0 과 같은 태스크가 된다.
        #   2026-08-13: 이것 때문에 13 태스크 중 **4개만**(랭크당 1개) 돌고 있었다.
        #   증상이 조용하다 — 로그에는 배정 줄이 랭크 수만큼만 찍혀서 "인스턴스가 아직
        #   기동 중"으로 오인하기 쉽다. 판별은 output/rl/task_stats/ 의 파일명으로 한다.
        task_ids = cfg.init_params.id
        # ── 혼합 지시문 (2026-09-17, joint 자기증류 팔): instruction_type=mixed 면 인스턴스 절반은 vague, 절반은 specific.
        #   태스크 배정(seed_offset % n)은 그대로 두고, **몇 바퀴째인가**(seed_offset // n) 의 홀짝으로 유형을 정한다 →
        #   인스턴스 0..n−1 vague, n..2n−1 specific. 8 인스턴스 × 4 태스크면 태스크마다 vague 16 env + specific 16 env.
        #   PPO 가 두 조건을 다 직접 올리고, 액터의 자기증류가 과제별로 성공률 높은 쪽을 교사로 삼는다(fsdp_actor_worker._opsd_joint_*).
        _itype_req = str(cfg.init_params.get("instruction_type", "default") or "default")
        _mixed = _itype_req in ("mixed", "vague+specific", "specific+vague")
        _n_tasks = 1 if isinstance(task_ids, str) else len(list(task_ids))
        if not isinstance(task_ids, str):
            task_ids = list(task_ids)
            chosen = task_ids[seed_offset % len(task_ids)]
            cfg = copy.deepcopy(cfg)   # ← 이 인스턴스 전용 사본. 원본의 리스트는 보존된다.
            with open_dict(cfg):
                cfg.init_params.id = chosen
                # 프롬프트도 그 태스크의 것으로 바꾼다(안 그러면 다른 태스크 지시문을 준다)
                cfg.init_params.task_description = None
            print(f"[opsd-rl] 인스턴스 {seed_offset}/{len(task_ids)} → 태스크 {chosen}")
        if _mixed:
            _itype = _mixed_itype(seed_offset, _n_tasks)
            if _n_tasks == 1:          # 리스트 분기가 안 돌았으면 여기서 사본을 만든다 — 원본 cfg 는 stage 루프에서 재사용된다
                cfg = copy.deepcopy(cfg)
            with open_dict(cfg):
                cfg.init_params.instruction_type = _itype
                cfg.init_params.task_description = None
            print(f"[opsd-rl] 인스턴스 {seed_offset} → 지시문 유형 {_itype} (mixed: {seed_offset}//{_n_tasks} 의 홀짝)")
            if seed_offset == 0 and total_num_processes < 2 * _n_tasks:
                print(f"[opsd-rl] ⚠ mixed 는 태스크마다 vague·specific 인스턴스가 하나씩 필요하다 — 인스턴스 {total_num_processes}개 "
                      f"< 2×태스크 {_n_tasks}. 일부 (태스크, 유형) 칸이 비어 자기증류 방향 판정이 한쪽 성공률만 보게 된다.")
            # 인스턴스가 태스크보다 적으면 **뒤쪽 태스크는 한 번도 학습되지 않는다.**
            # 배정이 seed_offset 결정론이라 재시작해도 같은 앞쪽 부분집합만 돈다 —
            # 조용히 넘어가면 "멀티태스크 RL 을 돌리는 중"이라고 착각하게 된다
            # (2026-08-13: stage 2 로 8/13 만 돌고 있었다). rank 0 에서만 한 번 찍는다.
            if seed_offset == 0 and total_num_processes < len(task_ids):
                missed = task_ids[total_num_processes:]
                print(
                    f"[opsd-rl] ⚠ 인스턴스 {total_num_processes}개 < 태스크 {len(task_ids)}개 — "
                    f"다음 {len(missed)}개는 **학습되지 않는다**: {', '.join(missed)}\n"
                    f"[opsd-rl]   인스턴스 = world_size x rollout.pipeline_stage_num 이다. "
                    f"최소 {len(task_ids)}개가 되게 stage 를 올리거나 태스크 목록을 줄여라."
                )

        # ⚠ **super().__init__ 보다 먼저** 준비해야 한다. 시뮬 생성(_make_env_function)이
        #   super() 안에서 일어나고 거기서 이 값을 읽는다(2026-08-13: 뒤에 뒀다가
        #   AttributeError 로 액터가 즉사했다).
        import os
        # 인스턴스 번호를 보존한다 — perturb_seed_per_instance 가 A 파트 시드를 인스턴스마다 다르게 주는 데 쓴다.
        self._seed_offset = int(seed_offset)
        # ── multi-prompt 자기증류 (2026-09-19, 브랜치 opsd/multi-prompt-sd)
        #   OPSD_MULTI_PROMPT=1 이면 이 인스턴스의 문장은 고정이 아니라 **회차마다** 액터가 쓴 배정 파일에서 온다.
        #   바꾸는 시점은 reset() 만 — 에피소드 중간에 문장이 바뀌면 그 에피소드의 로그가 두 프롬프트에 걸쳐 망가진다.
        #   env 별 리스트를 들고 리셋된 env 만 갱신하므로 관측의 task_descriptions 가 항상 에피소드 단위로 일관된다.
        # OPSD_PROMPT_ASSIGN_READ=1 (2026-09-22, jointall 다중 학생): 액터의 multi-prompt 경로(OPSD_MULTI_PROMPT)는 끈 채
        #   **배정 파일 읽기만** 켠다. joint 자기증류 경로가 교사/학생을 롤아웃 문장에서 되읽으므로 env 는 파일만 따르면 된다.
        self._mp_on = True
        self._mp_n_tasks = int(_n_tasks)
        self._mp_reader = _prompt_assign.Reader()
        _stats_dir = os.path.join(os.environ.get("MOSAR_RUN_DIR", "."), "task_stats")
        os.makedirs(_stats_dir, exist_ok=True)
        self._stats_path = os.path.join(_stats_dir, f"{cfg.init_params.id}_inst{seed_offset}.tsv")

        super().__init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)
        # yaml 의 task_description 이 비어 있으면 instruction_type 에 맞는 문장을 쓴다.
        # (`instruction_type=vague` 만 오버라이드해도 프롬프트가 같이 바뀌게 하기 위함)
        p = self.cfg.init_params
        if not p.get("task_description"):
            itype = p.get("instruction_type", "default")
            self.task_description = (
                INSTRUCTIONS.get(p.id, {}).get(itype)
                or TASK_TABLE.get(p.id, {}).get("instruction", {}).get(itype, "")
            )
            if not self.task_description:
                raise ValueError(f"지시문을 못 찾았다: task={p.id} instruction_type={itype}")
        print(f"[opsd-rl] 프롬프트: {self.task_description!r} "
              f"(instruction_type={p.get('instruction_type', 'default')})")
        # multi-prompt 의 env 별 현재 문장. 시작은 init 문장이고 첫 reset 에서 배정 파일이 덮는다.
        self._prompt_per_env = [self.task_description] * int(self.num_envs)
        self._mp_reset_count = [0] * int(self.num_envs)   # env 별 리셋 횟수 = 그 env 가 돌 롤아웃 회차
        if self._mp_on:
            print(f"[opsd-mp] 인스턴스 {self._seed_offset} multi-prompt 켬 — 배정 파일 {_prompt_assign.path()}", flush=True)

    # ── multi-prompt: reset 시점에만 배정 파일을 반영한다 ──────────────────────────────────
    def _mp_refresh_prompts(self, env_ids=None):
        """리셋되는 env 들의 문장을 정한다 — **액터가 쓴 배정 파일**에서 읽는다 (포켓 알고리즘, 2026-09-19 22:xx).

        포켓 이전에는 (회차, 인스턴스) 만으로 문장을 뽑을 수 있어 env 가 직접 계산했다. 포켓에서는 배정이
        측정에 따라 움직이는 상태(현직 교사·도전자 큐)에 달려 있어 env 가 알 수 없다 → 파일이 유일한 통로다.
        파일은 구조상 한 회차 늦지만(auto_reset 이 액터의 통계 처리보다 먼저다) 그건 승격이 한 회차 늦게
        반영된다는 뜻일 뿐이고, 점수 집계는 액터가 **실제 토큰**에서 문장을 되읽어 세므로 영향이 없다.
        자세한 근거는 opsd_rl/prompt_assign.py 상단.

        파일이 없거나 이 인스턴스 키가 없으면 `canon_assign` — 슬롯 A 정식 vague · 슬롯 B 정식 specific,
        즉 `full` 팔과 같은 배치로 떨어진다. 시작이 이상한 문장이 되는 경우를 없앤다.
        """
        if env_ids is None:
            idx = list(range(int(self.num_envs)))
            for i in idx:
                self._mp_reset_count[i] = 1          # 전체 리셋 = 첫 롤아웃 (회차 1)
        else:
            idx = [int(i) for i in (env_ids.tolist() if hasattr(env_ids, "tolist") else env_ids)]
            for i in idx:
                self._mp_reset_count[i] += 1         # 부분(auto) 리셋 = 다음 롤아웃
        _, assign = self._mp_reader.read()
        sent = assign.get(str(self._seed_offset))
        src = "파일"
        # GRPO P=4: 값이 **env 별 리스트**다(인스턴스 하나가 프롬프트 2개를 env 로 나눠 든다).
        # 문자열이면 종전대로 인스턴스 전체가 같은 문장 — 포켓 팔이 그 경로다.
        if isinstance(sent, list):
            if len(sent) < int(self.num_envs):
                print(f"[opsd-mp] ❌ 배정 리스트 {len(sent)} < env {self.num_envs} — 기본값으로 떨어진다", flush=True)
                sent = None
            else:
                for i in idx:
                    self._prompt_per_env[i] = sent[i]
                _u = sorted({sent[i] for i in idx})
                if _u != getattr(self, "_mp_last_logged_set", None):
                    self._mp_last_logged_set = _u
                    ep = self._mp_reset_count[idx[0]] if idx else 0
                    print(f"[opsd-mp] 인스턴스 {self._seed_offset} 리셋#{ep} env별 문장 "
                          + " | ".join(f"{x[:34]!r}" for x in _u), flush=True)
                return
        if not sent:
            if getattr(self, "_mp_registry", None) is None:
                self._mp_registry = _prompt_assign.load_registry()
            sent = _prompt_assign.canon_assign(self._mp_registry, 8, self._mp_n_tasks).get(
                self._seed_offset % 8)
            src = "기본값(정식)"
        if not sent:
            return                                   # 레지스트리도 없다 — init 문장을 그대로 쓴다
        for i in idx:
            self._prompt_per_env[i] = sent
        if sent != getattr(self, "_mp_last_logged_sent", None):
            self._mp_last_logged_sent = sent
            ep = self._mp_reset_count[idx[0]] if idx else 0
            print(f"[opsd-mp] 인스턴스 {self._seed_offset} 리셋#{ep} 문장 ← {src} {sent!r}", flush=True)

    def reset(self, seed=None, env_ids=None):
        if getattr(self, "_mp_on", False):
            self._mp_refresh_prompts(env_ids)      # super().reset 이 _wrap_obs 로 관측을 만들기 **전**에
        return super().reset(seed=seed, env_ids=env_ids)

    def _make_env_function(self):
        p = self.cfg.init_params
        # perturb_seed_per_instance (2026-09-05, base_ppo 에서 이식): pose<N>_perenv_train 의 A 파트 시드에
        # 인스턴스 번호를 더해 같은 태스크를 맡은 두 인스턴스가 똑같은 레이아웃 집합을 돌지 않게 한다.
        perturb_seed = int(p.get("perturb_seed", self.seed))
        if bool(p.get("perturb_seed_per_instance", False)):
            perturb_seed += self._seed_offset
            print(f"[opsd-rl] perturb_seed {p.get('perturb_seed')} + 인스턴스 {self._seed_offset} → {perturb_seed}")
        return _make_robolab_env_fn(
            task=p.id,
            num_envs=int(p.num_envs),
            seed=self.seed,
            perturb=p.get("perturb", "none"),
            perturb_seed=perturb_seed,
            instruction_type=p.get("instruction_type", "default"),
            cam_h=int(p.get("cam_h", 360)),
            cam_w=int(p.get("cam_w", 640)),
            rendering_type=p.get("rendering_type", "balanced"),
            success_reward=float(self.cfg.get("success_reward", 1.0)),
            # 0 이면 RoboLab 기본값(8, 매 제어 스텝 렌더)을 그대로 둔다.
            render_interval=int(p.get("render_interval", 0)),
            stats_path=self._stats_path,
        )

    def _record_metrics(self, step_reward, terminations, infos):
        """기본 지표에 **태스크별 성공률**을 얹는다.

        태스크 8종을 섞어 돌리면 `env/success_once` 는 8종 평균이라, 어떤 태스크가 0% 로
        평균을 누르는지 보이지 않는다. 인스턴스마다 자기 태스크 키를 하나 더 보고하면
        RLinf 가 키별로 합쳐 주므로(`merged.setdefault(key, []).append(value)`),
        그 키를 보고하는 인스턴스들만의 평균 = 그 태스크의 성공률이 된다.
        """
        infos = super()._record_metrics(step_reward, terminations, infos)
        try:
            infos["episode"][f"succ_{self.cfg.init_params.id}"] = infos["episode"]["success_once"]
        except Exception:
            pass   # 지표 하나 때문에 학습이 멈추면 안 된다
        return infos

    def chunk_step(self, chunk_actions):
        """청크를 **왕복 1번**으로 처리한다 (기본 구현은 스텝마다 왕복 15번).

        RLinf 기본 `IsaaclabBaseEnv.chunk_step` 은 `step()` 을 C번 부르고, 그때마다
        서브프로세스와 왕복하며 관측을 받아 `_wrap_obs`(리사이즈)까지 한다. 그런데
        소비자는 `obs_list[-1]` 만 쓴다. 여기서는 액션 [N, C, dim] 을 통째로 보내고
        **마지막 관측 + 스텝별 보상/종료**만 받는다.

        반환 형식은 기본 구현과 같아야 한다(env_worker 가 그 형태를 가정한다):
            (obs_list, chunk_rewards[N,C], chunk_terminations[N,C], chunk_truncations[N,C], infos_list)
        `obs_list` 는 마지막 관측 하나만 담은 리스트다 — 소비자가 `[-1]` 로 꺼내므로 같다.

        지표(elapsed_steps / success_once / return)는 기본 구현이 스텝마다 갱신하던 것을
        여기서 벡터화해 **같은 값**이 나오게 맞춘다.
        """
        fast = bool(self.cfg.init_params.get("fast_chunk", True))
        if not getattr(self, "_chunk_logged", False):
            print(f"[opsd-rl] chunk_step 진입: shape={tuple(chunk_actions.shape)} fast_chunk={fast}",
                  flush=True)
            self._chunk_logged = True
        if not fast:
            return super().chunk_step(chunk_actions)

        chunk = chunk_actions.shape[1]
        chunk_actions = _binarize_gripper(chunk_actions)
        obs, rewards, terms, truncs, infos = self.env.step(chunk_actions)  # 왕복 1번
        obs = self._wrap_obs(obs)                                          # 리사이즈 1번

        rewards = rewards.clone(); terms = terms.clone(); truncs = truncs.clone()

        # 스텝마다 elapsed_steps 가 1씩 늘며 max_episode_steps 로 truncation 이 걸린다.
        # 기본 구현과 같은 결과가 되도록 스텝별 elapsed 를 만들어 비교한다.
        base = self._elapsed_steps.unsqueeze(1)                     # [N,1]
        offs = torch.arange(1, chunk + 1, device=base.device).unsqueeze(0)  # [1,C]
        truncs = ((base + offs) >= self.cfg.max_episode_steps) | truncs
        self._elapsed_steps += chunk

        # _record_metrics 를 청크 전체에 대해 한 번에 (스텝별 누적과 결과가 같다)
        self.returns += rewards.sum(dim=1)
        self.success_once = self.success_once | (rewards > 0).any(dim=1)
        episode_info = {
            "success_once": self.success_once.clone(),
            "return": self.returns.clone(),
            "episode_len": self.elapsed_steps.clone(),
        }
        episode_info["reward"] = episode_info["return"] / episode_info["episode_len"]
        infos = {"episode": episode_info}

        past_terminations = terms.any(dim=1)
        past_truncations = truncs.any(dim=1)
        past_dones = past_terminations | past_truncations

        if self.ignore_terminations:
            infos["episode"]["success_at_end"] = past_terminations.clone()

        obs_list, infos_list = [obs], [infos]
        if past_dones.any() and self.auto_reset:
            obs_list[-1], infos_list[-1] = self._handle_auto_reset(
                past_dones, obs_list[-1], infos_list[-1]
            )

        if self.auto_reset or self.ignore_terminations:
            chunk_terminations = torch.zeros_like(terms)
            chunk_terminations[:, -1] = past_terminations
            chunk_truncations = torch.zeros_like(truncs)
            chunk_truncations[:, -1] = past_truncations
        else:
            chunk_terminations, chunk_truncations = terms, truncs

        return obs_list, rewards, chunk_terminations, chunk_truncations, infos_list

    def _wrap_obs(self, obs):
        """RoboLab 관측 → RLinf/openpi 관측.

        평가 클라이언트(`Pi0DroidJointposClient._extract_observation`)와 같은 카메라·
        같은 state 조립·같은 리사이즈를 쓴다. 하나라도 어긋나면 SFT 체크포인트가
        학습 때와 다른 분포를 보게 된다.
        """
        img = obs["image_obs"]
        proprio = obs["proprio_obs"]

        main = resize_with_pad_torch(img["over_shoulder_left_camera"], 224, 224)
        wrist = resize_with_pad_torch(img["wrist_cam"], 224, 224)

        joint = proprio["arm_joint_pos"].to(torch.float32)          # [N, 7]
        grip = proprio["gripper_pos"].to(torch.float32)             # [N, 1]
        if grip.ndim == 1:
            grip = grip.unsqueeze(-1)
        states = torch.cat([joint, grip], dim=-1)                   # [N, 8]

        if getattr(self, "_mp_on", False):
            tds = list(self._prompt_per_env)            # env 별 현재 문장 (reset 에서만 바뀐다)
        else:
            tds = [self.task_description] * self.num_envs
        # OPSD teacher-mix (2026-08-21): 앞쪽 β 비율의 env 는 **specific 지시문으로 행동**
        # (행동정책 μ=teacher). 학습측 tokenized_prompt 는 rollout worker 가 vague 로
        # 재작성해 π(vague)/μ(specific) off-policy PPO 가 된다. env 인덱스 기반이라
        # 에피소드 내내 배정이 안정적이다.
        import os as _os
        return {
            "main_images": main,
            "wrist_images": wrist,
            "states": states,
            "task_descriptions": tds,
        }
