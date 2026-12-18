# SPDX-License-Identifier: Apache-2.0
"""RL 용 openpi TrainConfig — pi0.5 DROID **jointpos** 규약을 RLinf 관측 키에 맞춘다.

RLinf 의 openpi 모델은 환경 관측을 이렇게 넘긴다(`openpi_action_model.obs_processor`):

    observation/image        ← env_obs["main_images"]     (H,W,3 uint8)
    observation/wrist_image  ← env_obs["wrist_images"]
    observation/state        ← env_obs["states"]          (관절 7 + 그리퍼 1 = 8)
    prompt                   ← env_obs["task_descriptions"]

반면 openpi 의 `droid_policy.DroidInputs` 는 `observation/exterior_image_1_left`,
`observation/joint_position`, `observation/gripper_position` 를 읽는다. RLinf 는
repack 단계를 쓰지 않으므로(`rlinf/models/embodiment/openpi/__init__.py` 에서
`repack_transforms = Group()` 로 비워 둔다) **여기서 키를 맞춘 입력 변환을 직접 쓴다.**
만들어 내는 결과(state 조립, 이미지 3장 구성, 마스크)는 DroidInputs 와 동일하다 —
그래야 서빙(`serve_policy.py` + `Pi0DroidJointposClient`)으로 잰 성공률과 같은 모델이
같은 입력을 본다.

액션 규약도 그대로 가져온다: **관절 7개는 델타, 그리퍼는 절대**
(`DeltaActions/AbsoluteActions(make_bool_mask(7, -1))`). 이걸 빼면 정책이 뱉는 값이
관절 위치 목표로 그대로 나가 팔이 튀고, 성공률이 0 이 된다.

`action_horizon` 은 **체크포인트마다 다르다**:
  - `pi05_droid_jointpos` (RL 시작점)  → 15
  - v11 SFT (`pi05_robolab`)           → 16
섞으면 청크 길이가 어긋나 조용히 성능이 깎인다. 그래서 config 를 두 개 둔다.
"""

from __future__ import annotations

import dataclasses

import einops
import numpy as np
import openpi.models.pi0_config as pi0_config
import openpi.transforms as _transforms
from openpi.models import model as _model
from openpi.policies import droid_policy
from openpi.training.config import AssetsConfig, DataConfig, SimpleDataConfig, TrainConfig


def _parse_image(image) -> np.ndarray:
    """DroidInputs 와 같은 규칙: float 이면 0-255 uint8 로, CHW 면 HWC 로."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class RoboLabRLInputs(_transforms.DataTransformFn):
    """RLinf 환경 관측 → pi0.5 모델 입력. `droid_policy.DroidInputs` 와 결과가 같다."""

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        # state 는 환경 어댑터에서 이미 [관절 7 | 그리퍼 1] 로 붙여 온다.
        # (DroidInputs 는 두 키를 받아 여기서 concat 한다 — 결과는 동일)
        state = np.asarray(data["observation/state"])

        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        match self.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
                images = (base_image, wrist_image, np.zeros_like(base_image))
                image_masks = (np.True_, np.True_, np.False_)
            case _model.ModelType.PI0_FAST:
                names = ("base_0_rgb", "base_1_rgb", "wrist_0_rgb")
                images = (base_image, np.zeros_like(base_image), wrist_image)
                image_masks = (np.True_, np.True_, np.True_)
            case _:
                raise ValueError(f"지원하지 않는 model type: {self.model_type}")

        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, image_masks, strict=True)),
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            prompt = data["prompt"]
            inputs["prompt"] = prompt.decode("utf-8") if isinstance(prompt, bytes) else prompt
        return inputs


def _robolab_data_config(asset_id: str) -> SimpleDataConfig:
    """`pi05_droid_jointpos` 와 같은 변환 묶음. 키만 RLinf 규약으로 바꾼 판이다."""
    mask = _transforms.make_bool_mask(7, -1)  # 관절 7 델타, 그리퍼 절대
    return SimpleDataConfig(
        assets=AssetsConfig(asset_id=asset_id),
        data_transforms=lambda model: _transforms.Group(
            inputs=[
                RoboLabRLInputs(model_type=model.model_type),
                _transforms.DeltaActions(mask),
            ],
            outputs=[
                _transforms.AbsoluteActions(mask),
                droid_policy.DroidOutputs(),  # 앞 8차원만 남긴다
            ],
        ),
        base_config=DataConfig(prompt_from_task=True),
    )


# ── RLinf 가 `actor.model.openpi.config_name` 으로 고르는 이름들 ─────────────
CONFIGS = [
    TrainConfig(
        # RL 시작점: 사전학습 pi0.5 DROID jointpos 판 (사용자 지시)
        name="pi05_robolab_rl",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=15),
        data=_robolab_data_config(asset_id="droid"),
    ),
]
