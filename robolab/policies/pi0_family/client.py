# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging

import numpy as np
from openpi_client import image_tools, websocket_client_policy

from robolab.eval.base_client import InferenceClient

logger = logging.getLogger(__name__)


class Pi0DroidJointposClient(InferenceClient):
    # Per-variant action horizons. One Pi0 server class serves multiple trained
    # variants; each has its own training-time action_horizon. Callers pass
    # ``policy_variant`` to select the right default, or override directly via
    # ``open_loop_horizon``.
    DEFAULT_HORIZONS: dict[str, int] = {
        "pi0": 10,
        "pi0_fast": 10,
        "paligemma": 10,
        "paligemma_fast": 10,
        "pi05": 15,
    }
    FALLBACK_HORIZON: int = 15

    def __init__(
        self,
        remote_host: str = "localhost",
        remote_port: int = 8000,
        open_loop_horizon: int | None = None,
        remote_uri: str | None = None,
        policy_variant: str = "pi05",
    ) -> None:
        super().__init__()
        if open_loop_horizon is None:
            open_loop_horizon = self.DEFAULT_HORIZONS.get(policy_variant, self.FALLBACK_HORIZON)
        self.open_loop_horizon = int(open_loop_horizon)
        self.policy_variant = policy_variant
        self._remote_uri = remote_uri
        self._remote_host = remote_host
        self._remote_port = remote_port
        self._display = remote_uri if remote_uri is not None else f"{remote_host}:{remote_port}"

        print(f"[{self.__class__.__name__}] Awaiting for server on {self._display} to be ready...")
        self.client = self._connect()
        print(f"[{self.__class__.__name__}] Connected to {self._display}.")

    def _connect(self, max_attempts: int = 18, wait_s: float = 10.0):
        """서버에 붙는다. **핸드셰이크 타임아웃은 재시도**한다 (2026-09-06, base_ppo 에서 이식).

        서버(serve_policy.py)는 단일 스레드라 한 클라이언트의 첫 추론(워밍업 수십 초)을 처리하는 동안 다른 클라이언트의
        핸드셰이크에 응답하지 못한다. 콜드 스타트 서버를 기다리던 셀들이 같은 순간 접속하면 한쪽이 websockets 기본
        open_timeout(10초)에 걸려 TimeoutError 로 셀 전체가 죽었다. 서버는 LISTEN 중이므로 잠시 뒤 다시 붙으면 된다. 최대 18×10초.
        """
        import time as _time

        for attempt in range(1, max_attempts + 1):
            try:
                if self._remote_uri is not None:
                    return websocket_client_policy.WebsocketClientPolicy(self._remote_uri)
                return websocket_client_policy.WebsocketClientPolicy(self._remote_host, self._remote_port)
            except (TimeoutError, OSError) as e:
                if attempt >= max_attempts:
                    raise
                print(f"[{self.__class__.__name__}] handshake to {self._display} failed ({e!r}); "
                      f"retry {attempt}/{max_attempts} in {wait_s:.0f}s")
                _time.sleep(wait_s)

    def _infer_with_retry(self, request: dict, max_retries: int = 3) -> dict:
        """Call server, reconnecting up to ``max_retries`` times on connection drop."""
        import websockets.exceptions

        for attempt in range(max_retries):
            try:
                return self.client.infer(request)
            except (
                websockets.exceptions.ConnectionClosedError,
                websockets.exceptions.ConnectionClosedOK,
                OSError,
            ) as e:
                if attempt + 1 >= max_retries:
                    raise
                logger.warning(
                    "[%s] Connection lost (%s), reconnecting (attempt %d/%d)...",
                    self.__class__.__name__, e, attempt + 1, max_retries,
                )
                self.client = self._connect()
                # Flush chunk cache so all envs re-request on next step
                self._chunks.clear()
                self._counters.clear()

    # ---- required hooks -----------------------------------------------

    def _extract_observation(self, raw_obs: dict, *, env_id: int = 0) -> dict:
        right_image = raw_obs["image_obs"]["over_shoulder_left_camera"][env_id].clone().detach().cpu().numpy()
        wrist_image = raw_obs["image_obs"]["wrist_cam"][env_id].clone().detach().cpu().numpy()

        robot_state = raw_obs["proprio_obs"]
        joint_position = robot_state["arm_joint_pos"][env_id].clone().detach().cpu().numpy()
        gripper_position = robot_state["gripper_pos"][env_id].clone().detach().cpu().numpy()

        return {
            "right_image": right_image,
            "wrist_image": wrist_image,
            "joint_position": joint_position,
            "gripper_position": gripper_position,
        }

    def _pack_request(self, extracted_obs: dict, instruction: str) -> dict:
        # OPSD 프롬프트 오버라이드 — opsd 팔 RoboLab(2026-09-13)에서 이식 (2026-09-24, goal-swap 평가용).
        #   OPSD_PROMPT_OVERRIDE = JSON {"<원래 지시문>": "<대체 지시문>", ..., "*": "<모든 지시문 뒤 접미어>"}
        #   **환경변수가 없으면 완전 무동작**이므로 기존 평가 경로에 영향이 없다.
        instruction = self._opsd_override(instruction)
        return {
            "observation/exterior_image_1_left": image_tools.resize_with_pad(
                extracted_obs["right_image"], 224, 224
            ),
            "observation/wrist_image_left": image_tools.resize_with_pad(
                extracted_obs["wrist_image"], 224, 224
            ),
            "observation/joint_position": extracted_obs["joint_position"],
            "observation/gripper_position": extracted_obs["gripper_position"],
            "prompt": instruction,
        }

    def _opsd_override(self, instruction: str) -> str:
        import os, json
        return instruction

    def _query_server(self, request: dict) -> dict:
        return self._infer_with_retry(request)

    def _unpack_response(self, response: dict) -> np.ndarray:
        return np.asarray(response["actions"])

    # ---- optional hooks -----------------------------------------------

    def _postprocess_chunk(self, chunk: np.ndarray) -> np.ndarray:
        chunk = chunk.copy()
        chunk[..., -1] = (chunk[..., -1] > 0.5).astype(chunk.dtype)
        return chunk

    def _build_visualization(self, extracted_obs: dict) -> np.ndarray:
        img1 = image_tools.resize_with_pad(extracted_obs["right_image"], 224, 224)
        img2 = image_tools.resize_with_pad(extracted_obs["wrist_image"], 224, 224)
        return np.concatenate([img1, img2], axis=1)


if __name__ == "__main__":
    import time

    import torch

    client = Pi0DroidJointposClient()
    fake_obs = {
        "image_obs": {
            "over_shoulder_left_camera": [torch.zeros((224, 224, 3), dtype=torch.uint8)],
            "wrist_cam": [torch.zeros((224, 224, 3), dtype=torch.uint8)],
        },
        "proprio_obs": {
            "arm_joint_pos": torch.zeros((1, 7), dtype=torch.float32),
            "gripper_pos": torch.zeros((1, 1), dtype=torch.float32),
        },
    }
    fake_instruction = "pick up the object"

    start = time.time()
    client.infer(fake_obs, 'pick up the object')  # warm up
    num = 20
    for _ in range(20):
        ret = client.infer(fake_obs, 'pick up the object')
        print(ret["action"].shape)
    end = time.time()

    print(f"Average inference time: {(end - start) / 20}")
