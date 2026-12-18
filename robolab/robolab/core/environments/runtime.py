# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Environment runtime utilities.

This module provides functions for creating and managing environment instances
at runtime, including environment creation, episode management, and
termination checking.
"""

import json
import logging
import os

import carb
import gymnasium as gym
import numpy as np
import omni.usd
from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg, ManagerBasedRLEnv

import robolab.constants
from robolab.constants import get_output_dir
from robolab.core.environments.config import parse_env_cfg
from robolab.core.environments.env import RobolabEnv
from robolab.core.events.utils import merge_events_cfg
from robolab.core.task.task import resolve_instruction

logger = logging.getLogger(__name__)

# Maps the user-facing --renderer choice to the Omniverse "/rtx/rendermode"
# carb value. "realtime" is IsaacLab's default; we leave it unset so behavior
# is unchanged and only override the carb setting for the path tracer.
_RENDERER_TO_RTX_MODE = {"realtime": "RaytracedLighting", "pathtracing": "PathTracing"}


def _apply_render_settings(env_cfg: ManagerBasedEnvCfg, renderer: str, rendering_mode: str | None) -> None:
    """Apply renderer mode and quality preset onto ``env_cfg.sim.render``.

    Must be called before the simulation context is created (i.e. before
    ``gym.make``/``RobolabEnv``), since :class:`isaaclab.sim.RenderCfg` is read
    when the RTX renderer is configured.

    Args:
        env_cfg: The environment config whose ``sim.render`` (a ``RenderCfg``) is mutated.
        renderer: ``"realtime"`` (RaytracedLighting, the default — applied as a no-op
            to preserve IsaacLab behavior) or ``"pathtracing"`` (PathTracing, which
            overrides the ``/rtx/rendermode`` carb setting).
        rendering_mode: Realtime quality preset (``"performance"``/``"balanced"``/
            ``"quality"``) or ``None`` to leave IsaacLab's default (``"balanced"``).
    """
    if renderer not in _RENDERER_TO_RTX_MODE:
        raise ValueError(f"Unknown renderer '{renderer}'; expected one of {list(_RENDERER_TO_RTX_MODE)}.")

    if rendering_mode is not None:
        env_cfg.sim.render.rendering_mode = rendering_mode

    # Record the renderer carb setting for both modes so env_cfg.json positively
    # logs which RTX renderer the run used. For "realtime" this matches IsaacLab's
    # default (its WAR already enforces "RaytracedLighting"), so it is behavior-
    # preserving; "pathtracing" is a genuine override.
    carb_settings = dict(env_cfg.sim.render.carb_settings or {})
    carb_settings["/rtx/rendermode"] = _RENDERER_TO_RTX_MODE[renderer]
    env_cfg.sim.render.carb_settings = carb_settings


def check_scene_valid(env: ManagerBasedEnv) -> bool:
    """
    Checks the scene has all the required fields for RoboLab.
    """
    if 'robot' not in env.scene.articulations.keys():
        raise ValueError("Scene entity 'robot' not found; Available articulations: " + str(list(env.scene.articulations.keys())))

    return True


def _opsd_eval_perturb(env_cfg):
    """OPSD: RoboLab **네이티브** 이벤트로 배치/카메라 perturbation 을 건다.

    env 변수가 없으면 아무것도 하지 않는다(기본 RoboLab 동작 그대로).

      OPSD_RAND_POSE=1        물체 초기 배치를 매 reset 마다 균일 랜덤화
                              (robolab.core.events.reset_pose.RandomizeInitPoseUniform)
        OPSD_POSE_OBJECTS     쉼표구분 대상 객체. 미지정이면 씬의 rigid object 전부
        OPSD_POSE_XY          반경(m), 기본 0.08 → x,y 각각 (-r, +r)
        OPSD_POSE_YAW         회전 폭(rad), 기본 0.5
      OPSD_RAND_CAM=<r>       카메라 포즈 균일 랜덤화(m)
                              (robolab.core.events.reset_camera.RandomizeCameraPoseUniform)
        OPSD_CAM_NAMES        쉼표구분, 기본 wrist_cam
      OPSD_EVAL_PERTURB       clutter2|clutter5 — 방해 객체 추가(RoboLab 이벤트가 아닌
                              씬 조작이라 별도 경로)
      OPSD_EVAL_AVOID, OPSD_EVAL_SEED

    **teacher 수집**은 RAND_POSE 를 켠다(배치 다양성 확보 = 궤적 암기 방지).
    **student replay** 는 RAND_POSE 를 끈다 — 기록된 초기상태를 복원해야 teacher 행동과
    정렬이 유지되기 때문이다. student 쪽은 카메라/조명/배경/clutter 만 건다.
    """
    import os as _os

    evs = []
    try:
        # ── 직접 배치 지터 (기본 경로) ───────────────────────────────
        # RoboLab 의 RandomizeInitPoseUniform 이벤트는 torch 전역 RNG 를 쓰는데,
        # cfg.seed 를 바꿔도 샘플이 동일하게 나왔다(2026-08-04 실측: 시드 3000/3001/
        # 3002 에서 물체 좌표가 소수점까지 같음). 그래서 이벤트에 의존하지 않고
        # **env_cfg 의 init_state.pos 를 직접 흔든다** — clutter 배치와 같은 방식이라
        # 검증된 경로이고, env_cfg.json 에 값이 남아 사후 확인도 된다.
        import random as _random
        sd = int(_os.environ.get("OPSD_POSE_SEED", "0"))
        rng = _random.Random(sd)
        names = [n for n in [''] if n]
        if not names:
            names = [n for n in dir(env_cfg.scene)
                     if not n.startswith("_")
                     and getattr(getattr(env_cfg.scene, n, None), "init_state", None) is not None
                     and n not in ("robot", "table", "scene", "dome_light", "sphere_light")]
        moved = {}
        for nm in sorted(names):
            a = getattr(env_cfg.scene, nm, None)
            pos = getattr(getattr(a, "init_state", None), "pos", None)
            if not pos or len(pos) != 3:
                continue
            dx, dy = rng.uniform(-0.0, 0.0), rng.uniform(-0.0, 0.0)
            a.init_state.pos = (pos[0] + dx, pos[1] + dy, pos[2])
            moved[nm] = [round(pos[0] + dx, 4), round(pos[1] + dy, 4)]
        print(f"[OPSD] POSE_JITTER seed={sd} ±{0.0}m -> {moved}")
        print("[OPSD] POSE_CENTER 0 — 중심 이동 없음, 이벤트만 사용")
        # ⚠ 2026-09-04 버그 수정 — 이벤트 항의 **이름**이 실행 순서를 정한다.
        #   EventManager 는 `cfg.__dict__.items()` 순서로 term 을 돌리고, 실측한
        #   순서는 randomize_init_pose(0) → reset(1) 이었다. 즉 랜덤화를 적용한
        #   **직후 base 의 reset(=reset_scene_to_default)이 전부 기본값으로 되돌려**
        #   이벤트가 완전한 no-op 이었다. 2026-08-04 의 "cfg.seed 를 바꿔도 샘플이
        #   동일하다"는 관측은 RNG 문제가 아니라 이 덮어쓰기의 증상이었다.
        #   (2026-09-04 실측: pose7 이벤트만 켠 12 에피소드가 σ 0.00cm, 1/12 상이)
        #   → 이름을 `reset` 보다 사전순 뒤로 보내 reset 이 먼저 돌게 한다.
        from isaaclab.managers import EventTermCfg as _EventTerm
        from robolab.core.events.reset_pose import reset_pose_uniform
        objs = [o for o in [''] if o]
        if not objs:
            objs = [n for n in dir(env_cfg.scene)
                    if not n.startswith("_")
                    and getattr(getattr(env_cfg.scene, n, None), "init_state", None) is not None
                    and n not in ("robot", "table", "scene", "dome_light", "sphere_light")]
        evs.append({"reset_pose_randomize": _EventTerm(
            func=reset_pose_uniform, mode="reset",
            params={"pose_range": {"x": (-0.07, 0.07), "y": (-0.07, 0.07), "yaw": (-0.5, 0.5)},
                    "velocity_range": {}, "asset_cfg": objs,
                    "collision_margin": 0.02, "max_retries": 100})})
        print(f"[OPSD] RAND_POSE on: objects={objs} xy=±{0.07} yaw=±{0.5} "
              f"margin={0.02} (term=reset_pose_randomize, reset 뒤에 실행)")

        for e in evs:
            env_cfg.events = merge_events_cfg(env_cfg.events, e)
    except Exception as e:
        print(f"\033[91m[OPSD] perturbation FAILED ({e!r}) — 조건이 걸리지 않은 채 실행됩니다\033[0m")


def create_env(scene: str | ManagerBasedEnvCfg,
               device="cuda:0",
               seed=0,
               num_envs=1,
               env_spacing=None,
               eye=None,
               lookat=None,
               use_fabric=True,
               events=None,
               instruction_type="default",
               policy=None,
               renderer="realtime",
               rendering_mode=None,
    ):
    """
    Creates and initializes a gym environment for the specified scene. Supported types: str, ManagerBasedEnvCfg.
    Example use:
        env_cfg = BananaEnvCfg()
        env = create_env(scene=env_cfg, device="cuda:0", num_envs=1, use_fabric=True)

        env=create_env(scene="BananaEnv", device="cuda:0", num_envs=1, use_fabric=True)

        # With a variation event (example: camera pose variation)
        from robolab.core.events.reset_camera import reset_camera_pose_uniform
        from isaaclab.managers import EventTermCfg as EventTerm
        env, env_cfg = create_env(
            scene="BananaEnv",
            events={
                "reset_camera": EventTerm(
                    func=reset_camera_pose_uniform,
                    mode="reset",
                    params={
                        "camera_names": ["over_shoulder_left_camera"],
                        "pose_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
                    }
                )
            }
        )

        # Or using the configclass helper
        from robolab.core.events.reset_camera import RandomizeCameraPoseUniform
        events = RandomizeCameraPoseUniform.from_params(
            cameras=["over_shoulder_left_camera"],
            pose_range={"x": (-0.05, 0.05), "y": (-0.05, 0.05)}
        )
        env, env_cfg = create_env(scene="BananaEnv", events=events)

    Args:
        scene (str, ManagerBasedEnvCfg): The scene name, or environment configuration
        device: The device to run the environment on (e.g., 'cuda', 'cpu')
        num_envs (int, optional): Number of environments to spawn. Defaults to 1.
        use_fabric (bool, optional): Whether to use fabric for physics simulation. Defaults to True.
        events: Event configuration to add to the environment. Can be:
            - A dict of {event_name: EventTerm} (automatically converted to configclass)
            - A configclass instance with EventTerm attributes
        instruction_type: Which instruction variant to use when the task defines
            instruction as a dict (e.g., "default", "vague", "specific"). Ignored
            when instruction is a plain string. Defaults to "default".
        policy: Policy backend name (e.g., "pi0", "gr00t"). Stored on env_cfg
            so downstream code (e.g., run_episode) can read it.
        renderer: RTX renderer mode, "realtime" (RaytracedLighting, default) or
            "pathtracing" (PathTracing). Default preserves IsaacLab behavior.
        rendering_mode: Realtime quality preset ("performance"/"balanced"/"quality")
            or None to leave IsaacLab's default ("balanced").

    Raises:
        ValueError: If the scene type is not supported or environment creation fails

    Returns:
        tuple: (env, env_cfg) - The created environment instance and its configuration
    """
    env = None

    if isinstance(scene, str):
        # create a new stage
        omni.usd.get_context().new_stage()
        # reset the rtx sensors carb setting to False
        carb.settings.get_settings().set_bool("/isaaclab/render/rtx_sensors", False)

        try:
            # Initialize the env for current scene
            env_cfg = parse_env_cfg(
                scene,
                device=device,
                seed=seed,
                num_envs=num_envs,
                env_spacing=env_spacing,
                use_fabric=use_fabric,
                eye=eye,
                lookat=lookat,
            )

            env_cfg._instruction_variants = env_cfg.instruction
            env_cfg.instruction = resolve_instruction(env_cfg.instruction, instruction_type)

            # Configure the RTX renderer before the sim context is created.
            _apply_render_settings(env_cfg, renderer, rendering_mode)

            # Merge events into the environment configuration if provided
            # This preserves existing events (like reset_scene_to_default) while adding new ones
            if events is not None:
                env_cfg.events = merge_events_cfg(env_cfg.events, events)
                if robolab.constants.VERBOSE:
                    print(f"Merged events into environment configuration: {env_cfg.events}")

            # OPSD eval-time perturbation (env-gated; 미설정 시 완전 no-op).
            # student 학습 조건(clutter/시각 perturbation)에서의 성능을 일반 eval
            # 경로로도 재기 위한 훅. 렌더 설정 뒤·env 생성 전에 걸어야 적용된다.
            _opsd_eval_perturb(env_cfg)

            # Create new environment
            env = gym.make(scene, cfg=env_cfg).unwrapped
        except Exception:
            # Best-effort cleanup of partially-constructed env; always re-raise
            # so the caller sees the original traceback (don't wrap in
            # ValueError — that hides the root cause).
            if env is not None and hasattr(env, "_is_closed") and not env._is_closed:
                try:
                    env.close()
                except Exception:
                    logger.exception("env.close() failed during error cleanup")
            raise

    elif isinstance(scene, ManagerBasedEnvCfg):
        # create a new stage
        omni.usd.get_context().new_stage()
        # reset the rtx sensors carb setting to False
        carb.settings.get_settings().set_bool("/isaaclab/render/rtx_sensors", False)
        env_cfg = scene

        env_cfg._instruction_variants = env_cfg.instruction
        env_cfg.instruction = resolve_instruction(env_cfg.instruction, instruction_type)

        # Configure the RTX renderer before the sim context is created.
        _apply_render_settings(env_cfg, renderer, rendering_mode)

        # Merge events into the environment configuration if provided
        # This preserves existing events (like reset_scene_to_default) while adding new ones
        if events is not None:
            env_cfg.events = merge_events_cfg(env_cfg.events, events)
            if robolab.constants.VERBOSE:
                print(f"Merged events into environment configuration: {env_cfg.events}")

        _opsd_eval_perturb(env_cfg)

        env = RobolabEnv(env_cfg)
    else:
        raise ValueError(f"Unsupported scene type: {type(scene)}")

    if env is None:
        raise ValueError(f"Failed to create environment for scene {scene}")

    check_scene_valid(env)

    # disable control on stop
    env.sim._app_control_on_stop_handle = None  # type: ignore

    env.output_dir = get_output_dir()
    os.makedirs(env.output_dir, exist_ok=True)

    if policy is not None:
        env_cfg.policy = policy

    # Stamp the resolved renderer for run provenance (serialized into env_cfg.json).
    env_cfg.renderer = renderer

    from robolab.core.utils.print_utils import print_env_info
    env_name = scene if isinstance(scene, str) else env_cfg.__class__.__name__
    print_env_info(
        env_name=env_name,
        instruction=env_cfg.instruction,
        instruction_type=instruction_type,
        seed=env_cfg.seed,
        policy=policy or "",
        scene_name=env_cfg.scene.__class__.__name__,
        attributes=getattr(env_cfg, '_task_attributes', None),
    )

    # Save env_cfg as json for metadata
    with open(os.path.join(env.output_dir, "env_cfg.json"), "w") as f:
        json.dump(env_cfg.to_dict(), f, default=str)
        if robolab.constants.VERBOSE:
            print(f"Saved env_cfg to {os.path.join(env.output_dir, 'env_cfg.json')}")

    return env, env_cfg


def end_episode(env: ManagerBasedRLEnv):
    from robolab.core.logging.recorder_manager import RobolabRecorderManager
    # Clean up env for the next episode
    if env.recorder_manager is not None:
        if isinstance(env.recorder_manager, RobolabRecorderManager)and env.recorder_manager.initialized:
            if robolab.constants.VERBOSE:
                print("Exporting data....")
            env.recorder_manager.export_episodes()
            if robolab.constants.VERBOSE:
                print("Episodes exported. ")
            env.recorder_manager.clear()


def check_terminated(env: ManagerBasedRLEnv, term, trunc) -> np.ndarray:
    """
    Check termination status for each environment.

    Usage:
        succ_vec = check_terminated(env, term, trunc)
        if any(succ_vec, None):
            # still running
            continue
        else:
            return succ_vec

    Args:
        env: The environment instance
        term: Termination tensor of shape [N]
        trunc: Truncation tensor of shape [N]

    Returns:
        Numpy array of shape [N] stored on CPU where:
        - True: episode terminated (term=True)
        - False: episode truncated (trunc=True and term=False)
        - None: episode still running (both term=False and trunc=False)
    """
    import torch

    # Convert to boolean tensors and move to CPU
    term_bool = term.bool().cpu()
    trunc_bool = trunc.bool().cpu()

    # Create numpy array with object dtype to support None values
    result = torch.zeros_like(term, dtype=torch.bool).cpu().numpy().astype(object)

    # Set True where term is True
    result[term_bool.numpy()] = True

    # Set False where trunc is True and term is False
    result[(trunc_bool & ~term_bool).numpy()] = False

    # Set None where neither term nor trunc is True (still running)
    still_running = ~(term_bool | trunc_bool)
    result[still_running.numpy()] = None

    return result
