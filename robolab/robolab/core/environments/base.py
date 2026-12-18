# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base configuration classes for RoboLab environments.

This module contains all the base configuration classes used to define
environment configurations, including observations, actions, events,
rewards, terminations, and the main RobolabDefaultEnvCfg.
"""

import isaaclab.envs.mdp as mdp
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import DatasetExportMode, RecorderManagerBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import robolab.constants
from robolab.constants import get_output_dir
from robolab.core.events.basic_recorders import (
    InitialStateRecorderCfg,
    PostStepBBoxRecorderCfg,
    PostStepEndEffectorPoseRecorderCfg,
    PostStepStatesRecorderCfg,
    PreStepActionsRecorderCfg,
    PreStepFlatPolicyObservationsRecorderCfg,
)
from robolab.core.events.subtask_recorder import SubtaskCompletionRecorderCfg


@configclass
class ObservationCfg:
    """Observation terms for the MDP."""

@configclass
class ActionCfg:
    """Observation terms for the MDP."""

@configclass
class BaseEventCfg:
    """Configuration for events."""
    reset = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

@configclass
class BaseRecorderManagerCfg(RecorderManagerBaseCfg):
    """Base recorder configuration with common settings. By default, proprio data is recorded.

    Note: Camera extrinsics are recorded automatically as part of initial_state under
    the 'cameras' key. Use InitialStateRecorderCfg.camera_names to filter which cameras
    are recorded (default: all cameras).
    """
    record_initial_state: InitialStateRecorderCfg = InitialStateRecorderCfg()
    record_states: PostStepStatesRecorderCfg = PostStepStatesRecorderCfg()
    record_actions: PreStepActionsRecorderCfg = PreStepActionsRecorderCfg()
    record_ee_pose: PostStepEndEffectorPoseRecorderCfg = PostStepEndEffectorPoseRecorderCfg()
    record_bbox: PostStepBBoxRecorderCfg = PostStepBBoxRecorderCfg()
    record_policy_observations: PreStepFlatPolicyObservationsRecorderCfg | None = None
    record_subtask_completion: SubtaskCompletionRecorderCfg | None = None
    dataset_export_mode: DatasetExportMode = DatasetExportMode.EXPORT_ALL

def create_recorder_config(
    include_policy_observations: bool = False,
    include_subtask_tracking: bool = False,
    export_dir: str | None = None,
    filename: str = "data.hdf5"
) -> RecorderManagerBaseCfg:
    """Factory function to create appropriate recorder configuration.

    Args:
        include_policy_observations: Whether to record policy observations (images, etc.)
        include_subtask_tracking: Whether to track subtask completion
        export_dir: Directory to export data to
        filename: Name of the output file

    Returns:
        Configured RecorderManagerBaseCfg instance
    """
    # Create base config
    config = BaseRecorderManagerCfg(
        export_in_record_pre_reset=False,
        dataset_export_dir_path=export_dir,
        dataset_filename=filename
    )
    # ROBOLAB_HDF5_EXPORT=0: 에피소드 데이터의 hdf5 스트리밍을 끈다 (2026-08-19).
    # RL 롤아웃·평가·OPSD 수집 어느 것도 data.hdf5 를 읽지 않는다 — 보상은 termination,
    # 성공 판정은 episode_results.jsonl, 학습 데이터는 npz 다. 유일한 소비자는
    # OPSD_BRANCH_FROM(teacher 분기, 사용 시에만 켤 것). 128env x 450스텝 스트리밍은
    # 순수 디스크 오버헤드였다. 기본은 1(현행 유지) — 명시적으로 꺼야 바뀐다.
    import os as _os
    if _os.environ.get("ROBOLAB_HDF5_EXPORT", "1") == "0":
        from isaaclab.managers import DatasetExportMode as _DEM
        config.dataset_export_mode = _DEM.EXPORT_NONE

    # Conditionally add policy observations
    if include_policy_observations:
        config.record_policy_observations = PreStepFlatPolicyObservationsRecorderCfg()

    # Conditionally add subtask tracking
    if include_subtask_tracking:
        config.record_subtask_completion = SubtaskCompletionRecorderCfg()

    return config

@configclass
class CommandsCfg:
    """Command terms for the MDP."""

@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

@configclass
class CurriculumCfg:
    """Curriculum configuration."""

@configclass
class RobolabDefaultEnvCfg(ManagerBasedRLEnvCfg):
    observations = None
    actions = None
    rewards = None
    commands = None
    events = None
    curriculum = None
    recorders = None
    rerender_on_reset: bool = True
    seed: int | None = 0
    subtasks: list[dict[str, dict]] | None = None

    def __post_init__(self):
        if self.observations is None:
            self.observations = ObservationCfg()
        if self.actions is None:
            self.actions = ActionCfg()
        if self.rewards is None:
            self.rewards = RewardsCfg()
        if self.commands is None:
            self.commands = CommandsCfg()
        if self.events is None:
            self.events = BaseEventCfg()
        if self.curriculum is None:
            self.curriculum = CurriculumCfg()
        if self.recorders is None:
            # Determine recorder configuration based on flags
            enable_subtask_tracking = robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING and self.subtasks is not None
            enable_policy_observations = robolab.constants.RECORD_IMAGE_DATA

            # Log configuration
            print(f"[INFO] Subtask progress checking {'ON' if enable_subtask_tracking else 'OFF'}")
            print(f"[INFO] Image observations recording {'ON' if enable_policy_observations else 'OFF'}")

            # Create recorder configuration
            self.recorders = create_recorder_config(
                include_policy_observations=enable_policy_observations,
                include_subtask_tracking=enable_subtask_tracking,
                export_dir=get_output_dir(),
                filename="data.hdf5"
            )

        self.viewer.cam_prim_path = "/OmniverseKit_Persp"
        self.viewer.eye = (1.5, 0.0, 1.0)
        self.viewer.lookat = (0.2, 0.0, 0.0)
        self.viewer.resolution = (1280, 720)
        self.sim.dt = 0.016666666666666666  # 60Hz 물리/접촉 (2026-08-23, 기존 120Hz)
        # 렌더 주기 (physics 스텝 단위). 기본 4 = decimation = **제어 스텝마다 1회**.
        #
        # ROBOLAB_RENDER_INTERVAL 로 올릴 수 있다 — pi0 계열 클라이언트는 행동 청크
        # (open_loop_horizon=15)를 캐시하고 **청크 경계에서만** 서버에 관측을 보내므로,
        # 평가에서는 4 x 15 = 60 으로 두면 소비되는 그림은 동일한 채 렌더가 15분의 1이
        # 된다 (RLinf 롤아웃 경로에서 bench_render.py 로 정합성 검증済).
        #
        # ⚠ 두 경우에는 절대 올리면 안 된다 (기본 8 유지):
        #   1) 수집(데이터 기록) — hdf5/mp4 에 **매 제어 스텝의 프레임**이 저장되고
        #      그 프레임이 그대로 학습 데이터가 된다. 올리면 15장 중 14장이 낡은
        #      그림으로 저장되어 조용히 데이터가 오염된다.
        #   2) 비디오 저장 — 중간 프레임이 전부 정지 화면이 된다.
        # ⚠ 값은 반드시 decimation(4) x open_loop_horizon 으로 정렬할 것. 어긋나면
        #   정책이 최대 (horizon-1) 스텝 낡은 그림을 보게 되어 성능만 조용히 떨어진다.
        import os as _os
        self.sim.render_interval = 60
        self.scene.env_spacing = 2.0
        self.sim.use_fabric = True

        # PhysX settings. Field availability differs between IsaacLab 2.2
        # (IsaacSim 5.0) and IsaacLab 2.3 (IsaacSim 5.1): the solver iteration
        # fields were renamed from num_{position,velocity}_iterations to
        # max_{position,velocity}_iteration_count. Both name sets are listed
        # below and each assignment is guarded with hasattr so a single block
        # configures whichever PhysxCfg schema is present.
        physx = getattr(self.sim, "physx", None)
        physx_settings = {
            "gpu_temp_buffer_capacity": 1073741824,
            "gpu_heap_capacity": 1073741824,
            "gpu_collision_stack_size": 1073741824,
            "enable_ccd": True,
            "contact_offset": 0.02,
            "rest_offset": 0.01,
            "num_position_iterations": 32,        # IsaacLab 2.2
            "num_velocity_iterations": 1,         # IsaacLab 2.2
            "max_position_iteration_count": 32,   # IsaacLab 2.3
            "max_velocity_iteration_count": 1,    # IsaacLab 2.3
            "bounce_threshold_velocity": 0.2,
            "max_depenetration_velocity": 100.0,
            "solver_type": 1,
            "num_threads": 4,
            "relaxation": 0.75,
            "warm_start": 0.4,
            "shape_collision_distance": 0.0,
            "shape_collision_margin": 0.0,
        }
        if physx is not None:
            for attr_name, value in physx_settings.items():
                if hasattr(physx, attr_name):
                    setattr(physx, attr_name, value)
