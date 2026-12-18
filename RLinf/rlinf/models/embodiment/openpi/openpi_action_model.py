# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks
from torch.utils._pytree import tree_map

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.modules.explore_noise_net import ExploreNoiseNet
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.utils.logging import get_logger
from rlinf.utils.nested_dict_process import copy_dict_tensor
from rlinf.utils.pytree import register_pytree_dataclasses


def _patch_adarms_tokenwise_cond():
    """GemmaRMSNorm(adaRMS) 가 **토큰별 cond [B,T,D]** 도 받게 한다 (2026-09-06, 결합 forward 의 suffix 2블록용).

    원본(openpi transformers_replace) 은 cond 를 [B,D] 로만 받아 `modulation.unsqueeze(1)` 로 토큰축에 브로드캐스트한다.
    PPO suffix(t_sde) 와 BC suffix(t_bc) 를 한 시퀀스에 붙이면 두 블록의 timestep 이 달라 cond 가 토큰별로 달라야 한다.
    cond.dim()==3 이면 unsqueeze 없이 그대로 dense → chunk 한다. 2D cond 경로는 원본 그대로(수치 동일).
    """
    try:
        from transformers.models.gemma import modeling_gemma as _mg
    except Exception:
        return
    _cls = getattr(_mg, "GemmaRMSNorm", None)
    if _cls is None or getattr(_cls, "_opsd_tokenwise_cond", False) or not hasattr(_cls, "_norm"):
        return
    _orig = _cls.forward

    def _fwd(self, x, cond=None):
        if cond is None or getattr(self, "dense", None) is None or cond.dim() != 3:
            return _orig(self, x, cond)
        dtype = x.dtype
        normed = self._norm(x)
        if cond.shape[-1] != self.cond_dim:
            raise ValueError(f"Expected cond dimension {self.cond_dim}, got {cond.shape[-1]}")
        modulation = self.dense(cond)                       # [B,T,3D] — 토큰별
        scale, shift, gate = torch.chunk(modulation, 3, dim=-1)
        normed = normed * (1 + scale.to(torch.float32)) + shift.to(torch.float32)
        return normed.to(dtype), gate.to(dtype)

    _cls.forward = _fwd
    _cls._opsd_tokenwise_cond = True


_patch_adarms_tokenwise_cond()


def _to_numpy(x):
    if not torch.is_tensor(x):
        return x
    x = x.detach().cpu()
    # numpy 에는 bf16 이 없다 — FSDP mixed precision 이 입력을 bf16 으로 캐스팅해 들어오면 fp32 로 올린다 (2026-09-05).
    if x.dtype == torch.bfloat16:
        x = x.float()
    return np.asarray(x)


@dataclass(frozen=True)
class OpenPi0Config(Pi0Config):
    # config for rl
    config_name: str = "pi0_libero"  # pi0_libero, pi05_libero, pi0_maniskill, pi05_maniskill, pi0_metaworld, pi05_metaworld
    num_images_in_input: int = 2  # number of images in input
    noise_method: str = "flow_sde"  # flow_ode, flow_sde, flow_noise, flow_cps
    # noise config for flow-sde
    noise_level: float = 0.5
    noise_anneal: bool = False
    noise_params: list = field(
        default_factory=lambda: [0.7, 0.3, 400]
    )  # noise_start, noise_end, noise_anneal_steps
    # noise config for flow-noise
    noise_logvar_range: list = field(
        default_factory=lambda: [0.08, 0.16]
    )  # [min_std, max_std]
    # hyper-parameters
    action_chunk: int = 5  # action chunk
    action_env_dim: int = 7  # for environment action dim
    num_steps: int = 10  # denoise steps
    # training config
    train_expert_only: bool = False
    safe_get_logprob: bool = False
    joint_logprob: bool = False  # designed for flow-noise
    double_layer: bool = False  # designed for flow-sde without acceleration
    ignore_last: bool = False  # ignore the last action for noise injection
    # critic
    detach_critic_input: bool = False  # detach critic input with the action expert
    chunk_critic_input: bool = False  # use only the action chunk for critic estimation
    add_value_head: bool = False  # add value head for ppo
    value_after_vlm: bool = False  # value after vlm, pi05 mode
    value_vlm_mode: str = "mean_token"  # last_token, mean_token, first_token

    # ===== DSRL-specific parameters =====
    use_dsrl: bool = False  # Enable DSRL algorithm
    dsrl_state_dim: int = 8  # Raw state dimension for DSRL encoders
    dsrl_action_noise_dim: int = 32  # Noise dimension output by GaussianPolicy
    dsrl_num_q_heads: int = 10  # Number of Q-networks
    dsrl_agg_q: str = "mean"  # Q aggregation method: 'mean' | 'min'
    dsrl_image_latent_dim: int = 64  # Latent dim for lightweight image encoder
    dsrl_state_latent_dim: int = 64  # Hidden dim for state encoder
    dsrl_hidden_dims: tuple = field(
        default_factory=lambda: (128, 128, 128)
    )  # Hidden dims for Q-head and GaussianPolicy

    # ===== NFT-specific parameters =====
    is_nft: bool = False

    # ===== RLT SFT parameters =====
    use_rlt: bool = False
    rlt_alpha: float = 1.0
    rlt_input_dim: int = 2048
    rlt_embed_dim: int = 2048
    rlt_num_rl_tokens: int = 1
    rlt_prefix_seq_len: int = 768
    rlt_num_layers: int = 2
    rlt_num_heads: int = 8
    rlt_mlp_ratio: float = 4.0
    rlt_image_only: bool = True
    rlt_use_mask: bool = False
    state_indices: list[int] | None = None


class OpenPi0ForRLActionPrediction(PI0Pytorch, BasePolicy):
    """
    Pi0 model for reinforcement learning action prediction.
    """

    @property
    def _no_split_modules(self) -> list[str]:
        if self.config.train_expert_only:
            no_split_modules = [
                "GemmaDecoderLayer",
                "SiglipVisionEmbeddings",
                "GemmaRMSNorm",
                "GemmaRotaryEmbedding",
            ]
        else:
            no_split_modules = [
                "GemmaMLP",
                "SiglipVisionEmbeddings",
                "GemmaRMSNorm",
                "GemmaRotaryEmbedding",
            ]
        if self.config.noise_method == "flow_noise":
            no_split_modules.append("ExploreNoiseNet")
        if self.config.use_rlt:
            no_split_modules.append("RLTSelfAttentionLayer")
        # freeze_vision (2026-09-05, base_ppo 에서 이식): 동결된 SigLIP 가중치가 학습되는 Gemma attention 가중치와
        # 같은 FlatParameter(루트)에 섞이면 FSDP(use_orig_params=False)가 "uniform requires_grad" 로 죽는다.
        # 비전 타워 전체를 자기 FSDP 단위로 묶는다.
        if getattr(self.config, "freeze_vision", False):
            no_split_modules.append("SiglipVisionModel")
        return no_split_modules

    @property
    def _no_split_names(self) -> list[str]:
        return [
            "action_in_proj",
            "action_out_proj",
            "lm_head",
            # --pi0 only--
            "state_proj",
            "action_time_mlp_in",
            "action_time_mlp_out",
            # --pi05 only--
            "time_mlp_in",
            "time_mlp_out",
        ]

    config: OpenPi0Config

    def __init__(
        self,
        config: OpenPi0Config,
    ):
        # Override `sample_actions` to prevent parent class polymorphic call
        sample_actions_func = self.sample_actions
        super().__init__(config)
        self.sample_actions = sample_actions_func
        self.logger = get_logger()
        self.global_step = 0
        # assert
        assert not (self.config.double_layer and self.config.joint_logprob), (
            "double_layer and joint_logprob can not be set at the same time"
        )

        # rl model init
        if self.config.value_after_vlm:
            proj_width = 2048
        else:
            proj_width = 1024
        # value head
        if self.config.add_value_head:
            if self.config.config_name in [
                "pi05_maniskill",
                "pi05_libero",
                "pi05_droid_polaris",
            ]:
                value_head_hidden_sizes = (1024, 512, 256)
            else:
                value_head_hidden_sizes = (512, 256, 128)
            self.value_head = ValueHead(
                input_dim=proj_width,
                hidden_sizes=value_head_hidden_sizes,
                output_dim=1,
                activation='relu',
                bias_last=True,
            )
            # value_teacher_aux (2026-08-20): critic-only distillation 용 **동결** V_T 헤드.
            # 사전학습된 teacher 가치(성공 return-to-go 회귀)를 담아 두고, PPO critic
            # 손실에 κ(t)·Huber(V−V_T) 보조항으로만 쓴다. actor 손실은 건드리지 않으며
            # requires_grad=False 라 옵티마이저(파라미터 그룹 분리 로직 포함)에서도 제외된다.
            if getattr(self.config, "value_teacher_aux", False):
                self.value_head_teacher = ValueHead(
                    input_dim=proj_width,
                    hidden_sizes=value_head_hidden_sizes,
                    output_dim=1,
                    activation='relu',
                    bias_last=True,
                )
                for _p in self.value_head_teacher.parameters():
                    _p.requires_grad = False
        self.use_vlm_value = getattr(self.config, "value_after_vlm", False) and getattr(
            self.config, "add_value_head", False
        )
        # noise head for flow-noise
        if self.config.noise_method == "flow_noise":
            self.noise_head = ExploreNoiseNet(
                in_dim=1024,
                out_dim=self.config.action_dim,
                hidden_dims=[128, 64],
                activation_type="tanh",
                noise_logvar_range=self.config.noise_logvar_range,
                noise_scheduler_type="learn",
            )

        if self.config.use_rlt:
            from rlinf.models.embodiment.modules.rlt_token_transformer import (
                RLTTokenTransformer,
            )

            self.rlt_module = RLTTokenTransformer(
                input_dim=self.config.rlt_input_dim,
                embed_dim=self.config.rlt_embed_dim,
                num_rl_tokens=self.config.rlt_num_rl_tokens,
                prefix_seq_len=self.config.rlt_prefix_seq_len,
                num_layers=self.config.rlt_num_layers,
                num_heads=self.config.rlt_num_heads,
                mlp_ratio=self.config.rlt_mlp_ratio,
            ).to(dtype=torch.bfloat16)

        # ===== DSRL components initialization =====
        if self.config.use_dsrl:
            from rlinf.models.embodiment.modules.compact_encoders import (
                CompactMultiQHead,
                CompactStateEncoder,
                LightweightImageEncoder64,
            )
            from rlinf.models.embodiment.modules.gaussian_policy import GaussianPolicy

            # Use explicit bfloat16 to match the backbone dtype that will be
            # loaded from the checkpoint later.  At __init__ time the backbone
            # parameters are still float32 (weights are loaded afterwards by
            # safetensors.torch.load_model), so next(self.parameters()).dtype
            # would incorrectly return float32.  Hardcoding bfloat16 here
            # ensures all parameters share a single dtype when FSDP creates
            # its FlatParameter, avoiding the writeback shape-mismatch error.
            _dsrl_dtype = torch.bfloat16

            dsrl_input_dim = (
                self.config.dsrl_state_latent_dim + self.config.dsrl_image_latent_dim
            )  # e.g. 64 + 64 = 128

            self.dsrl_action_noise_net = GaussianPolicy(
                input_dim=dsrl_input_dim,
                output_dim=self.config.dsrl_action_noise_dim,
                hidden_dims=self.config.dsrl_hidden_dims,
                low=None,
                high=None,
                action_horizon=self.config.action_horizon,
            ).to(dtype=_dsrl_dtype)

            self.actor_image_encoder = LightweightImageEncoder64(
                num_images=1,
                latent_dim=self.config.dsrl_image_latent_dim,
                image_size=64,
            ).to(dtype=_dsrl_dtype)
            self.actor_state_encoder = CompactStateEncoder(
                state_dim=self.config.dsrl_state_dim,
                hidden_dim=self.config.dsrl_state_latent_dim,
            ).to(dtype=_dsrl_dtype)
            self.critic_image_encoder = LightweightImageEncoder64(
                num_images=1,
                latent_dim=self.config.dsrl_image_latent_dim,
                image_size=64,
            ).to(dtype=_dsrl_dtype)
            self.critic_state_encoder = CompactStateEncoder(
                state_dim=self.config.dsrl_state_dim,
                hidden_dim=self.config.dsrl_state_latent_dim,
            ).to(dtype=_dsrl_dtype)
            self.q_head = CompactMultiQHead(
                state_dim=self.config.dsrl_state_latent_dim,
                image_dim=self.config.dsrl_image_latent_dim,
                action_dim=self.config.dsrl_action_noise_dim,
                hidden_dims=self.config.dsrl_hidden_dims,
                num_q_heads=self.config.dsrl_num_q_heads,
                output_dim=1,
            ).to(dtype=_dsrl_dtype)

        for name, module in self.named_modules():
            # Set _fsdp_wrap_name to the last part of the path (e.g., "model.action_in_proj" -> "action_in_proj")
            path_parts = name.split(".")
            setattr(module, "_fsdp_wrap_name", path_parts[-1] if path_parts else name)

        self.torch_compile_enabled = False

    def set_global_step(self, global_step):
        self.global_step = global_step

    def setup_wrappers(
        self,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
    ):
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)

    def input_transform(self, obs: dict, transpose=True):
        inputs = tree_map(lambda x: x, obs)
        # process input
        first_process = "prompt" in inputs.keys()
        if first_process:
            inputs.pop("prompt")
        else:
            inputs = {key: inputs[key] for key in inputs.keys() if "/" in key}

        # tensor -> numpy
        inputs = tree_map(_to_numpy, inputs)
        batch_size = next(v.shape[0] for v in inputs.values() if hasattr(v, "shape"))
        # split
        batch_samples = []
        for i in range(batch_size):
            sample = tree_map(lambda x: x[i], inputs)
            if transpose:
                # convert from [3,256,256] -> [256,256,3]
                sample = tree_map(
                    lambda x: (
                        x.transpose(1, 2, 0) if len(x.shape) == 3 and transpose else x
                    ),
                    sample,
                )
            else:
                sample = tree_map(lambda x: x if len(x.shape) == 3 else x, sample)
            if first_process:
                sample["prompt"] = obs["prompt"][i]
            else:
                sample["prompt"] = "xxxx"
            batch_samples.append(sample)
        # transform
        with ThreadPoolExecutor(max_workers=min(len(batch_samples), 8)) as ex:
            transformed_samples = list(ex.map(self._input_transform, batch_samples))
        # recombine
        inputs = tree_map(
            lambda *torch_arr: torch.from_numpy(np.asarray(torch_arr).copy()),
            *transformed_samples,
        )
        # inputs = tree_map(lambda *x: torch.stack(x, axis=0), inputs)
        if not first_process:
            inputs["tokenized_prompt"] = obs["tokenized_prompt"]
            inputs["tokenized_prompt_mask"] = obs["tokenized_prompt_mask"]
        return inputs

    def output_transform(self, outputs):
        # split & transform
        batch_size = outputs["actions"].shape[0]
        transformed_samples = []
        for i in range(batch_size):
            sample = tree_map(lambda x: np.asarray(x[i].detach().cpu()), outputs)
            sample = self._output_transform(sample)
            transformed_samples.append(sample)
        # recombine
        outputs = tree_map(
            lambda *torch_arr: torch.from_numpy(np.asarray(torch_arr).copy()),
            *transformed_samples,
        )
        outputs["actions"] = outputs["actions"][:, : self.config.action_chunk]
        return outputs

    def opsd_inloop_bc(self, forward_inputs, teacher_lang_tokens=None,
                       teacher_lang_masks=None, num_steps=None,
                       beta_a=1.5, beta_b=1.0, **_):
        """OPSD in-loop — **렌더된 이미지 그대로 + specific 프롬프트로 교사 추론만** 해서
        교사 행동 a_T 를 얻고, 그것에 대한 flow-matching BC 를 학생에 건다.

        (2026-09-02 사용자 지시) 별도 롤아웃/수집/파일 왕복이 없다:
          v10~v12 는 과거 학생의 **고정 데이터셋**을 SFT 했다 → BC 헤드룸이 3 epoch 에
          소진되고 s10 에서 붕괴(ID 43.8→22.9). ep15 가 회차 10 까지 오른 이유는
          회차마다 재수집(on-policy)했기 때문이다. 그런데 RL 루프는 **이미** 현재 정책의
          롤아웃을 갖고 있다 — 여기에 교사 라벨만 붙이면 외부 수집(10.5분)과
          중복 IsaacSim 기동(18분)이 둘 다 사라진다. ep15 회차 25분 → RL epoch ~10분.

        손실은 usdflow/fmuniform 와 동일한 형태:
            t ~ Beta(1.5,1),  eps ~ N(0,I)
            x_t = t·eps + (1−t)·a_T
            u   = eps − a_T
            L   = mean( ‖ v_theta(x_t, t) − u ‖² )
        교사는 no_grad 로 prefix 1회 + Euler num_steps 회(suffix 만) — 비용은 forward ~2배.
        """
        observation = self.input_transform(forward_inputs, transpose=False)
        observation = _model.Observation.from_dict(observation)
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=False)
        )
        device = next(self.parameters()).device
        images = [i.to(device) for i in images]
        img_masks = [m.to(device) for m in img_masks]
        state = state.to(device)
        lang_tokens = lang_tokens.to(device)
        lang_masks = lang_masks.to(device)
        tl = lang_tokens if teacher_lang_tokens is None else teacher_lang_tokens.to(device)
        tm = lang_masks if teacher_lang_masks is None else teacher_lang_masks.to(device)
        N = int(num_steps or self.config.num_steps)

        # 노이즈 모양은 롤아웃이 남긴 chains 에서 그대로 가져온다 (패딩 차원까지 일치)
        chains = forward_inputs["chains"]
        x0 = torch.randn_like(chains[:, 0])

        # ── 1) 교사: 같은 이미지 + specific 프롬프트로 추론만 (no_grad)
        with torch.no_grad():
            _, t_pad, t_kv = self._build_prefix_cache(images, img_masks, tl, tm)
            x = x0.clone()
            dt = -1.0 / N
            tt = torch.ones(x.shape[0], device=device, dtype=x.dtype)
            for _ in range(N):
                v_t, _ = self.get_velocity(state, x, tt, t_pad, t_kv)
                x = x + dt * v_t
                tt = tt + dt
            a_T = x.detach()
        # ⚠ 2026-09-02 18:51: 교사 KV 캐시를 살려둔 채 학생 캐시를 또 만들어 OOM 이 났다
        #   (152 MiB 를 못 얻음). 968토큰 × 18층 프리픽스 캐시 2개가 동시에 뜬다.
        #   교사 행동 a_T 만 남기면 되므로 즉시 해제한다.
        del t_kv, t_pad, x, tt, v_t, x0
        # ── 2) 학생: 새 (t, eps) 로 flow-matching BC
        _, s_pad, s_kv = self._build_prefix_cache(images, img_masks, lang_tokens, lang_masks)
        eps = torch.randn_like(a_T)
        _t = torch.distributions.Beta(
            torch.tensor(float(beta_a), device=device),
            torch.tensor(float(beta_b), device=device),
        ).sample((a_T.shape[0],)).to(a_T.dtype)
        _tv = _t.view(-1, *([1] * (a_T.dim() - 1)))
        x_t = _tv * eps + (1.0 - _tv) * a_T
        u = eps - a_T
        v_th, _ = self.get_velocity(state, x_t, _t, s_pad, s_kv)
        H = self.config.action_chunk
        Dd = self.config.action_env_dim
        loss = ((v_th[:, :H, :Dd] - u[:, :H, :Dd]) ** 2).mean()
        # ⚠ 2026-09-03 진단: 교사 행동이 정상 크기인지 **학생 롤아웃 행동과 직접 비교**한다.
        #   정규화 공간이면 std≈1 → mean-abs≈0.8 이어야 한다. 실측 |a_T|=0.23 은 3.5배 작다.
        #   chains[:, -1] 은 롤아웃이 남긴 학생의 **최종 디노이즈 행동**이므로 무료 기준선이다.
        #   두 값이 비슷하면 교사 생성은 정상이고 원인은 다른 곳,
        #   |a_T| 만 작으면 교사 Euler 적분이 행동에 도달하지 못한 것이다.
        with torch.no_grad():
            _ch = forward_inputs["chains"]
            _aS = _ch[:, -1][:, :H, :Dd].abs().mean()
            # 2026-09-03 08:30: 위 값이 정확히 0.0000 으로 찍혔다. chains[:,-1] 은
            #   롤아웃의 최종 행동 x_0 인데 0 일 수 없다(같은 텐서가 PPO logprob 을
            #   먹이고 그 경로는 실제로 학습이 됐다) → **진단이 깨진 쪽**을 의심한다.
            #   구분에 필요한 건 세 값이다:
            #     _ch_n   = 체인 길이. 정상이면 num_steps+1 = 11 이다. 1 이면
            #               학습 배치에 체인이 통째로 안 실려온 것이다.
            #     _aS0    = chains[:,0] 절대평균. 노이즈면 ≈0.8.
            #     _aS_all = 슬라이스 없는 전체 절대평균. 슬라이스 축이 틀렸는지 가른다.
            _ch_n = int(_ch.shape[1]) if _ch.dim() >= 2 else -1
            _aS0 = _ch[:, 0][:, :H, :Dd].abs().mean()
            _aS_all = _ch[:, -1].abs().mean()
        return {"bc_loss": loss, "t_mean": _t.mean().detach(),
                "aT_absmean": a_T[:, :H, :Dd].abs().mean().detach(),
                "aS_absmean": _aS.detach(),
                "aS_n": _ch_n, "aS0_absmean": _aS0.detach(),
                "aS_all_absmean": _aS_all.detach()}

    # ── 관측 전처리 캐시 (2026-09-17 17:0x, **속도만** — 값은 동일) ─────────────────────────────
    #   같은 micro 안에서 PPO forward(default_forward)·교사(opsd_teacher_action)·학생(opsd_student_bc)이 **같은 이미지·state** 를
    #   세 번 input_transform(스레드풀 numpy) + preprocess(resize_with_pad) 한다 — py-spy 30표본 중 2 (~6%). 결정적 변환(train=False,
    #   증강 없음)이므로 한 번만 계산해 나눠 쓴다. 프롬프트 토큰은 호출마다 다를 수 있어(교사/학생 치환) 캐시에 넣지 않고 forward_inputs
    #   에서 그대로 가져온다 — input_transform 은 tokenized_prompt 를 그대로 통과시키고(`inputs["tokenized_prompt"] = obs[...]`),
    #   preprocess_observation_pytorch 도 토큰을 건드리지 않는다(`tokenized_prompt=observation.tokenized_prompt`). 확인 2026-09-17.
    #   안전장치: 캐시는 액터가 micro 시작마다 arm() 으로 **새 dict** 를 만들 때만 산다(기본 None → 캐시 없음, 롤아웃 워커는 영향 없음).
    #   키 = 관측 텐서의 (이름, id, data_ptr, shape). 새 dict 이므로 이전 micro 의 주소 재사용이 오인될 수 없다. 실패하면 비캐시 경로.
    def opsd_obs_cache_arm(self):
        self._opsd_obs_cache = {}

    def opsd_obs_cache_clear(self):
        self._opsd_obs_cache = None

    def _opsd_obs_shared(self, forward_inputs):
        """(images, img_masks, state) on device — 프롬프트와 무관한 부분만. 캐시가 arm 돼 있으면 같은 관측은 한 번만 계산."""
        cache = getattr(self, "_opsd_obs_cache", None)
        key = None
        if cache is not None:
            try:
                key = tuple(sorted((k, id(v), v.data_ptr(), tuple(v.shape)) for k, v in forward_inputs.items()
                                   if "/" in k and torch.is_tensor(v)))
                hit = cache.get(key)
                if hit is not None:
                    self._opsd_obs_hits = getattr(self, "_opsd_obs_hits", 0) + 1
                    return hit
            except Exception:
                key = None
        observation = self.input_transform(forward_inputs, transpose=False)
        observation = _model.Observation.from_dict(observation)
        images, img_masks, _lt, _lm, state = self._preprocess_observation(observation, train=False)
        device = next(self.parameters()).device
        parts = ([i.to(device) for i in images], [m.to(device) for m in img_masks], state.to(device))
        if cache is not None and key is not None:
            cache[key] = parts
            self._opsd_obs_miss = getattr(self, "_opsd_obs_miss", 0) + 1
        return parts

    def opsd_obs_parts(self, forward_inputs):
        """forward_inputs → (images, img_masks, lang_tokens, lang_masks, state) on device. 이미지·state 는 공유 캐시, 토큰은 입력 그대로."""
        images, img_masks, state = self._opsd_obs_shared(forward_inputs)
        device = next(self.parameters()).device
        lang_tokens = forward_inputs["tokenized_prompt"].to(device)
        lang_masks = forward_inputs["tokenized_prompt_mask"].to(device)
        return images, img_masks, lang_tokens, lang_masks, state

    def opsd_teacher_action(self, forward_inputs, teacher_lang_tokens=None,
                            teacher_lang_masks=None, num_steps=None, cfg_scale=None,
                            teacher_noise=None, neg_lang_tokens=None, neg_lang_masks=None, **_):
        """**동결 교사** 전용 — 학생이 방문한 이미지 + specific 프롬프트로 행동 a_T 를 만든다.

        ⚠ 2026-09-02 20:47 사고 기록: 처음엔 살아있는 학생 가중치에 프롬프트만 바꿔
          교사로 썼다(_opsd_teacher_tokens). 그건 vague→specific **자기증류**이고,
          타깃이 자기 자신을 따라가 발산했다 — success_once 0.306 → 0.0497 (6배 붕괴,
          BC 손실은 0.062→0.031 로 내려가는 전형적 자기증류 서명).
          ep15/fmuniform 의 교사는 `TEACHER_MODE=frozen_pi05 TEACHER_CKPT=$BASE_CKPT`,
          즉 **별도 프로세스의 동결 base pi0.5** 였다. 그래서 이 메서드는 반드시
          동결 base 사본에서 호출해야 한다.
        """
        images, img_masks, lang_tokens, lang_masks, state = self.opsd_obs_parts(forward_inputs)
        tl = lang_tokens if teacher_lang_tokens is None else teacher_lang_tokens.to(lang_tokens.device)
        tm = lang_masks if teacher_lang_masks is None else teacher_lang_masks.to(lang_masks.device)
        N = int(num_steps or self.config.num_steps)
        chains = forward_inputs["chains"]
        # ── 지시문 CFG 교사 (2026-09-11 16:1x 사용자 질문 "language 쪽 latent 를 흔들어 더 나은 교사를"):
        #   v_guided = v(·|vague) + s·[v(·|specific) − v(·|vague)],  s=1 이면 종전(specific 그대로).
        #   언어가 기여하는 방향(두 조건의 속도 차)으로 외삽해 "같은 동작을 더 결정적으로" 만든 타깃 a_T 를 준다.
        #   학생은 그대로 vague 로 배우므로, 학생 conditioning 을 옮겨 OOD 를 깎았던 midteacher/midlatent/geoalign 와 다르다.
        #   두 조건이 같은 상태(d≈0, 89%)에선 차이가 0 이라 그대로고, 결정 상태에서만 세게 민다. OPSD_TEACHER_CFG_S 로 켠다.
        import os as _os
        # ── 적응 s (2026-09-11 22:3x 사용자 제안 "이것도 adaptive s"): 호출자가 표본별 스케일 cfg_scale[B] 를 주면
        #   그것을 쓴다(액터의 _opsd_cfg_scale_for: s_i = s_min + (s_max − s_min)·w_k(i), w_k = BC 게이트).
        #   풀린 태스크(w→0)는 교사를 그대로(s→1), 안 풀린 태스크(w→1)는 세게 민다(s→s_max). 없으면 고정 s.
        _sb = 1.0
        if cfg_scale is not None:
            _sv = cfg_scale.detach().to(device=chains.device, dtype=chains.dtype).reshape(-1)
            _sb = _sv.view(-1, *([1] * (chains[:, 0].dim() - 1)))            # [B,1,1] 브로드캐스트
            _on = bool((_sv != 1.0).any())
        else:
            _on = False
        with torch.no_grad():
            _, t_pad, t_kv = self._build_prefix_cache(images, img_masks, tl, tm)
            if _on:
                # ── CFG 음성 프롬프트 (2026-09-15 사용자 제안 "negative prompt 를 teacher 에서 CFG 대체로")
                #   기본(vague): v = v_vague + s(v_teacher − v_vague) → "**얼마나 상세한가**" 축을 증폭한다.
                #   swap:        음성을 **대립쌍 문장**(정답 referent ↔ 경쟁 referent)으로 바꾼다
                #                → "**어느 referent 인가**" 축을 증폭한다.
                #   우리 측정이 후자를 지지한다 — 성공을 가르는 것은 상세함이 아니라 referent 다
                #   (Mustard 말 듣는 정도 +43%p, 그런데 referent 만 뺀 noref 는 −7.3p 에 그친다).
                #   ✅ CFG 로 하면 매 디노이즈 스텝의 **속도장**에 적용되므로 결과가 flow 궤적 위에 남는다.
                #      최종 행동 벡터를 사후에 미는 OPSD_BIND_LAMBDA 방식(모델이 낼 수 있는 행동인지 보장 없음)보다 안전하고,
                #      같은 x_t 에서 두 속도를 뽑으므로 **CRN 이 구조적으로 성립**한다(별도 노이즈 배선 불필요).
                #   ⚠ 교사가 거꾸로 묶인 과제(Bowl: 말 듣는 정도 음수)에서 켜면 **틀린 방향을 증폭**한다.
                #      대립쌍 맵에서 그런 과제는 문장을 자기 자신으로 두어 자동 무효화한다(델타 0).
                if neg_lang_tokens is not None:
                    _, v_pad, v_kv = self._build_prefix_cache(images, img_masks, neg_lang_tokens, neg_lang_masks)
                else:
                    _, v_pad, v_kv = self._build_prefix_cache(images, img_masks, lang_tokens, lang_masks)   # vague(학생 프롬프트)
            # ── CRN (common random numbers, 2026-09-15): 대립 지시 쌍의 교사 행동 차이를 잴 때
            #   호출마다 새 노이즈를 뽑으면 그 차이에 √2×0.105 ≈ 0.148 의 샘플링 노이즈가 섞인다
            #   (analysis/teacher_spread.py K=8 실측). 진짜 언어 델타는 0.04 라 SNR ≈ 0.27 이다.
            #   **같은 x0 를 두 호출에 주면** 언어 외 요인이 상쇄된다 — 09-13 오프라인 분석이 0.04 를
            #   잴 수 있었던 것이 정확히 이 방식(같은 초기 노이즈에서 프롬프트만 교체)이었기 때문이다.
            #   ⚠ CRN 은 바인딩을 **만드는** 손실이 아니라 대립 효과의 **분산을 줄이는** 기법이다.
            x = torch.randn_like(chains[:, 0]) if teacher_noise is None \
                else teacher_noise.to(device=chains.device, dtype=chains.dtype)
            v_v = None
            dt = -1.0 / N
            tt = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
            _gap_acc = 0.0
            for _j in range(N):
                v_t, _ = self.get_velocity(state, x, tt, t_pad, t_kv)
                if _on:
                    v_v, _ = self.get_velocity(state, x, tt, v_pad, v_kv)
                    _gap_acc += float((v_t - v_v).norm() / (v_v.norm() + 1e-6))
                    v_t = v_v + _sb * (v_t - v_v)
                x = x + dt * v_t
                tt = tt + dt
            a_T = x.detach().clone()
        if _on:
            self._opsd_cfg_n = getattr(self, "_opsd_cfg_n", 0) + 1
            if self._opsd_cfg_n <= 2 or self._opsd_cfg_n % 200 == 0:
                _sd = (f"adapt={'?'} s∈[{float(_sv.min()):.2f},{float(_sv.max()):.2f}] 평균 {float(_sv.mean()):.2f}"
                       if cfg_scale is not None else
                       f"s={1.0}")
                _nn = N
                print(f"[opsd-cfg] #{self._opsd_cfg_n} {_sd} 상대 속도차 |v_s−v_v|/|v_v| 평균 {_gap_acc / max(1, _nn):.4f} "
                      f"|a_T|={float(a_T.abs().mean()):.4f}", flush=True)
            del v_kv, v_pad, v_v
        del t_kv, t_pad, x, tt, v_t
        return a_T

    def _opsd_bc_noise(self, a_T, beta_a=1.5, beta_b=1.0):
        """flow-matching BC 표본: t~Beta(a,b), eps~N(0,I), x_t = t·eps+(1−t)a_T, u = eps−a_T."""
        eps = torch.randn_like(a_T)
        _t = torch.distributions.Beta(
            torch.tensor(float(beta_a), device=a_T.device),
            torch.tensor(float(beta_b), device=a_T.device),
        ).sample((a_T.shape[0],)).to(a_T.dtype)
        _tv = _t.view(-1, *([1] * (a_T.dim() - 1)))
        x_t = _tv * eps + (1.0 - _tv) * a_T
        u = eps - a_T
        return x_t, _t, u

    def _opsd_bc_loss(self, v_th, u, a_T):
        H, Dd = self.config.action_chunk, self.config.action_env_dim
        per = ((v_th[:, :H, :Dd] - u[:, :H, :Dd]) ** 2).mean(dim=(1, 2))     # [B] 표본별 (태스크별 w 가중용, 2026-09-06)
        loss = per.mean()
        return {"bc_loss": loss, "bc_per_sample": per, "aT_absmean": a_T[:, :H, :Dd].abs().mean().detach()}

    def opsd_student_bc(self, forward_inputs, a_T, beta_a=1.5, beta_b=1.0, **_xkw):
        """학생 쪽 flow-matching BC (usdflow/fmuniform 와 동일 형태).
            t~Beta(1.5,1), eps~N(0,I),  x_t = t·eps+(1−t)a_T,  u = eps−a_T
            L = mean(‖ v_theta(x_t,t) − u ‖²)
        """
        images, img_masks, lang_tokens, lang_masks, state = self.opsd_obs_parts(forward_inputs)
        a_T = a_T.to(state.device)
        x_t, _t, u = self._opsd_bc_noise(a_T, beta_a, beta_b)
        # train_joint_forward (2026-09-06, base_ppo 정렬): PPO 학습과 같은 결합 forward(층 단위 checkpointing)로
        # 학생 velocity 를 구한다 — 활성값 4.7 → 0.6 GB/샘플, micro 120 가능. suffix 출력은 캐시 경로와 동일(5e-4, base_ppo 검증).
        if bool(getattr(self.config, "train_joint_forward", False)):
            p_embs, p_pad, p_att = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
            suffix_out, _ = self.get_suffix_out_joint(p_embs, p_pad, p_att, state, x_t, _t)
            v_th = self.action_out_proj(suffix_out)
        else:
            _, s_pad, s_kv = self._build_prefix_cache(images, img_masks, lang_tokens, lang_masks)
            v_th, _ = self.get_velocity(state, x_t, _t, s_pad, s_kv)
        H, Dd = self.config.action_chunk, self.config.action_env_dim
        # 표본별 손실 [B] 도 돌려준다 (2026-09-17, joint 자기증류가 미매칭 행을 빼는 데 쓴다). bc_loss 는 그 평균과 같은 값 —
        # 모든 행의 원소 수가 같아 전체 평균 == 표본평균의 평균. 키 이름을 bc_per_sample 과 다르게 둔 이유: 기존 in-loop 경로가
        # 그 키의 존재로 태스크별 가중 분기를 타므로, 종전 팔(ours_ladder 등)의 동작을 바꾸지 않기 위해서다.
        per = ((v_th[:, :H, :Dd] - u[:, :H, :Dd]) ** 2).mean(dim=(1, 2))
        loss = per.mean()
        out = {"bc_loss": loss, "t_mean": _t.mean().detach(),
               "aT_absmean": a_T[:, :H, :Dd].abs().mean().detach(),
               "bc_per_sample_sep": per}
        # ── 언어 민감도 (2026-09-21 01:0x, 프롬프트 무시 붕괴 감지용).
        #   같은 (관측, x_t, t) 에서 **교사 프롬프트**로도 속도를 구해 학생 것과 비교한다:
        #       lang_sens = mean|v(·|교사) − v(·|학생)| / mean|v(·|교사)|
        #   왜 이 양인가: BC 의 자명해는 "프롬프트를 무시하라" 이고, 그 해에서는 두 속도장이 **같아진다** → 0 으로 간다.
        #   BC 손실이 내려가는 것만 보면 "학습이 잘 된다"와 "붕괴 중"이 구별되지 않는다. 이 값이 그 둘을 가른다.
        #   비용: forward 1회 추가. 그래서 teacher_lang_tokens 가 넘어온 micro 에서만 (호출자가 간헐 호출) 잰다.
        #   ⚠ 여분 kwargs 를 `**_` 로 받으면 안 된다 — 이 함수 본문이 `suffix_out, _ = ...` 로 `_` 를 **재바인딩**해
        #     뒤에서 `_.get(...)` 이 dict 가 아니게 된다. 2026-09-21 02:3x 실측: isinstance 가드가 그걸 조용히
        #     삼켜 lang_sens 가 회차 내내 nan 이었다. 이름을 `_xkw` 로 분리한다.
        _tl = _xkw.get("teacher_lang_tokens", None)
        _tm = _xkw.get("teacher_lang_masks", None)
        if _tl is not None and _tm is not None:
            with torch.no_grad():
                if bool(getattr(self.config, "train_joint_forward", False)):
                    _pe, _pp, _pa = self.embed_prefix(images, img_masks, _tl, _tm)
                    _so, _ = self.get_suffix_out_joint(_pe, _pp, _pa, state, x_t, _t)
                    v_tea = self.action_out_proj(_so)
                else:
                    _, _sp2, _kv2 = self._build_prefix_cache(images, img_masks, _tl, _tm)
                    v_tea, _ = self.get_velocity(state, x_t, _t, _sp2, _kv2)
                _num = (v_tea[:, :H, :Dd] - v_th[:, :H, :Dd]).abs().mean()
                _den = v_tea[:, :H, :Dd].abs().mean().clamp_min(1e-8)
                out["lang_sens"] = (_num / _den).detach()
        return out

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if kwargs.pop("opsd_teacher_action", False):
            return self.opsd_teacher_action(**kwargs)
        if kwargs.pop("opsd_student_bc", False):
            return self.opsd_student_bc(**kwargs)
        if kwargs.pop("opsd_inloop", False):
            return self.opsd_inloop_bc(**kwargs)
        if forward_type == ForwardType.SFT:
            return self.sft_forward(**kwargs)
        elif forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        elif forward_type == ForwardType.NFT:
            return self.nft_forward(**kwargs)
        elif forward_type == ForwardType.SAC:
            return self.sac_forward(**kwargs)
        elif forward_type == ForwardType.SAC_Q:
            return self.sac_q_forward(**kwargs)
        else:
            raise NotImplementedError

    def sft_forward(self, data, use_action_chunk_loss: bool = False, **kwargs):
        # ⚠ 2026-09-02: 이 무조건 disable 이 train_expert_only=False 에서 OOM 을 낸다.
        #   VLM 이 학습 대상이 되면 SigLIP 비전타워 활성값을 전부 저장해야 한다:
        #     729토큰 × 1152차 × 27층 × 3이미지 × 배치64 ≈ 86GB → 267GB GPU 도 터진다.
        #   실측 트레이스: modeling_siglip.py:473 에서 OutOfMemoryError (v5 06:33 런).
        #   OPSD_SFT_GRADCKPT=1 이면 체크포인팅을 **유지**한다(메모리 ~10배 절약, 연산 +30%).
        #   ⚠ 1차 수정("끄는 호출을 건너뛰기")은 무효였다 — 체크포인팅이 애초에 켜져
        #     있지 않으면 disable 을 건너뛰어도 아무 변화가 없다(실측: v7 07:45 런도 동일 OOM).
        #     pi0_pytorch.py:127 의 gradient_checkpointing_enable() 을 **명시적으로 호출**한다
        #     (language_model · vision_tower · gemma_expert 전부 켠다).
        import os as _os_ck
        if hasattr(self, "gradient_checkpointing_disable"):
            self.gradient_checkpointing_disable()

        if isinstance(data, tuple):
            observation, actions = data
        else:
            observation = data["observation"]
            actions = data["actions"]

        device = next(self.parameters()).device
        register_pytree_dataclasses(observation)
        observation = tree_map(
            lambda x: (
                torch.as_tensor(x, device=device).contiguous().clone()
                if x is not None
                else x
            ),
            observation,
        )
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions, device=device)
        else:
            actions = actions.to(device=device)
        actions = actions.to(dtype=torch.float32)

        # PI0Pytorch.forward returns per-element MSE (reduction="none").
        if self.config.use_rlt:
            loss, prefix_output, prefix_mask = self._sft_forward_with_rlt_prefix(
                observation, actions
            )
        else:
            loss = super().forward(observation, actions)
        if use_action_chunk_loss:
            loss = loss[:, : self.config.action_chunk, : self.config.action_env_dim]
        # gated OPSD (2026-08-20): PPO+증류 하이브리드용 신뢰 게이트.
        # 표본별 거리 d_i(=flow BC 손실 평균)가 큰 표본 = teacher 와 멀어 큰 재배선을
        # 요구하는 표본 → 차단. PPO 클리핑의 "반대하지 않고 막는다" 비대칭의 이식.
        #  - sft_gate_quantile q: 배치 내 d_i 하위 q 비율만 유지 (자기적응, 기본 경로)
        #  - sft_gate_delta δ: 절대 임계 (둘 다 주면 교집합)
        _gq = float(getattr(self.config, "sft_gate_quantile", 0.0) or 0.0)
        _gd = float(getattr(self.config, "sft_gate_delta", 0.0) or 0.0)
        if _gq > 0.0 or _gd > 0.0:
            d_i = loss.mean(dim=tuple(range(1, loss.ndim)))  # [bsz]
            keep = torch.ones_like(d_i, dtype=torch.bool)
            if _gq > 0.0:
                thr = torch.quantile(d_i.detach().float(), _gq)
                keep &= d_i.detach() <= thr
            if _gd > 0.0:
                keep &= d_i.detach() < _gd
            kept = keep.float()
            self.last_sft_gate_frac = kept.mean().item()
            vla_loss = (d_i * kept).sum() / kept.sum().clamp(min=1.0)
        else:
            self.last_sft_gate_frac = 1.0
            vla_loss = loss.mean()
        if not self.config.use_rlt:
            return vla_loss

        rlt_param = next(self.rlt_module.parameters())
        prefix_output = prefix_output.to(device=rlt_param.device, dtype=rlt_param.dtype)
        rlt_mask = prefix_mask if self.config.rlt_use_mask else None
        rlt_loss, _ = self.rlt_module(prefix_output, rlt_mask)
        total_loss = rlt_loss + self.config.rlt_alpha * vla_loss
        return {
            "loss": total_loss,
            "vla_loss": vla_loss,
            "rlt_loss": rlt_loss,
        }

    def _sft_forward_with_rlt_prefix(self, observation, actions):
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=True)
        )

        noise = self.sample_noise(actions.shape, actions.device)
        time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
            self.embed_suffix(state, x_t, time)
        )
        backbone_dtype = self.paligemma_with_expert.paligemma.language_model.layers[
            0
        ].self_attn.q_proj.weight.dtype
        if prefix_embs.dtype != backbone_dtype:
            prefix_embs = prefix_embs.to(dtype=backbone_dtype)
        if suffix_embs.dtype != backbone_dtype:
            suffix_embs = suffix_embs.to(dtype=backbone_dtype)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        def forward_func(
            prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        ):
            (prefix_output, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return prefix_output, suffix_out

        prefix_output, suffix_out = self._apply_checkpoint(
            forward_func,
            prefix_embs,
            suffix_embs,
            att_2d_masks_4d,
            position_ids,
            adarms_cond,
        )

        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)

        def action_out_proj_func(suffix_out):
            return self.action_out_proj(suffix_out)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)
        loss = F.mse_loss(u_t, v_t, reduction="none")

        prefix_output, prefix_pad_masks = self._select_rlt_prefix_embeddings(
            prefix_output.detach(), prefix_pad_masks, lang_tokens
        )
        return loss, prefix_output, prefix_pad_masks

    def _build_rlt_prefix_cache(self, observation, *, train: bool):
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=train)
        )
        device = next(self.parameters()).device
        images = [img.to(device) for img in images]
        img_masks = [img_mask.to(device) for img_mask in img_masks]
        if lang_tokens is not None:
            lang_tokens = lang_tokens.to(device)
        if lang_masks is not None:
            lang_masks = lang_masks.to(device)
        state = state.to(device)

        prefix_output, prefix_pad_masks, past_key_values = self._build_prefix_cache(
            images, img_masks, lang_tokens, lang_masks
        )
        return prefix_output, prefix_pad_masks, past_key_values, lang_tokens, state

    def _select_rlt_prefix_embeddings(
        self, prefix_output, prefix_pad_masks, lang_tokens
    ):
        if self.config.rlt_image_only and lang_tokens is not None:
            num_image_tokens = prefix_output.shape[1] - lang_tokens.shape[1]
            prefix_output = prefix_output[:, :num_image_tokens]
            prefix_pad_masks = prefix_pad_masks[:, :num_image_tokens]
        return prefix_output, prefix_pad_masks

    def _select_configured_state(self, states):
        indices = self.config.state_indices
        if not indices:
            return states
        indices = list(indices)

        if hasattr(states, "shape"):
            state_dim = states.shape[-1]
        else:
            state_dim = np.asarray(states).shape[-1]
        if state_dim == len(indices):
            return states
        if state_dim <= max(indices):
            raise ValueError(
                f"Cannot select state_indices={indices} from state dim {state_dim}."
            )

        if torch.is_tensor(states):
            index_tensor = torch.as_tensor(indices, device=states.device)
            return states.index_select(-1, index_tensor)
        return np.asarray(states)[..., indices]

    @torch.no_grad()
    def extract_rlt_obs(
        self,
        env_obs: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        if not self.config.use_rlt or not hasattr(self, "rlt_module"):
            raise ValueError("extract_rlt_obs requires openpi.use_rlt=True.")

        to_process_obs = self.obs_processor(env_obs)
        processed_obs = self.input_transform(to_process_obs, transpose=False)
        processed_obs = self.precision_processor(processed_obs)
        observation = _model.Observation.from_dict(processed_obs)

        prefix_output, prefix_pad_masks, past_key_values, lang_tokens, state = (
            self._build_rlt_prefix_cache(observation, train=False)
        )
        rlt_prefix_output, rlt_prefix_mask = self._select_rlt_prefix_embeddings(
            prefix_output, prefix_pad_masks, lang_tokens
        )
        rlt_param = next(self.rlt_module.parameters())
        rlt_prefix_output = rlt_prefix_output.to(
            device=rlt_param.device, dtype=rlt_param.dtype
        )
        rlt_mask = rlt_prefix_mask if self.config.rlt_use_mask else None
        z_rl = self.rlt_module.encode_flat(rlt_prefix_output, rlt_mask).to(
            dtype=torch.float32
        )

        outputs = self._sample_actions_with_prefix_cache(
            state,
            prefix_output,
            prefix_pad_masks,
            past_key_values,
            mode="eval",
            compute_values=False,
        )
        ref_chunk = self.output_transform(
            {"actions": outputs["actions"], "state": observation.state}
        )["actions"]
        raw_proprio = self._select_configured_state(env_obs["states"])
        if (
            isinstance(self.config.config_name, str)
            and "maniskill" in self.config.config_name.lower()
        ):
            state_dim = (
                raw_proprio.shape[-1]
                if hasattr(raw_proprio, "shape")
                else np.asarray(raw_proprio).shape[-1]
            )
            proprio = observation.state[..., :state_dim]
        else:
            proprio = raw_proprio
        if not torch.is_tensor(proprio):
            proprio = torch.as_tensor(proprio)

        return {
            "z_rl": z_rl,
            "proprio": proprio.to(device=z_rl.device, dtype=torch.float32),
            "ref_chunk": ref_chunk.to(device=z_rl.device, dtype=torch.float32),
        }

    def prepare_dagger_sft_batch(self, batch):
        """Prepare replay-buffer samples for DAgger SFT updates."""
        device = next(self.parameters()).device
        obs_dict = {}
        obs_prefix_keys = [k for k in batch.keys() if k.startswith("observation/")]
        for key in obs_prefix_keys:
            obs_dict[key] = batch[key]
        if "tokenized_prompt" in batch:
            obs_dict["tokenized_prompt"] = batch["tokenized_prompt"]
        if "tokenized_prompt_mask" in batch:
            obs_dict["tokenized_prompt_mask"] = batch["tokenized_prompt_mask"]

        bsz = batch["action"].shape[0]
        if "model_action" in batch:
            actions = (
                batch["model_action"]
                .reshape(bsz, self.config.action_horizon, self.config.action_dim)
                .clone()
            )
            processed_obs = self.input_transform(obs_dict, transpose=False)
            processed_obs = self.precision_processor(processed_obs)
            observation = _model.Observation.from_dict(processed_obs)
        else:
            obs_dict["actions"] = batch["action"].reshape(
                bsz, self.config.action_chunk, -1
            )
            obs_dict["prompt"] = ["empty" for _ in range(bsz)]
            processed_obs = self.input_transform(obs_dict, transpose=False)
            if "tokenized_prompt" in batch:
                processed_obs["tokenized_prompt"] = batch["tokenized_prompt"]
            if "tokenized_prompt_mask" in batch:
                processed_obs["tokenized_prompt_mask"] = batch["tokenized_prompt_mask"]
            processed_obs = self.precision_processor(processed_obs)
            observation = _model.Observation.from_dict(processed_obs)
            actions = processed_obs["actions"].clone()
            processed_obs.pop("actions")

        register_pytree_dataclasses(observation)
        observation = tree_map(
            lambda x: torch.as_tensor(x, device=device).contiguous().clone(),
            observation,
        )
        return {
            "observation": observation,
            "actions": actions.to(torch.float32).to(device),
        }

    def prepare_lerobot_sft_batch(self, batch):
        """Prepare replay-buffer samples for DAgger SFT updates."""
        device = next(self.parameters()).device
        obs_dict = {}
        raw_obs_keys = [
            k
            for k in batch.keys()
            if k
            in [
                "image",
                "wrist_image",
                "extra_view_image",
                "extra_view_image-0",
                "extra_view_image-1",
                "state",
            ]
        ]
        _merge_keys = ["extra_view_image-0", "extra_view_image-1"]
        merge_extra = "extra_view_image" not in raw_obs_keys and all(
            k in raw_obs_keys for k in _merge_keys
        )
        for key in raw_obs_keys:
            # process other keys
            if merge_extra and key in _merge_keys:
                continue
            else:
                obs_dict[f"observation/{key}"] = batch[key]
        if merge_extra:
            obs_dict["observation/extra_view_image"] = []
            for key in _merge_keys:
                obs_dict["observation/extra_view_image"].append(batch[key])
            obs_dict["observation/extra_view_image"] = torch.stack(
                obs_dict["observation/extra_view_image"], dim=1
            )

        bsz = batch["actions"].shape[0]
        obs_dict["actions"] = batch["actions"].reshape(
            bsz, self.config.action_chunk, -1
        )
        obs_dict["prompt"] = batch["task"]
        processed_obs = self.input_transform(obs_dict, transpose=False)
        processed_obs = self.precision_processor(processed_obs)
        observation = _model.Observation.from_dict(processed_obs)
        actions = processed_obs["actions"].clone()
        processed_obs.pop("actions")
        register_pytree_dataclasses(observation)
        observation = tree_map(
            lambda x: torch.as_tensor(x, device=device).contiguous().clone(),
            observation,
        )
        return {
            "observation": observation,
            "actions": actions.to(torch.float32).to(device),
        }

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        **kwargs,
    ) -> dict[str, Any]:
        # get kwargs
        compute_values = kwargs.get("compute_values", False)
        chains = forward_inputs["chains"]
        denoise_inds = forward_inputs["denoise_inds"]
        # input transform — micro 안에서 교사·학생 호출과 나눠 쓰는 공유 캐시 경로 (2026-09-17, 속도만; 값 동일. _opsd_obs_shared 주석 참조)
        images, img_masks, state = self._opsd_obs_shared(forward_inputs)
        lang_tokens = forward_inputs["tokenized_prompt"]          # input_transform/preprocess 가 그대로 통과시키던 바로 그 텐서
        lang_masks = forward_inputs["tokenized_prompt_mask"]
        # transfer to device
        device = chains.device
        images = [img.to(device) for img in images]
        img_masks = [img_mask.to(device) for img_mask in img_masks]
        state = state.to(device)
        # get log prob
        log_probs, value_t, entropy, values_teacher = self.get_log_prob_value(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            chains,
            denoise_inds,
            compute_values,
            bc_target=kwargs.get("opsd_bc_target", None),
        )
        log_probs = log_probs[
            :, :, : self.config.action_chunk, : self.config.action_env_dim
        ]
        entropy = entropy[
            :, :, : self.config.action_chunk, : self.config.action_env_dim
        ]
        # post process
        log_probs = log_probs.mean(dim=1)
        entropy = entropy.mean(dim=[1, 2, 3], keepdim=False)[
            :, None
        ]  # [:,None] to align with loss-mask shape
        value_t = value_t.mean(dim=-1, keepdim=False)
        out = {
            "logprobs": log_probs,
            "values": value_t,
            "entropy": entropy,
        }
        if kwargs.get("return_means", False) and getattr(self, "_last_mean", None) is not None:
            out["x_t_mean"] = self._last_mean
            out["x_t_std"] = self._last_std
        if values_teacher is not None:
            out["values_teacher"] = values_teacher
        if getattr(self, "_joint_bc", None) is not None:      # 결합 BC (2026-09-06)
            out.update(self._joint_bc)
            self._joint_bc = None
        return out

    def nft_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        **kwargs,
    ) -> dict[str, Any]:
        """Compute velocity v_theta at explicit (x_t, timesteps) for NFT loss."""
        # obs process
        observation = self.input_transform(forward_inputs, transpose=False)
        observation = _model.Observation.from_dict(observation)
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=False)
        )
        # move device
        device = next(self.parameters()).device
        images = [img.to(device) for img in images]
        img_masks = [m.to(device) for m in img_masks]
        state = state.to(device)
        # nft inputs
        nft_inputs = kwargs["nft_inputs"]
        x_t = nft_inputs["x_t"].to(device)
        t = nft_inputs["timesteps"].to(device)
        # get v_theta
        _, prefix_pad_masks, past_key_values = self._build_prefix_cache(
            images, img_masks, lang_tokens, lang_masks
        )
        compute_values = kwargs.get("compute_values", False)
        v_theta, suffix_out = self.get_velocity(
            state, x_t, t, prefix_pad_masks, past_key_values
        )
        v_theta = v_theta[:, : self.config.action_chunk, :]
        # result
        result: dict[str, Any] = {"v_theta": v_theta, "x_t": x_t, "timesteps": t}
        if compute_values and self.config.add_value_head:
            result["values"] = self._compute_value_from_suffix(suffix_out)[:, None]
        return result

    def obs_processor(self, env_obs):
        env_states = self._select_configured_state(env_obs["states"])
        processed_obs = {
            "observation/image": env_obs["main_images"],
            "prompt": env_obs["task_descriptions"],
        }
        if "calvin" in self.config.config_name:
            state = env_states
            processed_obs["observation/state_ee_pos"] = state[:, :3]
            processed_obs["observation/state_ee_rot"] = state[:, 3:6]
            processed_obs["observation/state_gripper"] = state[:, 6:7]
        else:
            processed_obs["observation/state"] = env_states
        if env_obs["wrist_images"] is not None:
            processed_obs["observation/wrist_image"] = env_obs["wrist_images"]
        if env_obs["extra_view_images"] is not None:
            processed_obs["observation/extra_view_image"] = env_obs["extra_view_images"]
        return processed_obs

    def precision_processor(self, processed_obs):
        device = next(self.parameters()).device
        for key, value in processed_obs.items():
            if isinstance(value, list):
                processed_obs[key] = [
                    item.to(device=device).contiguous()
                    if torch.is_tensor(item)
                    else item
                    for item in value
                ]
            elif torch.is_tensor(value):
                processed_obs[key] = value.to(device=device).contiguous()
            elif isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    processed_obs[key][sub_key] = sub_value.to(
                        device=device
                    ).contiguous()
        return processed_obs

    def predict_action_batch(
        self,
        env_obs,
        mode: Literal["train", "eval"] = "train",
        compute_values=True,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        to_process_obs = self.obs_processor(env_obs)  # env obs -> policy input obs
        processed_obs = self.input_transform(
            to_process_obs, transpose=False
        )  # policy input obs -> model input obs
        processed_obs = self.precision_processor(
            processed_obs
        )  # obs precision processor
        observation = _model.Observation.from_dict(processed_obs)

        is_dsrl_active = self.config.use_dsrl
        if is_dsrl_active:
            # DSRL mode (both train and eval)

            # Step 1: SAC agent outputs noise
            dsrl_obs = {"images": [env_obs["main_images"]], "states": env_obs["states"]}

            noise_actions, noise_logprob, _ = self.sac_forward(
                dsrl_obs, train=False, mode=mode
            )

            # Step 2: Use noise to sample actual actions from diffusion model
            outputs = self.sample_actions(
                observation,
                noise=noise_actions,
                mode="eval",
                compute_values=compute_values,
            )

            # Step 3: Extract actual actions for environment interaction
            real_actions = self.output_transform(
                {"actions": outputs["actions"], "state": observation.state}
            )["actions"]

            # Return actual actions to environment, but forward_inputs stores noise.
            actions = real_actions
            prev_logprobs = noise_logprob  # SAC noise logprob
            prev_values = outputs.get("prev_values")
            forward_action = noise_actions  # Used for SAC training

        else:
            # Non-DSRL or eval mode
            outputs = self.sample_actions(
                observation, mode=mode, compute_values=compute_values
            )
            actions = self.output_transform(
                {"actions": outputs["actions"], "state": observation.state}
            )["actions"]
            prev_logprobs = outputs["prev_logprobs"]
            prev_values = outputs["prev_values"]
            forward_action = None

        forward_inputs = {
            "chains": outputs["chains"],
            "denoise_inds": outputs["denoise_inds"],
            "tokenized_prompt": processed_obs["tokenized_prompt"],
            "tokenized_prompt_mask": processed_obs["tokenized_prompt_mask"],
            # "action" is the env-executed action, and "model_action" is the original output by the model.
            # For small models, they are consistent. For large models (like pi), "action" is the result after output_transform.
            # For realworld human-in-the-loop training, only "action" can be provided by human.
            "action": actions.reshape(actions.shape[0], -1).contiguous(),
            "model_action": outputs["actions"]
            .reshape(outputs["actions"].shape[0], -1)
            .contiguous(),
        }
        if forward_action is not None:
            forward_inputs["action"] = forward_action

        if self.config.is_nft:
            nft_outputs = {
                key: value for key, value in outputs.items() if key.startswith("nft_")
            }
            forward_inputs.update(nft_outputs)

        # Clone observations to avoid cross-step reference issues.
        cloned_obs = copy_dict_tensor(
            {k: v for k, v in to_process_obs.items() if k != "prompt"}
        )
        forward_inputs.update(cloned_obs)

        result = {
            "prev_logprobs": prev_logprobs,
            "prev_values": prev_values,
            "forward_inputs": forward_inputs,
        }
        return actions, result

    @torch.no_grad()
    def sample_actions(
        self,
        observation: _model.Observation,
        noise=None,
        mode="train",
        compute_values=True,
    ) -> torch.Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = observation.state.shape[0]
        device = observation.state.device
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)
        else:
            # DSRL: SAC provides noise, convert dtype to match action_in_proj
            noise = noise.to(self.action_in_proj.weight.dtype)

        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=False)
        )

        prefix_output, prefix_pad_masks, past_key_values = self._build_prefix_cache(
            images, img_masks, lang_tokens, lang_masks
        )

        return self._sample_actions_with_prefix_cache(
            state,
            prefix_output,
            prefix_pad_masks,
            past_key_values,
            noise=noise,
            mode=mode,
            compute_values=compute_values,
        )

    def _sample_actions_with_prefix_cache(
        self,
        state,
        prefix_output,
        prefix_pad_masks,
        past_key_values,
        noise=None,
        mode="train",
        compute_values=True,
    ) -> torch.Tensor:
        # ── critic best-of-K (2026-09-11 사용자 지시 "#2"): 학습 롤아웃에서 같은 prefix 캐시로 디노이즈를 K번 돌려
        #   prev_values(디노이즈 스텝 평균 V) 가 최대인 표본을 실행한다. 학습된 critic(성패 AUC 0.86~0.93)을 baseline 이
        #   아니라 **행동 선택기**로 쓴다 — 성공 밀도를 올려 희소 보상 태스크에서 PPO 가 켜지게. prefix 는 공유라 비용은
        #   suffix K배(롤아웃 추론은 회차의 ~1.4%). 행동분포가 max-of-K 가 되는 약한 off-policy 는 PPO clip 이 흡수한다.
        #   OPSD_BEST_OF_K=1(기본)이면 종전과 동일. eval(mode!=train)·DSRL(noise 지정)·NFT 에서는 끈다.
        import os as _os
        bsize = state.shape[0]
        device = state.device
        num_steps = self.config.num_steps
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)
        else:
            # DSRL: SAC provides noise, convert dtype to match action_in_proj
            noise = noise.to(self.action_in_proj.weight.dtype)

        x_t = noise
        # add sde sample and traj collect
        chains = []
        log_probs = []
        values = []
        chains.append(x_t)

        # add value based on the vlm for pi05, expert for pi0
        if self.use_vlm_value:
            values_vlm = self.get_value_from_vlm(prefix_output, pad_mask=prefix_pad_masks)
        if self.config.joint_logprob:
            initial_log_prob = self.get_logprob_norm(
                x_t, torch.zeros_like(noise), torch.ones_like(noise)
            )
            log_probs.append(initial_log_prob)

        # In the joint logprob mode, we need to sample the logprob for each denoise step
        # In the non-joint logprob mode, only one denoise step is sampled and ode-sde mix sampling is used
        # denoise index
        collect_nft_state = self.config.is_nft and mode == "train"
        if mode == "train":
            if self.config.joint_logprob or collect_nft_state:
                denoise_inds = torch.arange(num_steps)
            else:
                # sde_high_t_k (2026-08-22): SDE 스텝 추첨을 **고-t(모드 결정) 구간
                # 앞쪽 K개**로 제한. flow 의 모드 선택은 디노이즈 초반(σ 큰 쪽)에서
                # 일어나므로, 탐험 노이즈와 logprob(학습 신호)을 거기 집중시키면
                # 같은 예산에서 탐험 효율이 오른다는 가설의 스위치. 0=기존(전 구간).
                _hi = num_steps - 2 if self.config.ignore_last else num_steps - 1
                _k = int(getattr(self.config, "sde_high_t_k", 0) or 0)
                if _k > 0:
                    _hi = min(_hi, _k - 1)
                denoise_inds = torch.tensor([random.randint(0, _hi)] * num_steps)
        else:
            denoise_inds = torch.tensor([-1] * num_steps)
        denoise_inds = denoise_inds[None].repeat(bsize, 1)

        # collect nft states for nft algorithm
        nft_state = self._init_nft_state(collect_nft_state, x_t, num_steps, device)

        # denoise step
        for idx in range(num_steps):
            # sample mean var val
            if idx == denoise_inds[0][idx]:
                sample_method = self.config.noise_method
            else:
                sample_method = "flow_ode"
            x_t_prev = x_t
            x_t_mean, x_t_std, value_t, v_t = self.sample_mean_var_val(
                x_t,
                idx,
                state,
                prefix_pad_masks,
                past_key_values,
                sample_method,
                num_steps,
                compute_values,
            )
            # Euler step - use new tensor assignment instead of in-place operation
            x_t = x_t_mean + self.sample_noise(x_t.shape, device) * x_t_std
            self._update_nft_state(nft_state, idx, x_t_prev, v_t, x_t, sample_method)
            log_prob = self.get_logprob_norm(x_t, x_t_mean, x_t_std)
            # store
            values.append(value_t)
            chains.append(x_t)
            log_probs.append(log_prob)
        x_0 = x_t
        chains = torch.stack(chains, dim=1)
        # post process for logprob
        log_probs = torch.stack(log_probs, dim=1)[
            :, :, : self.config.action_chunk, : self.config.action_env_dim
        ]
        if self.config.joint_logprob:
            log_probs = log_probs.mean(dim=1)
        else:
            log_probs = log_probs[
                torch.arange(log_probs.shape[0], device=device),
                denoise_inds[:, 0],
            ]
        # post process for value
        if self.use_vlm_value:
            values = values_vlm[:, None]
        else:
            values = torch.stack(values, dim=1).mean(dim=-1, keepdim=True)
        result = {
            "actions": x_0,
            "chains": chains,
            "prev_logprobs": log_probs,
            "prev_values": values,
            "denoise_inds": denoise_inds,
        }
        if collect_nft_state:
            result.update(nft_state)
            result["nft_x0"] = x_0.detach()
        return result

    def _get_timesteps(self, denoise_steps, device):
        timesteps = torch.linspace(1, 1 / denoise_steps, denoise_steps, device=device)
        timesteps = torch.cat([timesteps, torch.zeros((1), device=device)])
        return timesteps

    def sample_mean_var_val(
        self,
        x_t,
        idx,
        state,
        prefix_pad_masks,
        past_key_values,
        sample_method,
        denoise_steps,
        compute_values=True,
        joint_prefix=None,
        extra_suffix=None,
    ):
        """
        extra_suffix=(x_t2, t2): 결합 forward 에 BC suffix 블록을 덧붙인다(get_suffix_out_joint 참조, 2026-09-06).
        joint_prefix (2026-09-05, base_ppo 에서 이식): (prefix_embs, prefix_pad_masks, prefix_att_masks) 가 오면
        KV 캐시 대신 prefix+suffix 결합 forward 로 velocity 를 구한다(get_suffix_out_joint). 기본 None = 종전 경로.
        Sample the mean, variance and value of the action at a given timestep.
        Rollout sample (idx is int) and actor get_log_prob_value (idx is tensor)
        will load this function. `sample_method` is one of flow_ode/flow_sde/
        flow_cps/flow_noise.
        """
        # expand the shape
        bsize = state.shape[0]
        device = state.device
        if isinstance(idx, int):
            idx = torch.full((), idx, device=device).expand(bsize)
        # build parameters
        noise_level = self._get_noise_level(device=device, dtype=x_t.dtype)
        timesteps = self._get_timesteps(denoise_steps, device)
        # input parameters
        t_input = timesteps[idx]
        delta = timesteps[idx] - timesteps[idx + 1]
        # velocity prediction
        if joint_prefix is not None:
            suffix_out, prefix_output = self.get_suffix_out_joint(
                *joint_prefix, state, x_t, t_input, extra_suffix=extra_suffix
            )
            v_t = self.action_out_proj(suffix_out)
            self._joint_prefix_output = prefix_output
        else:
            v_t, suffix_out = self.get_velocity(
                state, x_t, t_input, prefix_pad_masks, past_key_values
            )
        # value prediction
        if (
            self.config.add_value_head
            and compute_values
            and not self.config.value_after_vlm
        ):
            value_t = self._compute_value_from_suffix(suffix_out)
        else:
            value_t = torch.zeros((bsize), device=device)
        # sample mean and variance
        delta = delta[:, None, None].expand_as(x_t)
        t_input = t_input[:, None, None].expand_as(x_t)
        x0_pred = x_t - v_t * t_input
        x1_pred = x_t + v_t * (1 - t_input)

        if sample_method == "flow_ode":
            x0_weight = 1 - (t_input - delta)
            x1_weight = t_input - delta
            x_t_std = torch.zeros_like(t_input)
        elif sample_method == "flow_sde":
            denom_timesteps = torch.where(timesteps == 1, timesteps[1], timesteps)
            sigma_ratio = timesteps / (1 - denom_timesteps)
            sigmas = noise_level * torch.sqrt(sigma_ratio)[:-1]
            sigma_i = sigmas[idx][:, None, None].expand_as(x_t)
            x0_weight = torch.ones_like(t_input) - (t_input - delta)
            x1_weight = t_input - delta - sigma_i**2 * delta / (2 * t_input)
            x_t_std = torch.sqrt(delta) * sigma_i
        elif sample_method == "flow_cps":
            pi = torch.pi
            cos_term = torch.cos(pi * noise_level / 2).to(device)
            sin_term = torch.sin(pi * noise_level / 2).to(device)
            x0_weight = torch.ones_like(t_input) - (t_input - delta)
            x1_weight = (t_input - delta) * cos_term
            x_t_std = (t_input - delta) * sin_term
        elif sample_method == "flow_noise":
            x0_weight = 1 - (t_input - delta)
            x1_weight = t_input - delta
            x_t_std = self.noise_head(suffix_out)
        else:
            raise ValueError(f"Invalid noise method: {sample_method}")
        x_t_mean = x0_pred * x0_weight + x1_pred * x1_weight
        return x_t_mean, x_t_std, value_t, v_t

    def get_suffix_out(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
            self.embed_suffix(state, x_t, timestep)
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = (
            "eager"  # noqa: SLF001
        )

        with self.opsd_amp():                      # bf16 compute (weight 는 fp32) — opsd_amp 주석 참조
            outputs_embeds, _ = self.paligemma_with_expert.forward(
                attention_mask=full_att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=[None, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return suffix_out

    def opsd_amp(self):
        """OPSD_BF16_COMPUTE=1 이면 **트랜스포머 forward 만** bf16 autocast 로 돌린다 (2026-09-17 검증 후 도입).

        ⚠ **weight·gradient·optimizer 는 fp32 그대로다.** autocast 는 matmul 입력만 bf16 으로 내리고 master weight 는 건드리지 않는다.
          bf16 **weight 저장**은 절대 금지다 — Adam 스텝이 반-ulp(2^-9=1.95e-3) 아래로 떨어져 업데이트가 소실된다
          (엔진 openpi/__init__.py:120-143 실측표: VLM 변위 0.10x). 현재 lr=5e-6 에서는 다섯 그룹 전부 소실 구간이다.
        ⚠ logprob·행동 헤드는 이 영역 **밖**이다. suffix_out/prefix_output 을 fp32 로 되돌린 뒤 가우시안 로그밀도를 계산한다 —
          PPO ratio = exp(logp − prev_logp) 가 정밀도에 민감하고 prev_logp 는 롤아웃(fp32)에서 오므로 계통 오차가 된다.
        실측 근거(2026-09-17): ratio 오차 평균 0.098%·최대 1.69% vs 실제 신호 |ratio−1|=0.077 → 신호 대비 평균 1.3%·99%분위 10%.
          GEMM 처리량 TF32 265~350 TF vs bf16 596~650 TF = 2.02배.
        """
        import contextlib, os          # ⚠ 이 파일은 os 를 모듈 수준에서 import 하지 않는다(다른 곳도 전부 지역 import)
        if os.environ.get("OPSD_BF16_COMPUTE", "0") != "1":
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    def get_suffix_out_joint(
        self, prefix_embs, prefix_pad_masks, prefix_att_masks, state, x_t, timestep,
        extra_suffix=None,
    ):
        """prefix+suffix 를 한 번에 통과시키는 학습용 forward (2026-09-05, base_ppo 에서 이식. 기본 off).

        openpi SFT 의 결합 경로(`PaliGemmaWithExpertModel.forward(inputs_embeds=[prefix, suffix])`)를 쓴다 — 층마다
        `torch.utils.checkpoint` 가 있어 학습 모드에서 자동으로 켜져 활성값이 ~6.6배 준다(base_ppo GPU3 실측 4.7 → 0.71 GB/샘플).
        ⚠ 2026-09-05 21:45 base_ppo 검증: logprob 는 캐시 경로와 일치(상대 3e-6)했지만 prefix_output(value head 입력)이
          유효 토큰에서 1% 수준으로 달라 원인 미확정 → `train_joint_forward` 는 규명 전까지 False 로 둔다.
        """
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(
            state, x_t, timestep
        )
        backbone_dtype = self.paligemma_with_expert.paligemma.language_model.layers[
            0
        ].self_attn.q_proj.weight.dtype
        if prefix_embs.dtype != backbone_dtype:
            prefix_embs = prefix_embs.to(dtype=backbone_dtype)
        if suffix_embs.dtype != backbone_dtype:
            suffix_embs = suffix_embs.to(dtype=backbone_dtype)
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        self._joint_extra_suffix_out = None
        if extra_suffix is not None:
            # ── suffix 2블록 결합 forward (2026-09-06, 사용자 지시 "PPO 결과를 학생으로 대신 써라")
            #   PPO 의 (x_t, t_sde) 블록 S1 과 BC 의 (x_t^bc, t_bc) 블록 S2 를 **같은 prefix** 뒤에 나란히 붙인다.
            #   마스크: S1·S2 는 각자 prefix 와 자기 블록만 본다(서로 못 봄), prefix 는 둘 다 못 본다.
            #   position_ids: S2 는 S1 과 같은 자리(prefix 바로 뒤)를 쓴다 — 마스크로 분리돼 있으니 RoPE 는 동일해야 등가.
            #   adaRMS cond: 블록마다 timestep 이 다르므로 토큰별 cond [B, S1+S2, D] 로 준다(_patch_adarms_tokenwise_cond).
            #   → prefix(Gemma 2B, ~85% 연산) 를 한 번만 계산·역전파한다. S1 출력은 단일 suffix 결합 forward 와 등가.
            x_t2, t2 = extra_suffix
            s2_embs, s2_pad, s2_att, cond2 = self.embed_suffix(state, x_t2, t2)
            if s2_embs.dtype != backbone_dtype:
                s2_embs = s2_embs.to(dtype=backbone_dtype)
            B, P = prefix_embs.shape[0], prefix_embs.shape[1]
            S1, S2 = suffix_embs.shape[1], s2_embs.shape[1]
            m2 = make_att_2d_masks(torch.cat([prefix_pad_masks, s2_pad], 1),
                                   torch.cat([prefix_att_masks, s2_att], 1))     # prefix + S2 기준 마스크
            N = P + S1 + S2
            full = torch.zeros(B, N, N, dtype=att_2d_masks.dtype, device=att_2d_masks.device)
            full[:, : P + S1, : P + S1] = att_2d_masks       # prefix + S1 (원본 그대로; prefix→S1 은 이미 0)
            full[:, P + S1 :, :P] = m2[:, P:, :P]            # S2 → prefix
            full[:, P + S1 :, P + S1 :] = m2[:, P:, P:]      # S2 → S2
            att_2d_masks = full                              # S1↔S2, prefix→S2 는 0
            position_ids = torch.cat([position_ids, position_ids[:, P : P + S2]], dim=1)
            suffix_embs = torch.cat([suffix_embs, s2_embs], dim=1)
            if adarms_cond is not None:
                adarms_cond = torch.cat(
                    [adarms_cond[:, None, :].expand(B, S1, adarms_cond.shape[-1]),
                     cond2[:, None, :].expand(B, S2, cond2.shape[-1])], dim=1)
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)
        with self.opsd_amp():                      # bf16 compute — 아래에서 fp32 로 되돌린다
            (prefix_output, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
        if prefix_output is not None and prefix_output.dtype != torch.float32:
            prefix_output = prefix_output.to(dtype=torch.float32)   # value head 는 fp32
        if extra_suffix is not None:
            H = self.config.action_horizon
            self._joint_extra_suffix_out = suffix_out[:, -H:].to(dtype=torch.float32)
            suffix_out = suffix_out[:, -(S2 + H) : -S2]
        else:
            suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return suffix_out, prefix_output

    def get_velocity(self, state, x_t, timestep, prefix_pad_masks, past_key_values):
        """Compute velocity prediction v_t and raw suffix_out at a given timestep."""
        suffix_out = self.get_suffix_out(
            state, prefix_pad_masks, past_key_values, x_t, timestep
        )
        v_t = self.action_out_proj(suffix_out)
        return v_t, suffix_out

    def _build_prefix_cache(self, images, img_masks, lang_tokens, lang_masks):
        """Embed prefix tokens and compute KV cache for efficient suffix generation."""
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        with self.opsd_amp():                      # bf16 compute. KV 캐시는 bf16 그대로 두고 get_velocity 도 같은 영역에서 쓴다
            (prefix_output, _), past_key_values = self.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )
        if prefix_output is not None and prefix_output.dtype != torch.float32:
            prefix_output = prefix_output.to(dtype=torch.float32)   # value head 는 fp32
        return prefix_output, prefix_pad_masks, past_key_values

    def _compute_value_from_suffix(self, suffix_out):
        """Compute value from suffix output using value head."""
        if self.config.chunk_critic_input:
            suffix_out_value = torch.mean(
                suffix_out[:, : self.config.action_chunk], dim=1, keepdim=False
            )
        else:
            suffix_out_value = torch.mean(suffix_out, dim=1, keepdim=False)
        if self.config.detach_critic_input:
            suffix_out_value = suffix_out_value.detach()
        return self.value_head(suffix_out_value)[:, 0]

    # TODO: to check potential nan here
    def get_logprob_norm(self, sample, mu, sigma):
        # logprob = log p(x|mu,sigma) = -log(sigma) - 0.5 * log(2 * pi) - 0.5 * ((x - mu) / sigma) ** 2
        if self.config.safe_get_logprob:
            log_prob = -torch.pow((sample - mu), 2)
        else:
            mask = sigma == 0
            sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
            constant_term = -torch.log(sigma_safe) - 0.5 * torch.log(
                2 * torch.pi * torch.ones_like(sample)
            )
            exponent_term = -0.5 * torch.pow((sample - mu) / sigma_safe, 2)
            log_prob = constant_term + exponent_term
            log_prob = torch.where(mask, torch.zeros_like(log_prob), log_prob)
        return log_prob

    def preprocess_for_train(self, data):
        return data

    def get_log_prob_value(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        chains,
        denoise_inds,
        compute_values=False,
        bc_target=None,
    ):
        bsize = state.shape[0]
        batch_indices = torch.arange(bsize)
        # bc_target=a_T (2026-09-06): 결합 forward 에 학생 BC suffix 를 함께 태운다 → self._joint_bc 에 손실 저장.
        self._joint_bc = None
        _bc_pack = None
        # train_joint_forward (2026-09-05, base_ppo 에서 이식, 기본 False): KV 캐시 2-pass 대신 결합 forward.
        use_joint = bool(getattr(self.config, "train_joint_forward", False)) and not self.config.joint_logprob
        joint_prefix = None
        if use_joint:
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images, img_masks, lang_tokens, lang_masks
            )
            joint_prefix = (prefix_embs, prefix_pad_masks, prefix_att_masks)
            prefix_output, past_key_values = None, None
            if bc_target is not None:
                _aT = bc_target.to(state.device)
                _xb, _tb, _ub = self._opsd_bc_noise(_aT)
                _bc_pack = (_xb, _tb, _ub, _aT)
        else:
            assert bc_target is None, "bc_target 결합 경로는 train_joint_forward=True 에서만 지원"
            prefix_output, prefix_pad_masks, past_key_values = self._build_prefix_cache(
                images, img_masks, lang_tokens, lang_masks
            )
        chains_log_probs = []
        chains_values = []
        chains_entropy = []

        # get log prob
        if self.config.joint_logprob:
            num_steps = self.config.num_steps
            initial_log_prob = self.get_logprob_norm(
                chains[:, 0],
                torch.zeros_like(chains[:, 0]),
                torch.ones_like(chains[:, 0]),
            )
            initial_entropy = self.gaussian_entropy(torch.ones_like(chains[:, 0]))
            chains_log_probs.append(initial_log_prob)
            chains_entropy.append(initial_entropy)
        else:
            num_steps = 1
        for idx in range(num_steps):
            denoise_ind = denoise_inds[:, idx]
            chains_pre = chains[batch_indices, denoise_ind]
            chains_next = chains[batch_indices, denoise_ind + 1]
            x_t_mean, x_t_std, value_t, _ = self.sample_mean_var_val(
                chains_pre,
                denoise_ind,
                state,
                prefix_pad_masks,
                past_key_values,
                self.config.noise_method,
                self.config.num_steps,
                compute_values,
                joint_prefix=joint_prefix,
                extra_suffix=(None if _bc_pack is None else (_bc_pack[0], _bc_pack[1])),
            )
            if use_joint:
                prefix_output = self._joint_prefix_output
                if _bc_pack is not None:
                    _v2 = self.action_out_proj(self._joint_extra_suffix_out)
                    _bc = self._opsd_bc_loss(_v2, _bc_pack[2], _bc_pack[3])
                    _bc["t_mean"] = _bc_pack[1].mean().detach()
                    self._joint_bc = _bc
                    self._joint_extra_suffix_out = None
            log_probs = self.get_logprob_norm(chains_next, x_t_mean, x_t_std)
            entropy = self.gaussian_entropy(x_t_std)
            chains_log_probs.append(log_probs)
            chains_entropy.append(entropy)
            # 성공=PPO / 실패=OPSD 파이프라인용: 이 (x_t, t) 에서의 가우시안 평균·표준편차.
            # 실패 표본의 증류 타깃을 학생 샘플링 폭 안으로 클립하려면 μ 와 σ 가 필요하다
            # (2026-08-27). logprob 만으로는 μ_T 를 복원할 수 없다.
            # ⚠ 2026-09-01: 이 대입은 루프마다 덮어써서 **마지막 스텝(t≈0.1)** 값만 남는다.
            #   그 지점은 μ ≈ x_t − t·v_θ (w₀≈1, w₁≈0) 로 프롬프트 영향이 t=0.1 배로 줄고,
            #   행동이 이미 결정돼 조건화가 거의 무의미하다 → 증류항의 μ_T−μ_s 가 0 이 된다
            #   (실측: unified_sfb 의 증류손실이 4 rank 전부 0.0000).
            #   OPSD_SFB_AT_HIGHT=1 이면 **확률적 스텝**(=denoise_inds, sde_high_t_k=3 이면
            #   t∈{1.0,0.9,0.8}) 의 μ·σ 를 남긴다 — 모드 선택이 일어나고 PPO 신호도 있는 곳.
            import os as _os_sfb
            self._last_mean, self._last_std = x_t_mean, x_t_std
            if not self.use_vlm_value:
                chains_values.append(value_t)
        values_teacher = None
        if self.use_vlm_value:
            chains_values.append(self.get_value_from_vlm(prefix_output, pad_mask=prefix_pad_masks))
            if getattr(self, "value_head_teacher", None) is not None:
                with torch.no_grad():
                    values_teacher = self.get_value_from_vlm(
                        prefix_output.detach(), head=self.value_head_teacher, pad_mask=prefix_pad_masks
                    )
        chains_log_probs = torch.stack(chains_log_probs, dim=1)
        chains_values = torch.stack(chains_values, dim=1)

        # entropy is only available for flow-noise method
        if self.config.noise_method == "flow_noise":
            chains_entropy = torch.stack(chains_entropy, dim=1)
        else:
            chains_entropy = torch.zeros_like(chains_log_probs)
        return chains_log_probs, chains_values, chains_entropy, values_teacher

    def get_value_from_vlm(self, prefix_output, head=None, pad_mask=None):
        # pad_mask [B, 968] (2026-09-06): mean_token 풀링에서 **패딩 토큰을 제외**한다.
        #   원인 규명: 패딩 위치(언어 pad 176개 + 마스크된 3번째 카메라 256개) 의 쿼리 행은 attention 마스크가 전부
        #   −∞ 라 softmax 가 **시퀀스 전체에 균등**해진다 → 그 출력이 "시퀀스에 어떤 토큰이 붙어 있느냐"에 따라 변한다.
        #   그래서 prefix 만 통과시키는 캐시 경로(롤아웃) 와 prefix+suffix 결합 경로(학습) 의 prefix_output 이 1% 달랐고
        #   (2026-09-05 미해결 항목), BC suffix 블록을 덧붙이면 또 달라졌다(test_fused_bc: value Δ 1e-2 @ scale 0.09).
        #   유효 토큰만 평균하면 세 경로의 가치가 일치한다(유효 행은 유효 prefix 토큰만 본다). OPSD_VALUE_MASK_PAD=0 으로 끌 수 있다.
        # prefix_output:
        # pi05: [bs, (256 * 3 + 200) = 968, 2048]
        # pi0: [bs, (256 * 3 + 48) = 816, 1024]
        # token length
        if "pi05_" in self.config.config_name:
            lang_token_len = 200
            all_token_length = 968
        elif "pi0_" in self.config.config_name:
            lang_token_len = 48
            all_token_length = 816

        if self.config.value_vlm_mode == "mean_token":
            prefix_mask = (
                [True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True, True] * self.config.num_images_in_input
                + [False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False, False] * (3 - self.config.num_images_in_input)
                + [True] * lang_token_len
            )
        elif self.config.value_vlm_mode == "last_token":
            prefix_mask = [False] * (all_token_length - 1) + [True]
        elif self.config.value_vlm_mode == "first_token":
            prefix_mask = [True] + [False] * (all_token_length - 1)
        import os as _os_v
        if (pad_mask is not None and self.config.value_vlm_mode == "mean_token"
                and pad_mask.shape[1] == prefix_output.shape[1]):
            _m = torch.tensor(prefix_mask, device=prefix_output.device)[None, :] & pad_mask.to(prefix_output.device).bool()
            _mf = _m.to(prefix_output.dtype)[:, :, None]
            prefix_out_value = (prefix_output * _mf).sum(dim=1) / _mf.sum(dim=1).clamp_min(1.0)
        else:
            prefix_out_value = prefix_output[:, prefix_mask, :]
            prefix_out_value = prefix_out_value.mean(dim=1, keepdim=False)
        prefix_out_value = prefix_out_value.to(dtype=torch.float32)
        values_vlm = (head if head is not None else self.value_head)(prefix_out_value)[:, 0]
        return values_vlm

    def gaussian_entropy(self, sigma):
        mask = sigma == 0
        sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
        entropy = 0.5 * torch.log(2 * math.pi * math.e * (sigma_safe**2))
        return entropy

    def freeze_vlm(self):
        if self.config.train_expert_only:
            # Base freeze: paligemma (SigLIP vision encoder + Gemma)
            self.paligemma_with_expert.paligemma.eval()
            for params in self.paligemma_with_expert.paligemma.parameters():
                params.requires_grad = False

            # ========== DSRL additional freezing ==========
            if self.config.use_dsrl:
                self.logger.info(
                    "[FREEZE_VLM] DSRL mode: freezing gemma_expert parameters"
                )
                self.paligemma_with_expert.gemma_expert.eval()
                for params in self.paligemma_with_expert.gemma_expert.parameters():
                    params.requires_grad = False

                # Freeze projection layers (used in rollout/eval but not optimized).
                # Pi0 has: action_in_proj, action_out_proj, state_proj, action_time_mlp_in/out
                # Pi0.5 has: action_in_proj, action_out_proj, time_mlp_in/out (no state_proj)
                self.logger.info(
                    "[FREEZE_VLM] DSRL mode: freezing projection layers (used in rollout/eval but not optimized)"
                )
                if self.pi05:
                    projection_names = [
                        "action_in_proj",
                        "action_out_proj",
                        "time_mlp_in",
                        "time_mlp_out",
                    ]
                else:
                    projection_names = [
                        "action_in_proj",
                        "action_out_proj",
                        "state_proj",
                        "action_time_mlp",
                    ]
                frozen_count = 0
                for name, param in self.named_parameters():
                    if any(proj_name in name for proj_name in projection_names):
                        param.requires_grad = False
                        frozen_count += 1
                        if frozen_count <= 10:  # Print first 10 for brevity
                            self.logger.info(f"  Froze: {name}")
                if frozen_count > 10:
                    self.logger.info(
                        f"  ... and {frozen_count - 10} more projection layer parameters"
                    )

                # Freeze reinflow_explore_noise_net (only used in reinflow diffuser sampling)
                if hasattr(self, "reinflow_explore_noise_net"):
                    self.logger.info(
                        "[FREEZE_VLM] DSRL mode: freezing reinflow_explore_noise_net (used in non-DSRL rollout but not optimized)"
                    )
                    self.reinflow_explore_noise_net.eval()
                    noise_net_params = 0
                    for params in self.reinflow_explore_noise_net.parameters():
                        params.requires_grad = False
                        noise_net_params += params.numel()
                    self.logger.info(
                        f"  Froze {noise_net_params:,} parameters in reinflow_explore_noise_net"
                    )

    # ===== DSRL-specific methods =====

    def sac_forward(
        self, obs=None, data=None, train=False, return_dist_params=False, **kwargs
    ):
        """SAC forward pass for DSRL.

        Args:
            obs: Observation dict (preferred, matches sac_dsrl).
                 Supports two formats:
                   1. {"images": list of tensors, "states": tensor} - internal format
                   2. {"main_images": tensor, "wrist_images": tensor, "states": tensor} - env format
            data: Dictionary containing observations (legacy, for backward compatibility).
            train: Whether to use data augmentation.
            return_dist_params: Whether to return distribution parameters for logging.

        Returns:
            actions: [B, action_horizon, output_dim] - noise or actual actions
            logprobs: [B] - log probabilities
            dist_params: (mean, std) or None - distribution parameters for logging
        """
        if not self.config.use_dsrl:
            raise ValueError("sac_forward called but use_dsrl=False")

        # Support both call styles: obs (new, from sac_dsrl) or data (legacy)
        if obs is None:
            obs = data.get("obs", data) if data is not None else kwargs.get("obs", {})

        # Handle two obs formats:
        # Format 1 (internal): {"images": [...], "states": ...}
        # Format 2 (env): {"main_images": ..., "wrist_images": ..., "states": ...}
        if "images" not in obs:
            # Convert env format to internal format
            if "main_images" in obs:
                obs = {"images": [obs["main_images"]], "states": obs["states"]}
            else:
                raise ValueError(
                    f"Invalid obs format: {obs.keys()}. Expected 'images' or 'main_images' key."
                )

        # Preprocess images: resize to 64x64, use only agentview camera
        # Returns [B, 1, C, 64, 64] in [-1, 1] range (float32)
        images = self._preprocess_dsrl_images(obs["images"], train=train)
        states = self._preprocess_states(obs["states"])

        # Move to the same device as actor encoders, convert to bfloat16
        device = next(self.actor_image_encoder.parameters()).device
        images = images.to(device=device, dtype=torch.bfloat16)
        states = states.to(device=device, dtype=torch.bfloat16)

        # Extract features (using actor's independent encoder)
        image_features = self.actor_image_encoder(images)  # [B, 64]
        state_features = self.actor_state_encoder(states)  # [B, 64]
        features = torch.cat([state_features, image_features], dim=-1)  # [B, 128]

        # Sample from GaussianPolicy
        mode = kwargs.get("mode", "train")
        deterministic = mode == "eval"

        action_noise, logprobs = self.dsrl_action_noise_net.sample(
            features, deterministic=deterministic
        )

        # Optional: return distribution parameters for logging
        dist_params = None
        if return_dist_params:
            dist = self.dsrl_action_noise_net.forward(features)
            dist_params = (dist.mean, dist.stddev)

        return action_noise, logprobs, dist_params

    def sac_q_forward(
        self,
        obs=None,
        data=None,
        actions=None,
        detach_encoder=False,
        train=False,
        **kwargs,
    ):
        """Q-value forward pass for DSRL.

        Args:
            obs: Observation dict (preferred, matches sac_dsrl).
                 Supports two formats:
                   1. {"images": list of tensors, "states": tensor} - internal format
                   2. {"main_images": tensor, "wrist_images": tensor, "states": tensor} - env format
            data: Dictionary containing observations (legacy, for backward compatibility).
            actions: [B, action_dim] or [B, action_horizon, action_dim]
            detach_encoder: Whether to detach encoder gradients.
            train: Whether to use data augmentation.

        Returns:
            q_values: [B, num_q_heads] - Q-values from all Q-networks.
        """
        if not self.config.use_dsrl:
            raise ValueError("sac_q_forward called but use_dsrl=False")

        # Support both call styles: obs (new, from sac_dsrl) or data (legacy)
        if obs is None:
            obs = data.get("obs", data) if data is not None else kwargs.get("obs", {})
        if actions is None:
            actions = kwargs.get("actions")

        # Handle two obs formats:
        # Format 1 (internal): {"images": [...], "states": ...}
        # Format 2 (env): {"main_images": ..., "wrist_images": ..., "states": ...}
        if "images" not in obs:
            # Convert env format to internal format
            if "main_images" in obs:
                obs = {"images": [obs["main_images"]], "states": obs["states"]}
            else:
                raise ValueError(
                    f"Invalid obs format: {obs.keys()}. Expected 'images' or 'main_images' key."
                )

        # Preprocess images: resize to 64x64, use only agentview camera
        # Returns [B, 1, C, 64, 64] in [-1, 1] range (float32)
        images = self._preprocess_dsrl_images(obs["images"], train=train)
        states = self._preprocess_states(obs["states"])

        # Move to the same device as critic encoders, convert to bfloat16
        device = next(self.critic_image_encoder.parameters()).device
        images = images.to(device=device, dtype=torch.bfloat16)
        states = states.to(device=device, dtype=torch.bfloat16)
        actions = actions.to(device=device, dtype=torch.bfloat16)

        # Extract features (using critic's independent encoder)
        image_features = self.critic_image_encoder(images)
        state_features = self.critic_state_encoder(states)

        # Optionally detach encoder
        if detach_encoder:
            image_features = image_features.detach()
            state_features = state_features.detach()

        # Process actions (DSRL: should be noise, already flattened)
        if actions.dim() == 3:
            actions = actions[:, 0, :]  # [B, action_horizon, dim] -> [B, dim]

        # Compute Q values
        q_values = self.q_head(state_features, image_features, actions)

        return q_values

    # ===== NFT-specific methods =====

    def _init_nft_state(
        self,
        collect_nft_state: bool,
        x_t: torch.Tensor,
        num_steps: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor] | None:
        """Initialize NFT state buffers for rollout sampling."""
        if not collect_nft_state:
            return None
        return {
            "nft_step_index": torch.randint(
                0, num_steps, (x_t.shape[0],), device=device
            ),
            "nft_xcur": torch.zeros_like(x_t),
            "nft_v": torch.zeros_like(x_t),
            "nft_xnext": torch.zeros_like(x_t),
            "nft_noise_level": torch.zeros(
                x_t.shape[0], device=device, dtype=x_t.dtype
            ),
        }

    def _update_nft_state(
        self,
        nft_state: dict[str, torch.Tensor] | None,
        idx: int,
        x_t_prev: torch.Tensor,
        v_t: torch.Tensor,
        x_t: torch.Tensor,
        sample_method: str,
    ) -> None:
        """Update NFT state buffers for the selected denoising step."""
        if nft_state is None:
            return
        mask = nft_state["nft_step_index"] == idx
        if not mask.any():
            return
        mask_bc = mask[:, None, None]
        nft_state["nft_xcur"] = torch.where(
            mask_bc, x_t_prev.detach(), nft_state["nft_xcur"]
        )
        nft_state["nft_v"] = torch.where(mask_bc, v_t.detach(), nft_state["nft_v"])
        nft_state["nft_xnext"] = torch.where(
            mask_bc, x_t.detach(), nft_state["nft_xnext"]
        )
        noise_level = self._get_noise_level(
            device=x_t.device, dtype=x_t.dtype, sample_method=sample_method
        )
        nft_state["nft_noise_level"] = torch.where(
            mask,
            torch.full_like(nft_state["nft_noise_level"], float(noise_level.item())),
            nft_state["nft_noise_level"],
        )

    def _get_noise_level(
        self, device: torch.device, dtype: torch.dtype, sample_method: str | None = None
    ) -> torch.Tensor:
        method = sample_method or self.config.noise_method
        if method == "flow_ode":
            return torch.zeros((), device=device, dtype=dtype)
        if self.config.noise_anneal:
            noise_start, noise_end, anneal_steps = self.config.noise_params
            noise_level = (
                noise_start
                + (noise_end - noise_start)
                * min(self.global_step, anneal_steps)
                / anneal_steps
            )
        else:
            noise_level = self.config.noise_level
        return torch.full((), noise_level, device=device, dtype=dtype)

    def _preprocess_dsrl_images(self, images, train=False):
        """Preprocess images for DSRL: resize to 64x64, use only agentview camera.

        Args:
            images: List of tensors.
                Can be [B, H, W, C] (NHWC) from environment or
                [B, C, H, W] (NCHW) from processed data.
                For Libero: images[0] is agentview, images[1] is wrist.
            train: Whether to use data augmentation (placeholder for now).

        Returns:
            Tensor of shape [B, 1, C, 64, 64] - only agentview, resized, in [-1, 1].
        """

        # Extract only agentview camera (first image in the list)
        if isinstance(images, list):
            agentview_img = images[0]
        else:
            # Assume it's already a tensor
            agentview_img = images

        # Detect and convert NHWC -> NCHW (environment outputs NHWC)
        if agentview_img.shape[-1] == 3:
            # NHWC format: [B, H, W, C] -> [B, C, H, W]
            agentview_img = agentview_img.permute(0, 3, 1, 2)

        B, C, H, W = agentview_img.shape

        # ===== UNIFIED VALUE RANGE HANDLING =====
        # Convert to float32 and normalize to [0, 1] for PyTorch resize
        if agentview_img.dtype == torch.uint8:
            # [0, 255] -> [0, 1]
            agentview_img = agentview_img.float() / 255.0
        else:
            # Check if in [-1, 1] range
            if agentview_img.min() < 0:
                # [-1, 1] -> [0, 1]
                agentview_img = (agentview_img + 1.0) / 2.0
            # else: already in [0, 1] range, assume correctly normalized
        # ===========================================

        # Clamp to ensure valid range
        agentview_img = agentview_img.clamp(0.0, 1.0)

        # ===== GPU-ACCELERATED RESIZE (aligned with PIL behavior) =====
        # PyTorch bilinear with align_corners=False approximates PIL's behavior
        resized_img = F.interpolate(
            agentview_img,
            size=(64, 64),
            mode="bilinear",
            align_corners=False,
        )
        # =============================================================

        # Convert back to [-1, 1] range (to match PIL-based pipeline)
        resized_img = resized_img * 2.0 - 1.0  # [0, 1] -> [-1, 1]

        # Add num_images dimension: [B, C, 64, 64] -> [B, 1, C, 64, 64]
        resized_img = resized_img.unsqueeze(1)

        return resized_img

    def _preprocess_states(self, states):
        """
        Preprocess states: flatten to 2D and convert to bfloat16.

        Args:
            states: [B, ...] any shape

        Returns:
            states: [B, state_dim] flattened states as bfloat16
        """
        if states.dim() > 2:
            states = states.reshape(states.shape[0], -1)
        # Convert to bfloat16 to match encoder's dtype
        if states.dtype != torch.bfloat16:
            states = states.to(torch.bfloat16)
        return states

    def enable_torch_compile(
        self,
        mode: str = "max-autotune",
    ):
        if self.torch_compile_enabled:
            return

        self.paligemma_with_expert.paligemma.model.vision_tower.forward = torch.compile(
            self.paligemma_with_expert.paligemma.model.vision_tower.forward, mode=mode
        )

        # NOTE: paligemma.model.language_model and gemma_expert.model share the same LLM backbone.
        # Enabling cuda graph on both simultaneously causes mysterious crashes (likely due to
        # tensor aliasing in the shared computation graph). We disable cuda graph for
        # paligemma.model.language_model since it is not CPU-bound, while gemma_expert.model
        # benefits more from cuda graph.
        self.paligemma_with_expert.paligemma.model.language_model.forward = (
            torch.compile(
                self.paligemma_with_expert.paligemma.model.language_model.forward,
                mode="max-autotune-no-cudagraphs" if mode == "max-autotune" else mode,
            )
        )
        self.paligemma_with_expert.gemma_expert.model.forward = torch.compile(
            self.paligemma_with_expert.gemma_expert.model.forward,
            mode=mode,
            fullgraph=True,
        )
        self.get_logprob_norm = torch.compile(
            self.get_logprob_norm,
            mode="max-autotune-no-cudagraphs" if mode == "max-autotune" else mode,
        )

        self.torch_compile_enabled = True
