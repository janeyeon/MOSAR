# Copyright 2025 The RLinf Authors.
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
# openpi model configs

import os
import pathlib

import torch
from omegaconf import DictConfig


def get_model(cfg: DictConfig, torch_dtype=None):
    import glob

    import openpi.shared.download as download
    import openpi.transforms as transforms
    import safetensors
    from openpi.training import checkpoints as _checkpoints

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi.openpi_action_model import (
        OpenPi0Config,
        OpenPi0ForRLActionPrediction,
    )

    # config
    config_name = getattr(cfg.openpi, "config_name", None)
    data_kwargs = getattr(cfg, "openpi_data", None)
    actor_train_config = get_openpi_config(
        config_name, model_path=cfg.model_path, data_kwargs=data_kwargs
    )

    actor_model_config = actor_train_config.model
    actor_model_config = OpenPi0Config(**actor_model_config.__dict__)
    override_model_config_kwargs = cfg.openpi
    if override_model_config_kwargs is not None:
        for key, val in override_model_config_kwargs.items():
            actor_model_config.__dict__[key] = val

    # load model
    checkpoint_dir = download.maybe_download(str(cfg.model_path))

    # Check if this is a checkpoint directory (saved by FSDP)
    # Check for model_state_dict/full_weights.pt (direct checkpoint) or actor/model_state_dict/full_weights.pt (from runner)
    full_weights_path = os.path.join(
        checkpoint_dir, "model_state_dict", "full_weights.pt"
    )
    actor_full_weights_path = os.path.join(
        checkpoint_dir, "actor", "model_state_dict", "full_weights.pt"
    )

    model: OpenPi0ForRLActionPrediction = OpenPi0ForRLActionPrediction(
        actor_model_config
    )
    # train expert only
    if actor_model_config.train_expert_only:
        model.freeze_vlm()

    # freeze_vision (2026-09-05, base_ppo 에서 이식): train_expert_only=False(전 파라미터)에서
    # **SigLIP 비전 인코더만** 동결한다. Gemma(언어 접지)·multi_modal_projector·action expert 는 학습.
    # FSDP 단위 분리는 openpi_action_model._no_split_modules 가 "SiglipVisionModel" 로 처리한다.
    if getattr(actor_model_config, "freeze_vision", False):
        _pg = model.paligemma_with_expert.paligemma
        _vt = getattr(_pg, "vision_tower", None)
        if _vt is None:
            _vt = _pg.model.vision_tower
        _n_frozen = 0
        for _p in _vt.parameters():
            _p.requires_grad = False
            _n_frozen += _p.numel()
        _n_total = sum(p.numel() for p in model.parameters())
        _n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[FREEZE_VISION] SigLIP vision_tower 동결: {_n_frozen/1e6:.1f}M · "
              f"학습 파라미터 {_n_train/1e6:.1f}M / 전체 {_n_total/1e6:.1f}M "
              f"({100*_n_train/_n_total:.1f}%)", flush=True)

    # ⚠ 2026-09-02: train_expert_only=False 면 VLM 도 학습 대상이라 **PPO forward 도**
    #   SigLIP/Gemma 활성값을 backward 까지 들고 있어야 한다. sft_forward 안에서만 켜면
    #   PPO 경로가 터진다(실측: train_micro_batch:2021 backward 에서 OOM, v9 09:15).
    #   여기서 전역으로 켠다 — 모든 경로(PPO·SFT)에 적용된다.
    import os as _os_gc

    # Load weights from checkpoint if it's a checkpoint directory, otherwise load from safetensors
    if os.path.exists(full_weights_path):
        # Direct checkpoint directory
        model_state_dict = torch.load(full_weights_path, map_location="cpu")
        model.load_state_dict(model_state_dict, strict=False)
    elif os.path.exists(actor_full_weights_path):
        # Checkpoint directory from runner
        model_state_dict = torch.load(actor_full_weights_path, map_location="cpu")
        model.load_state_dict(model_state_dict, strict=False)
    else:
        # Original model directory with safetensors files
        weight_paths = sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors")))
        if not weight_paths:
            weight_paths = [os.path.join(checkpoint_dir, "model.safetensors")]
        all_state_dict = {}
        for weight_path in weight_paths:
            state_dict = safetensors.torch.load_file(weight_path, device="cpu")
            all_state_dict.update(state_dict)
        model.load_state_dict(all_state_dict, strict=False)

    # ⚠ 2026-09-02: 이 한 줄이 **하루치 미스터리의 원인**이었다.
    #   gemma_pytorch.py:73 의 to_bfloat16_for_selected_params("bfloat16") 는
    #   layernorm/patch_embedding/position_embedding 만 fp32 로 남기고 **나머지 전부 bf16**.
    #   BF16 반-ulp 상대해상도 = 2^-9 ≈ 1.95e-3 인데 Adam 스텝은 ≈ lr(절대) 이라
    #   |w| 가 큰 그룹은 `w + Δw == w` 로 업데이트가 **조용히 버려진다**:
    #     group        |w|평균  상대스텝   판정      실측 변위(fmuniform 대비)
    #     expert:LN    0.0072  3.5e-03   반영      0.86x   ← fp32 예외 목록
    #     expert:other 0.0051  4.9e-03   반영      0.42x
    #     expert:proj  0.0237  1.05e-03  소실      0.17x
    #     VLM          0.336   7.4e-05   소실      0.10x
    #     vision       0.465   5.4e-05   소실      0.11x
    #   순위가 완전히 일치한다. fmuniform/ep15(JAX)은 freeze_filter=nnx.Nothing 이라
    #   trainable 파라미터를 **전부 fp32** 로 학습했다(scripts/train.py:580).
    #   OPSD_FP32=1 이면 fp32 로 학습한다. 메모리 +약 26GB/장 (Adam 상태 포함).
    import os as _os_p
    _prec = "float32" if _os_p.environ.get("OPSD_FP32", "0") == "1" else "bfloat16"
    model.paligemma_with_expert.to_bfloat16_for_selected_params(_prec)
    print(f"[opsd-prec] 학습 정밀도 = {_prec}", flush=True)
    # fsdp replace
    # model.paligemma_with_expert.replace_gemma_decoder_layers()
    # load data stats
    data_config = actor_train_config.data.create(
        actor_train_config.assets_dirs, actor_model_config
    )
    norm_stats_path = (
        data_kwargs.get("norm_stats_path") if data_kwargs is not None else None
    )
    if norm_stats_path is not None:
        norm_stats = data_config.norm_stats
        if norm_stats is None:
            norm_dir = pathlib.Path(norm_stats_path).expanduser()
            if norm_dir.is_file():
                norm_dir = norm_dir.parent
            norm_stats = _checkpoints.load_norm_stats(norm_dir.parent, norm_dir.name)
    else:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir, data_config.asset_id)
    # wrappers
    repack_transforms = transforms.Group()
    model.setup_wrappers(
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(None),
            *data_config.data_transforms.inputs,
            transforms.Normalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
    )

    return model
