#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""RL 체크포인트(RLinf FSDP) → openpi 가 **서빙할 수 있는** 형태로 뽑는다.

왜 필요한가
    RLinf 가 저장하는 `global_step_N/actor/model_state_dict/full_weights.pt` 는
    `OpenPi0ForRLActionPrediction` 의 state dict 다. 이 클래스는 `PI0Pytorch` 를
    **상속**하고 RL 용 모듈(value head 등)을 더한 것이라, 그 여분을 떼면 그대로
    PI0Pytorch 가중치가 된다.

    openpi 의 `serve_policy.py` 는 체크포인트 디렉토리에 `model.safetensors` 가 있으면
    PyTorch 판으로 로드한다(`policy_config.create_trained_policy`). 그래서 여기서
    safetensors 로 저장해 두면 **base 와 완전히 같은 경로**로 서빙·평가할 수 있다 —
    base vs RL 비교에서 하네스 차이가 개입하지 않는다.

사용법
    ./export_rl_ckpt.py --ckpt <...>/checkpoints/global_step_15 --out <...>/rl_step15_pytorch
    (--config 는 학습 시작점과 같아야 한다. 기본 pi05_droid_jointpos = action_horizon 15)

평가는 base 와 동일하게:
    serve_policy.py --port P policy:checkpoint --policy.config=pi05_droid_jointpos \
        --policy.dir=<out>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="RLinf 체크포인트 (global_step_N)")
    ap.add_argument("--out", required=True, help="내보낼 디렉토리")
    ap.add_argument("--config", default="pi05_droid_jointpos", help="openpi config 이름")
    ap.add_argument(
        "--assets-from",
        required=True,
        help="norm stats 를 가져올 디렉토리(학습 시작점)",
    )
    args = ap.parse_args()

    import safetensors.torch
    import torch
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.training import config as _config

    ckpt = pathlib.Path(args.ckpt)
    weights = ckpt / "actor" / "model_state_dict" / "full_weights.pt"
    if not weights.is_file():
        weights = ckpt / "model_state_dict" / "full_weights.pt"
    if not weights.is_file():
        print(f"가중치를 못 찾았다: {ckpt}", file=sys.stderr)
        return 1

    train_cfg = _config.get_config(args.config)
    print(f"[export] 모델 뼈대: {args.config} (action_horizon={train_cfg.model.action_horizon})")
    model = PI0Pytorch(config=train_cfg.model)
    want = set(model.state_dict().keys())

    print(f"[export] 읽는 중: {weights} ({weights.stat().st_size / 1e9:.1f} GB)")
    sd = torch.load(weights, map_location="cpu", mmap=True, weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd and not any(k in want for k in sd):
        sd = sd["state_dict"]

    # ── LoRA 병합 (2026-09-05, purePPO_lora): RLinf 공용 LoRA 경로(peft)로 학습한 체크포인트는 paligemma 아래에
    #    `base_model.model.` 접두사와 `lora_A/lora_B` 가 붙는다. 서빙은 평범한 PI0Pytorch 가중치를 기대하므로
    #    W' = W + (alpha/r)·B·A 로 병합하고 접두사를 떼어 낸다. peft 의 merge_and_unload 로 수치 그대로 계산한다.
    lora_keys = [k for k in sd if ".lora_A." in k or ".lora_B." in k]
    if lora_keys:
        import re
        from peft import LoraConfig, get_peft_model
        r_dim = sd[lora_keys[0]].shape[0] if ".lora_A." in lora_keys[0] else sd[lora_keys[0]].shape[1]
        print(f"[export] LoRA 감지: {len(lora_keys)}개 텐서, rank={r_dim} → base 에 병합 (alpha=rank, 스케일 1.0)")
        # RLinf rlinf/models/__init__.py 와 같은 LoraConfig 로 같은 자리에 LoRA 를 끼운 뒤 state dict 를 통째로 넣고 병합한다.
        lora_cfg = LoraConfig(r=r_dim, lora_alpha=r_dim, lora_dropout=0.0, init_lora_weights="gaussian",
                              target_modules=["proj", "qkv", "fc1", "fc2", "q", "kv", "fc3", "out_proj",
                                              "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"])
        model.paligemma_with_expert.paligemma = get_peft_model(model.paligemma_with_expert.paligemma, lora_cfg)
        want_lora = set(model.state_dict().keys())
        missing_l = sorted(want_lora - set(sd.keys()))
        if missing_l:
            print(f"⚠ LoRA 모델 키 부족(예: {missing_l[:5]}) — 내보내지 않는다", file=sys.stderr); return 3
        model.load_state_dict({k: sd[k] for k in want_lora}, strict=True)
        model.paligemma_with_expert.paligemma = model.paligemma_with_expert.paligemma.merge_and_unload()
        sd = model.state_dict()          # 병합된 평범한 PI0Pytorch 가중치 (RL 여분 없음)
        print(f"[export] 병합 완료: 키 {len(sd)}개")

    have = set(sd.keys())
    extra = sorted(have - want)      # RL 전용(value head 등) — 서빙에는 필요 없다
    missing = sorted(want - have)
    print(f"[export] 키: 모델 {len(want)} / 체크포인트 {len(have)} "
          f"→ 여분 {len(extra)}개, 부족 {len(missing)}개")
    if extra[:5]:
        print(f"         여분 예: {extra[:5]}")
    if missing:
        # 하나라도 비면 서빙 시 조용히 초기값이 쓰인다. 그건 다른 모델이다.
        print(f"⚠ 부족한 키가 있다(예: {missing[:5]}) — 내보내지 않는다", file=sys.stderr)
        return 2

    filtered = {k: sd[k] for k in want}
    model.load_state_dict(filtered, strict=True)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # save_model 은 공유(tied) 텐서를 알아서 처리한다 — 수동 저장보다 안전하다.
    safetensors.torch.save_model(model, str(out / "model.safetensors"))
    print(f"[export] 저장: {out / 'model.safetensors'}")

    # norm stats 는 학습 시작점 것을 그대로 쓴다(RL 은 통계를 바꾸지 않는다).
    src = pathlib.Path(args.assets_from)
    for sub in ("assets", "droid"):
        if (src / sub).is_dir() and not (out / sub).exists():
            shutil.copytree(src / sub, out / sub)
    (out / "config.json").write_text(json.dumps({
        "action_dim": train_cfg.model.action_dim,
        "action_horizon": train_cfg.model.action_horizon,
        "exported_from": str(ckpt),
        "openpi_config": args.config,
    }, indent=2))
    ns = out / "assets" / "droid" / "norm_stats.json"
    print(f"[export] norm stats: {ns} {'OK' if ns.is_file() else '없음 ⚠'}")
    print(f"[export] 서빙: serve_policy.py --port P policy:checkpoint "
          f"--policy.config={args.config} --policy.dir={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
