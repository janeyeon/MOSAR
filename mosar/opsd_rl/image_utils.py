# SPDX-License-Identifier: Apache-2.0
"""이미지 전처리 — 서빙 경로와 **같은 그림**을 만드는 게 유일한 목적.

`Pi0DroidJointposClient` 는 카메라 관측을 `openpi_client.image_tools.resize_with_pad`
로 224x224 로 줄여 서버에 보낸다. RL 롤아웃도 같은 변환을 써야 SFT/base 체크포인트가
학습·평가 때와 같은 분포를 본다. 다만 numpy 판은 env 마다 CPU 왕복이 생기므로
torch/GPU 배치 판을 쓴다. 두 판이 실제로 같은지는 `smoke_test.py --check-resize` 가 잰다.

rlinf 를 import 하지 않는다 — 이 검증은 프레임워크 없이도 돌아야 한다.
"""

from __future__ import annotations

import torch


def resize_with_pad_torch(images: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """`openpi_client.image_tools.resize_with_pad` 의 torch/배치 판.

    Args:
        images: uint8 [B, H, W, C] (RoboLab 카메라 관측 그대로)
        height, width: 목표 크기

    Returns:
        uint8 [B, height, width, C]. 종횡비를 유지해 축소한 뒤 **0 으로 패딩**하고,
        패딩은 한쪽에 몰지 않고 가운데 정렬한다(numpy 판과 같은 규약).
    """
    if images.shape[1] == height and images.shape[2] == width:
        return images

    b, h, w, c = images.shape
    ratio = max(w / width, h / height)
    new_w = max(1, int(w / ratio))
    new_h = max(1, int(h / ratio))

    # bilinear + antialias: PIL 의 축소와 가장 가까운 조합. uint8 → float → uint8.
    x = images.permute(0, 3, 1, 2).float()
    x = torch.nn.functional.interpolate(
        x, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True
    )
    x = x.round().clamp_(0, 255)

    pad_h = height - new_h
    pad_w = width - new_w
    # (left, right, top, bottom) — 가운데 정렬
    x = torch.nn.functional.pad(
        x, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2), value=0
    )
    return x.permute(0, 2, 3, 1).to(torch.uint8)
