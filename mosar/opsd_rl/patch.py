# SPDX-License-Identifier: Apache-2.0
"""RLinf 레지스트리에 RoboLab 환경과 openpi config 를 주입한다.

**왜 패치인가.** RLinf 는 환경을 `SupportedEnvType` enum + `get_env_cls()` 로,
openpi config 를 `_CONFIGS_DICT` 로 고른다. 둘 다 RLinf 저장소 안의 모듈 상수라
새 환경을 붙이려면 원래는 RLinf 를 수정해야 한다. 우리 코드는 opsd 아래에 두고
RLinf 는 **그대로 둔 채** 쓰는 게 유지보수에 낫다(RLinf 를 업데이트해도 충돌이 없다).

**무거운 import 를 미룬다.** 등록 자체는 가볍지만 우리 환경 클래스는 gymnasium/torch 를
끌어온다. Ray 워커가 시작할 때마다 그걸 지불하면 워커 등록 타임아웃에 걸린다
(2026-08-11 실측: 파이썬 시작 18초 → `ray.init()` 무한 대기). 그래서
`get_env_cls` 는 **호출될 때** 우리 모듈을 import 하는 얇은 래퍼로 감싼다.

호출 경로
  - Ray 워커/드라이버: `sitecustomize.py` 가 import 훅으로 `apply_part()` 를 부른다
  - 손으로 쓸 때: `opsd_rl.patch.apply()` 한 번
둘 다 여러 번 불러도 안전하다.
"""

from __future__ import annotations

import sys

_DONE: set[str] = set()


def _register_env_type() -> None:
    """`env_type: robolab` 을 RLinf 가 알아보게 한다.

    환경 클래스는 **여기서 import 하지 않는다** — `get_env_cls("robolab")` 이 실제로
    불릴 때 가져온다. 환경 워커가 아닌 프로세스(액터/롤아웃)는 그 비용을 낼 이유가 없다.
    """
    import rlinf.envs as _envs

    enum_cls = _envs.SupportedEnvType
    if "robolab" not in enum_cls._value2member_map_:
        # 표준 Enum 은 사후 확장을 지원하지 않아 aenum.extend_enum 이 하는 일을 직접 한다.
        member = object.__new__(enum_cls)
        member._name_ = "ROBOLAB"
        member._value_ = "robolab"
        enum_cls._value2member_map_["robolab"] = member
        enum_cls._member_map_["ROBOLAB"] = member
        enum_cls._member_names_.append("ROBOLAB")
        # ⚠ `setattr(enum_cls, "ROBOLAB", member)` 는 하면 안 된다 — EnumType 이
        #   "cannot reassign member" 로 막는다. `_member_map_` 에 넣은 것만으로도
        #   `SupportedEnvType.ROBOLAB` / `SupportedEnvType("robolab")` 둘 다 동작한다.

    original = getattr(_envs, "_opsd_original_get_env_cls", _envs.get_env_cls)

    def get_env_cls(env_type: str, env_cfg=None):
        if str(env_type) == "robolab":
            from opsd_rl.robolab_env import RoboLabRLEnv  # 여기서만 무거운 import

            return RoboLabRLEnv
        return original(env_type, env_cfg)

    _envs._opsd_original_get_env_cls = original
    _envs.get_env_cls = get_env_cls

    # `from rlinf.envs import get_env_cls` 로 **이미 이름을 복사해 간** 모듈들도 갈아끼운다.
    # (env_worker 가 import 시점에 복사하므로 모듈 속성만 바꾸면 반영되지 않는다)
    for mod_name in ("rlinf.workers.env.env_worker",):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "get_env_cls"):
            mod.get_env_cls = get_env_cls


def _register_openpi_configs() -> None:
    """`actor.model.openpi.config_name` 으로 고를 수 있게 우리 config 를 등록한다."""
    from rlinf.models.embodiment.openpi import dataconfig as _dc

    from opsd_rl.openpi_config import CONFIGS

    for cfg in CONFIGS:
        _dc._CONFIGS_DICT[cfg.name] = cfg
        if cfg not in _dc._CONFIGS:
            _dc._CONFIGS.append(cfg)


_PARTS = {
    "env": _register_env_type,
    "openpi": _register_openpi_configs,
}


def apply_part(part: str, verbose: bool = False) -> None:
    """한 부분만 등록한다 (import 훅이 부른다). 이미 했으면 아무것도 하지 않는다."""
    if part in _DONE:
        return
    fn = _PARTS.get(part)
    if fn is None:
        raise ValueError(f"모르는 패치 부분: {part!r}")
    fn()
    _DONE.add(part)
    if verbose:
        print(f"[opsd-rl] RLinf 패치 적용: {part}")


def apply(verbose: bool = True) -> None:
    """전부 등록한다. 손으로 쓸 때(스모크 테스트 등) 쓴다."""
    for part in _PARTS:
        apply_part(part, verbose=False)
    if verbose:
        print("[opsd-rl] RLinf 패치 적용: env_type=robolab, "
              "openpi config=pi05_robolab_rl / pi05_robolab_v11_rl")
