# SPDX-License-Identifier: Apache-2.0
"""Installs the MOSAR hooks in every process, Ray workers included (this directory is on PYTHONPATH).

Only import hooks are installed here; nothing heavy is imported at interpreter start-up
(Ray starts many workers, and slow start-ups make them miss the registration timeout).
  - when `rlinf.envs` / RLinf's openpi data config is imported: register the RoboLab environment
    and the `pi05_robolab_rl` config (opsd_rl/patch.py);
  - when RoboLab's runtime is imported: wrap `create_env` to apply per-environment layouts
    (opsd_rl/perenv_pose.py).
"""

import os
import sys
import importlib.util
from importlib.abc import MetaPathFinder

# 이 모듈이 import 되면 → 그때 이 부분만 등록한다
_TARGETS = {
    "rlinf.envs": "env",
    "rlinf.models.embodiment.openpi.dataconfig": "openpi",
}
_handled = set()
_verbose = True

class _PatchAfterImport(MetaPathFinder):
    """대상 모듈을 정상적으로 로드한 **직후** 우리 등록을 끼워 넣는다."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGETS or fullname in _handled:
            return None
        # find_spec 이 다시 우리를 타지 않게 먼저 표시한다(재진입 방지)
        _handled.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:
            return None
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None

        original_exec = spec.loader.exec_module
        part = _TARGETS[fullname]

        def exec_module(module, _orig=original_exec, _part=part, _name=fullname):
            _orig(module)
            try:
                import opsd_rl.patch as _patch

                _patch.apply_part(_part, verbose=True)
            except Exception as exc:  # noqa: BLE001 — 여기서 죽이면 원인이 묻힌다
                print(f"[opsd-rl] {_name} 패치 실패: {exc!r}", file=sys.stderr)

        spec.loader.exec_module = exec_module
        return spec

sys.meta_path.insert(0, _PatchAfterImport())


# RoboLab runtime hook. sys.meta_path stops at the first finder that returns a spec, so all
# hooks on the same module must live in this one finder.
_want_perenv = os.environ.get("OPSD_PERENV_POSE") == "1"
import importlib.abc as _abc
import importlib.util as _util

class _RuntimeHookFinder(_abc.MetaPathFinder):
    _done = False

    def find_module(self, fullname, path=None):  # noqa: D102
        return None

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "robolab.core.environments.runtime" or _RuntimeHookFinder._done:
            return None
        _RuntimeHookFinder._done = True
        spec = _util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return None
        _orig_exec = spec.loader.exec_module

        def exec_module(module, _o=_orig_exec):
            _o(module)
            installed = []

            _create = module.create_env

            def create_env(*a, **k):
                env, cfg = _create(*a, **k)
                if os.environ.get("OPSD_PERENV_POSE") == "1":   # 호출 시점 판정 (2026-09-05)
                    try:
                        from opsd_rl.perenv_pose import apply_perenv_pose
                        apply_perenv_pose(env)
                    except Exception as _e:
                        print(f"[OPSD] PERENV_POSE 훅 실패: {_e!r}", flush=True)
                else:
                    print("[OPSD] PERENV_POSE 미사용 (OPSD_PERENV_POSE≠1) — 배치 A 파트 없음, 이벤트(B 파트)만", flush=True)
                # ⚠ cfg 를 고친 것과 **실제로 그 값으로 돌고 있는 것**은 다르다.
                #   gym.make 가 값을 다시 덮거나 SimulationContext 가 무시할 수
                #   있으므로, 생성된 env 에서 되읽어 찍는다. 이 줄이 검증의 근거다.
                try:
                    _c = getattr(env, "cfg", None) or cfg
                    _s = _c.sim
                    print(f"[OPSD] VERIFY env.cfg  decimation={_c.decimation} "
                          f"dt={_s.dt:.6f} ({1/_s.dt:.0f}Hz) "
                          f"render_interval={_s.render_interval} "
                          f"→ 렌더 {_s.render_interval/_c.decimation:.2f} 제어스텝마다 "
                          f"· 제어 {1/(_c.decimation*_s.dt):.2f}Hz", flush=True)
                except Exception as _e:
                    print(f"[OPSD] VERIFY 실패: {_e!r}", flush=True)
                return env, cfg

            module.create_env = create_env
            installed.append("PERENV_POSE(create_env)" if _want_perenv else "VERIFY(create_env)")

            print(f"[OPSD] runtime 훅 설치: {' + '.join(installed)}", flush=True)

        spec.loader.exec_module = exec_module
        return spec

sys.meta_path.insert(0, _RuntimeHookFinder())
