# SPDX-License-Identifier: Apache-2.0
"""Evaluation-side hooks for RoboLab's policy client (this directory is on the client's PYTHONPATH).

  - OPSD_EVAL_INSTRUCTIONS_JSON={"prompts": [...]}: environment e is given prompts[e % len], so one
    client process evaluates many phrasings at once;
  - per-environment object layouts, the same as in training (opsd_rl/perenv_pose.py).
"""

import os
import sys

# ── env 별 지시문 주입 (2026-09-20 19:xx) — 평가 한 프로세스가 **env 마다 다른 문장**을 돈다.
#   OPSD_EVAL_INSTRUCTIONS_JSON=/path.json  ({"prompts": [문장, …]}) 이면 env_id → prompts[env_id % len] 로 바꾼다.
#   왜 여기서: 러너는 env_cfg.instruction 하나를 전 env 에 쓰고 base_client.InferenceClient.infer(obs, instruction, env_id=…)
#   가 env 마다 서버에 요청을 꾸린다 — 이 한 점만 덮으면 정책이 받는 프롬프트가 env 별로 갈린다.
#   (pi0_family.client 는 infer/infer_batch 를 덮지 않는다 — 2026-09-20 확인. 덮는 클라이언트가 생기면 이 훅은 빗나간다.)
#   성공 판정은 기하라 지시문과 무관하고, 결과 jsonl 의 env_id 로 문장을 되찾는다(eval_final.sh).
#   ⚠ OPSD_EVAL_INSTRUCTION(단일) 과 같이 켜면 단일 쪽이 env_cfg 를 바꾸고 이 훅이 요청을 바꾼다 — 같이 쓰지 않는다.
_want_multi_instr = os.environ.get("OPSD_EVAL_INSTRUCTIONS_JSON", "")
if _want_multi_instr:
    import importlib.abc as _abc2
    import importlib.util as _util2
    import json as _json2

    class _ClientHookFinder(_abc2.MetaPathFinder):
        _done = False

        def find_spec(self, fullname, path=None, target=None):
            if fullname != "robolab.eval.base_client" or _ClientHookFinder._done:
                return None
            _ClientHookFinder._done = True
            spec = _util2.find_spec(fullname)
            if spec is None or spec.loader is None:
                return None
            _orig_exec = spec.loader.exec_module

            def exec_module(module, _o=_orig_exec):
                _o(module)
                try:
                    _pr = _json2.loads(open(_want_multi_instr, encoding="utf-8").read())["prompts"]
                    assert isinstance(_pr, list) and _pr and all(isinstance(x, str) and x for x in _pr)
                except Exception as _e:
                    print(f"[OPSD] ❌ EVAL_INSTRUCTIONS_JSON 읽기 실패 — 주입하지 않는다: {_e!r}", flush=True)
                    return
                _cls = module.InferenceClient; _orig_infer = _cls.infer; _seen = set()
                _passed = set()

                def infer(self, obs, instruction, *, env_id=0, _pr=_pr, _oi=_orig_infer):
                    s = _pr[int(env_id) % len(_pr)]
                    if env_id not in _seen:
                        _seen.add(env_id)
                        print(f"[OPSD] EVAL_INSTRUCTIONS env {env_id} ← {s!r} (원래 {str(instruction)[:40]!r})", flush=True)
                    return _oi(self, obs, s, env_id=env_id)

                _cls.infer = infer
                print(f"[OPSD] client 훅 설치: EVAL_INSTRUCTIONS({len(_pr)} 문장, env_id 순환)", flush=True)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _ClientHookFinder())

# ── runtime 훅 (단일 finder) ─────────────────────────────────────────────
# sys.meta_path 는 **처음 spec 을 돌려준 finder 에서 멈춘다.** 같은 모듈을 노리는
# finder 를 둘 두면 뒤엣것은 조용히 죽는다 — 훅은 반드시 이 하나 안에 모은다.
#
#   OPSD_SIM_TIMING=1   parse_env_cfg 직후 dt/decimation/render_interval 을 덮어써
#                       렌더를 행동 청크 경계에 정렬한다 (opsd_rl/sim_timing.py).
#                       ⚠ create_env 래핑으로는 안 된다 — 그때는 sim 이 이미 섰다.
#   OPSD_PERENV_POSE=1  create_env 반환 후 default_root_state 를 env 별로 흔든다
#                       (opsd_rl/perenv_pose.py).
_want_timing = False
_want_perenv = True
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
                try:
                    from opsd_rl.perenv_pose import apply_perenv_pose
                    apply_perenv_pose(env)
                except Exception as _e:
                    print(f"[OPSD] PERENV_POSE 훅 실패: {_e!r}", flush=True)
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
            installed.append("PERENV_POSE(create_env)")

            print(f"[OPSD] runtime 훅 설치: {' + '.join(installed)}", flush=True)

        spec.loader.exec_module = exec_module
        return spec

sys.meta_path.insert(0, _RuntimeHookFinder())
