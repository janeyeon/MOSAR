# SPDX-License-Identifier: Apache-2.0
"""env 마다 다른 배치를 **시드로 결정론적으로**, **물리로 검증해서** 건다.

배경 (docs/2026-08-31_2330_EVAL_SEED_PROTOCOL.md §3-A, 전부 실측)
  `pose<N>`       cfg 의 init_state.pos 하나 → **모든 env 가 같은 배치** (env 간 0.26cm)
  `pose<N>_train` 이벤트가 등록되지만 reset 모드 term 이 알파벳 순
                  (`randomize_init_pose` → `reset`)이라 뒤의 `reset_scene_to_default`
                  가 되돌린다 → **무효**

여기서는 그 함수를 이용한다. `reset_scene_to_default` 는
`rigid_object.data.default_root_state[env_ids]`(=`[num_envs,13]` per-env)를 sim 에 쓰므로,
env 생성 직후 그 텐서를 env 별로 흔들어 두면 **매 reset 각 env 가 자기 배치로 강제**된다.

## 유효성 — 기하가 아니라 물리로 판정한다

1차 구현은 반지름/테이블/시야를 각각 계산하려다 실패했다(반지름 조회가 조용히 폴백되어
충돌 검사가 무력해졌고, 물체가 상자 위에 얹혔다). 여기서는 **놓고 굴려 본다**:

    후보 배치를 써 넣는다 → reset → 몇 스텝 굴린다 → 물체가 움직였나?

움직이면 그 자리는 무효다. 겹침·얹힘·테이블 이탈·불안정한 경사가 **한 기준으로** 다 걸린다.
계산해야 할 물체 치수도, 테이블 사각형도, 카메라 파라미터도 없다.

시야는 여전히 기하로 제한한다 — **원본 배치들의 bbox + 여유** 안에만 후보를 둔다.
원본은 설계상 전부 화면 안이므로 그 껍질을 안 벗어나면 시야도 안 벗어난다(근사).

## 결정성
후보를 `random.Random(f"{seed}|{obj}|{env}|{rnd}")` 로 뽑는다. 라운드 인덱스까지 키에 넣어
**거부·재추첨 경로까지 재현**된다. 전역 RNG 를 쓰지 않으므로 병렬도·요청 순서와 무관하고,
키에 env 가 들어가므로 num_envs 를 바꿔도 env0 배치는 그대로다.
"""
from __future__ import annotations

import os
import random

_SKIP = {"robot", "table", "scene", "dome_light", "sphere_light"}


def _settle(env, steps: int):
    """**물리만** 굴려 안정화한다.

    ⚠ `env.step(zeros)` 를 쓰면 안 된다. 관절 위치 제어에서 0 은 "모든 관절을 0 으로"
      라는 명령이라 팔이 휘둘러 물체를 친다. 그러면 어떤 배치도 '불안정' 으로 판정된다
      (2026-09-01 실측: 16자리 중 15자리가 그 이유로 거부됐다).
      여기서 알고 싶은 것은 **놓인 물체가 스스로 안정한가**이지 로봇이 치는가가 아니다.
    """
    sim = getattr(env, "sim", None)
    if sim is None:
        return
    dt = getattr(sim, "get_physics_dt", lambda: 0.008333333333333333)()
    for _ in range(steps):
        sim.step(render=False)
        try:
            env.scene.update(dt)
        except Exception:
            pass


def apply_perenv_pose(env) -> dict:
    import torch

    seed = os.environ.get("OPSD_POSE_SEED", "0")
    _ev_saved = None
    try:
        _em = env.event_manager
        if 'reset_pose_randomize' in _em.active_terms.get("reset", []):
            _cfg = _em.get_term_cfg('reset_pose_randomize')
            _ev_saved = dict(_cfg.params["pose_range"])
            _cfg.params["pose_range"] = {k: (0.0, 0.0) for k in _ev_saved}
            _em.set_term_cfg('reset_pose_randomize', _cfg)
            print(f"[OPSD] PERENV 검증 동안 {'reset_pose_randomize'} 일시 정지 (원래 {_ev_saved})", flush=True)
    except Exception as _e:
        print(f"[OPSD] PERENV: 이벤트 일시정지 실패 — {_e!r}", flush=True)
    def _lay(e):
        return e

    try:
        n_env = int(env.num_envs)
        names = [n for n in sorted(env.scene.rigid_objects) if n not in _SKIP]
        assets = {n: env.scene.rigid_objects[n] for n in names}
        # 원본 default (아직 안 흔든 값) 를 보존한다 — 폴백과 시야 bbox 의 기준
        orig = {n: assets[n].data.default_root_state[:, 0:3].clone() for n in names}

        xs = torch.cat([orig[n][:, 0] for n in names]); ys = torch.cat([orig[n][:, 1] for n in names])
        rect = (float(xs.min()) - 0.07, float(xs.max()) + 0.07,
                float(ys.min()) - 0.07, float(ys.max()) + 0.07)

        # 각 (물체, env) 의 확정 여부. 미확정은 라운드마다 새 후보를 받는다.
        # 기준 측정 — 원본 배치로 한 번 굴려 **안착 z** 를 잡는다.
        # default z 가 안착 높이보다 위인 물체는 놓기만 해도 몇 mm~cm 떨어진다.
        # 그걸 '무효'로 세면 아무 자리도 통과하지 못한다(1차 시도 실패 원인).
        env.reset(); _settle(env, 30)
        z_ref = {n: (assets[n].data.root_pos_w.detach() - env.scene.env_origins)[:, 2].clone()
                 for n in names}
        print(f"[OPSD] PERENV_POSE 기준 안착 z: "
              f"{ {n: round(float(z_ref[n][0]), 4) for n in names} }", flush=True)

        fixed = {n: [False] * n_env for n in names}
        cur = {n: orig[n].clone() for n in names}
        hist = []

        for rnd in range(12):
            # 1) 미확정 자리에 후보를 넣는다 (시야 bbox 안에서만)
            n_new = 0
            for n in names:
                for e in range(n_env):
                    if fixed[n][e]:
                        continue
                    ox, oy = float(orig[n][e, 0]), float(orig[n][e, 1])
                    # 레이아웃 겹치기 (2026-09-20, GRPO P=4): 키에 e 대신 e % L 을 쓰면 한 인스턴스 안에서
                    #   env j 와 j+L 이 **같은 자리**가 된다. 과제의 두 인스턴스는 같은 seed 를 쓰므로
                    #   (OPSD_PERTURB_SEED_BY_TASK=1) 레이아웃 하나당 env 4개가 생겨 GRPO 그룹이 된다.
                    #   L 미지정(기본 0)이면 종전대로 env 마다 다른 자리다.
                    g = random.Random(f"{seed}|{n}|{_lay(e)}|{rnd}")
                    for _ in range(60):                      # bbox 안에 들 때까지 (결정론적)
                        cx, cy = ox + g.uniform(-0.07, 0.07), oy + g.uniform(-0.07, 0.07)
                        if rect[0] <= cx <= rect[1] and rect[2] <= cy <= rect[3]:
                            break
                    else:
                        cx, cy = ox, oy
                    cur[n][e, 0], cur[n][e, 1] = cx, cy
                    n_new += 1
            if n_new == 0:
                break
            # 2) 써 넣고 굴려 본다
            for n in names:
                st = assets[n].data.default_root_state
                st[:, 0:3] = cur[n]
            env.reset()
            _settle(env, 30)
            # 3) 움직이지 않은 자리만 확정한다
            newly = 0
            for n in names:
                after = assets[n].data.root_pos_w.detach() - env.scene.env_origins
                # xy: 놓은 자리에 머물렀나 (겹침·경사면 미끄러짐이 여기서 걸린다)
                dxy = (after[:, 0:2] - cur[n][:, 0:2]).norm(dim=-1)
                # z : 기준 안착 높이인가 (다른 물체 위에 얹히면 여기서 걸린다)
                dz = (after[:, 2] - z_ref[n]).abs()
                for e in range(n_env):
                    if not fixed[n][e] and float(dxy[e]) <= 0.01 and float(dz[e]) <= 0.01:
                        fixed[n][e] = True
                        newly += 1
            left = sum(1 for n in names for e in range(n_env) if not fixed[n][e])
            hist.append((rnd, newly, left))
            if left == 0:
                break

        # 4) 끝까지 불안정한 자리는 **원본으로 되돌린다** (유효성 우선)
        stuck = [(n, e) for n in names for e in range(n_env) if not fixed[n][e]]
        for n, e in stuck:
            cur[n][e] = orig[n][e]
        for n in names:
            assets[n].data.default_root_state[:, 0:3] = cur[n]
        env.reset(); _settle(env, 30)

        # 검증 종료 — B 를 원래 범위로 되돌린다

        if _ev_saved is not None:

            try:

                _c = env.event_manager.get_term_cfg('reset_pose_randomize')

                _c.params["pose_range"] = _ev_saved

                env.event_manager.set_term_cfg('reset_pose_randomize', _c)

                print(f"[OPSD] PERENV 검증 끝 — {'reset_pose_randomize'} 복원", flush=True)

            except Exception as _e:

                print(f"[OPSD] PERENV: 이벤트 복원 실패 — {_e!r}", flush=True)


        moved = {n: [(round(float(cur[n][e, 0]), 4), round(float(cur[n][e, 1]), 4))
                     for e in range(n_env)] for n in names}
        prog = " ".join(f"r{r}:+{k}/남{l}" for r, k, l in hist)
        print(f"[OPSD] PERENV_POSE seed={seed} ±{0.07}m · {len(names)}물체×{n_env}env · "
              f"시야 x[{rect[0]:.3f},{rect[1]:.3f}] y[{rect[2]:.3f},{rect[3]:.3f}] · "
              f"물리검증 {prog} · 원본복귀 {len(stuck)}", flush=True)
        if stuck:
            print(f"\033[93m[OPSD] PERENV_POSE 경고: {len(stuck)}자리가 {12}라운드 안에 "
                  f"안정 배치를 못 찾아 원본으로 남았다 {stuck[:6]} — jit 를 줄여라\033[0m", flush=True)
        return moved
    except Exception as e:
        print(f"\033[91m[OPSD] PERENV_POSE 실패 ({e!r}) — 배치가 env 별로 갈리지 않는다\033[0m",
              flush=True)
        return {}
