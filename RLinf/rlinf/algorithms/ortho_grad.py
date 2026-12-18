# ══════════════════════════════════════════════════════════════════════════════
#  직교/정렬 그래디언트 결합 — PPO 와 OPSD 를 파라미터 공간에서 분해한다 (2026-09-18)
#
#  근거 논문 (둘 다 opsd/docs/ 에 사본):
#    [OGD] Farajtabar, Azizan, Mott, Li — Orthogonal Gradient Descent for Continual Learning
#          (AISTATS 2020, arXiv:1910.07104)
#    [GV]  Wang, Tsvetkov, Firat, Cao — Gradient Vaccine: Investigating and Improving Multi-task
#          Optimization in Massively Multilingual Models (ICLR 2021)  ← `2546_gradient_vaccine_*.pdf`
#  분석 전문: opsd/docs/2026-09-18_1330_OGD_ORTHO_PPO_OPSD.md
#
#  이 모듈은 **한 옵티마이저 스텝 안에 동시에 존재하는 두 그래디언트**를 다룬다.
#  OGD 원문은 순차 과제라 과거 과제의 기저 S 를 저장해야 했지만, 여기서는 L_PPO 와 L_OPSD 가
#  같은 회차에 같이 계산되므로 저장할 것이 **한 벡터**뿐이다.
#
#  [GV] 의 핵심 지적: PCGrad 는 "목표 cos = 0" 을 **모든 과제 쌍에 강제**하는 것과 같고,
#  cos 가 늘 양수인 쌍에서는 **한 번도 발화하지 않는다**(논문 Fig.3 왼쪽). GradVac 은 목표를
#  **그 파라미터 그룹의 cos 이동평균 φ̂** 로 두어 양수 구간에서도 선제적으로 정렬한다.
#  φ^T=0 이면 PCGrad 와 정확히 같다([GV] 부록 E.1) — 즉 PCGrad ⊂ GradVac.
#
#  ⚠ Adam 주의 (metric="adam"):
#     실제 이동은 D·g (D = 1/(√v̂+ε)) 이므로 유클리드 직교/정렬은 **이동을 정렬하지 못한다**.
#     ⟨x,y⟩_D = xᵀDy 로 내적을 바꾸면 1차 손실 변화 ⟨∇L_j, Δw⟩ = −g'ᵀDb 가 정확히 목표를 만족한다.
#     [GV] 의 사인법칙 유도는 **임의의 내적 공간**에서 성립하므로 φ, ‖·‖ 를 D-판으로 바꾸기만 하면 된다.
# ══════════════════════════════════════════════════════════════════════════════

from __future__ import annotations

import math
import os
import re

import torch

_CHUNK = 16777216  # 16.7M 원소 — fp32 dot 을 쪼개고 파이썬 float(fp64)로 누적해 정밀도를 지킨다

MODES = ("off", "log", "balance", "ogd_opsd", "ogd_ppo", "pcgrad", "mutual", "mutual_rescale", "gradvac")
SCOPES = ("global", "layer", "tensor")
_LAYER_RE = re.compile(r"^(.*?layers\.\d+)\.")


def _dot(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None) -> float:
    """내적 Σ x·y (w 가 있으면 Σ w·x·y). 큰 텐서는 쪼개 fp64 로 누적한다(추가 메모리 ≤ 청크)."""
    n = x.numel()
    if n == 0:
        return 0.0
    xf, yf = x.reshape(-1), y.reshape(-1)
    wf = None if w is None else w.reshape(-1)
    s = 0.0
    for i in range(0, n, 16777216):
        a, b = xf[i : i + 16777216], yf[i : i + 16777216]
        s += float(torch.dot(a, b) if wf is None else torch.dot(a * wf[i : i + 16777216], b))
    return s


def _group_key(name: str) -> str:
    """파라미터 이름 → 층 키. `...layers.<N>` 이 있으면 거기까지, 없으면 상위 3단계.

    [GV] 부록 F 의 세분성 비교에서 **all_layer 가 whole_model·all_matrix 를 둘 다 이겼다**
    ("neither too coarse nor too fine-grained perform the best"). 이 함수가 그 all_layer 다.
    FSDP 래핑 접두사는 떼어 두 랭크가 같은 키를 만들게 한다.
    """
    n = name.replace("_fsdp_wrapped_module.", "")
    m = _LAYER_RE.match(n)
    if m:
        return m.group(1)
    parts = n.split(".")
    if parts and parts[-1] in ("weight", "bias"):     # 한 모듈의 weight·bias 는 같은 그룹이다
        parts = parts[:-1]
    return ".".join(parts[:3]) if parts else n


def _quantiles(vals: list[float], qs=(0.0, 0.25, 0.5, 0.75, 1.0)) -> list[float]:
    if not vals:
        return [float("nan")] * len(qs)
    s = sorted(vals)
    return [s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))] for q in qs]


class OrthoGradMixer:
    """PPO 그래디언트 a 와 OPSD 그래디언트 b 를 모드에 따라 결합해 p.grad 에 쓴다.

    모드 (OPSD_ORTHO):
      log            — 결합은 단순 합 a+b (= 기존 합산 손실과 방향 동일). **통계만** 남긴다.
                       전역 cos 과 **층별 cos 분포**(사분위·음수 층 비율)를 찍는다 → 정식화와 세분성을 고른다.
      ogd_opsd       — OGD 비대칭. ã = a − α b, g = ã + b. ⟨g,b⟩ = ‖b‖² (OPSD 진척 완전 보존)
      ogd_ppo        — 반대 방향.
      pcgrad         — 충돌(⟨a,b⟩<0)일 때만 상호 직교화. = GradVac 의 φ^T ≡ 0 특수해.
      mutual         — 항상 양쪽 직교화. ⚠ 1차 진척이 (1−c²) 배로 감쇠한다.
      mutual_rescale — mutual 의 노름 보존판. g = (ã+b̃)/√(1−c²).
      gradvac        — [GV] Algorithm 1. 목표 cos = **그 그룹의 EMA φ̂**. φ < φ̂ 일 때만 발화.
                       φ̂ 초기값 0 이라 초반에는 PCGrad 와 같고, 점차 "이 층의 평소 유사도"로 목표가 옮겨간다.

    scope (OPSD_ORTHO_SCOPE): "global" | "layer"([GV] 권장) | "tensor"
    metric (OPSD_ORTHO_METRIC): "euclid" | "adam"
    target (OPSD_ORTHO_TARGET): "ppo"(기본) | "opsd" | "both" — 어느 쪽 그래디언트를 고칠지.
        [GV] 부록 F 는 **한쪽(저자원 과제)만** 고치는 것이 전부 고치는 것보다 나았다고 보고한다.
    """

    def __init__(self, mode, scope="global", metric="euclid", target="ppo",
                 eps=1e-12, max_scale=10.0, ema_beta=0.01,
                 tau=0.0, tau_ema=0.05, lam_clip=(0.05, 20.0), layers_re=""):
        mode = (mode or "off").strip().lower()
        if mode not in ('off', 'log', 'balance', 'ogd_opsd', 'ogd_ppo', 'pcgrad', 'mutual', 'mutual_rescale', 'gradvac'):
            raise ValueError(f"OPSD_ORTHO={mode!r} 는 모르는 모드다. 가능: {('off', 'log', 'balance', 'ogd_opsd', 'ogd_ppo', 'pcgrad', 'mutual', 'mutual_rescale', 'gradvac')}")
        scope = (scope or "global").strip().lower()
        if scope not in ('global', 'layer', 'tensor'):
            raise ValueError(f"OPSD_ORTHO_SCOPE={scope!r} 는 {('global', 'layer', 'tensor')} 만 된다")
        metric = (metric or "euclid").strip().lower()
        if metric not in ("euclid", "adam"):
            raise ValueError(f"OPSD_ORTHO_METRIC={metric!r} 는 euclid|adam 만 된다")
        target = (target or "ppo").strip().lower()
        if target not in ("ppo", "opsd", "both"):
            raise ValueError(f"OPSD_ORTHO_TARGET={target!r} 는 ppo|opsd|both 만 된다")
        self.mode, self.scope, self.metric, self.target = mode, scope, metric, target
        self.eps, self.max_scale, self.ema_beta = float(eps), float(max_scale), float(ema_beta)
        # ── 크기 균형 (2026-09-18 실측 근거, docs/2026-09-18_1700_GRAD_BALANCE_DESIGN.md) ──
        #   τ_k = ‖D·g_OPSD,k‖ / ‖D·g_PPO,k‖ 를 목표 τ* 로 맞추는 그룹별 배수.
        #   τ>0 이면 **모든 모드에서** 방향 조정 **앞에** 먼저 적용된다 (크기 → 방향 순서).
        self.tau = float(tau)
        self.tau_ema = float(tau_ema)
        self.lam_clip = (float(lam_clip[0]), float(lam_clip[1]))
        self.layers_re = re.compile(layers_re) if layers_re else None
        self.n_calls = 0
        self._ema: dict[str, float] = {}        # GradVac 의 φ̂ (그룹별)
        self._tau_ema: dict[str, float] = {}    # 균형용 τ_k 의 EMA

    @classmethod
    def from_env(cls):
        return None

    # ── 파라미터 ────────────────────────────────────────────────────────────
    @staticmethod
    def _named(model):
        """이름순 고정 목록. 두 패스·두 랭크가 같은 순서를 봐야 짝과 collective 가 맞는다."""
        return [(n, p) for n, p in sorted(model.named_parameters(), key=lambda kv: kv[0]) if p.requires_grad]

    @staticmethod
    def trainable_params(model):
        return [p for _, p in OrthoGradMixer._named(model)]

    def capture(self, model) -> list[torch.Tensor | None]:
        """PPO 패스가 끝난 시점의 p.grad 사본. **여기서 optimizer.step() 을 밟지 않는다.**

        메모리: 학습 대상 p ≈ 741M(체크포인트 실측) → fp32 사본 하나 2.76 GiB.
        """
        return [None if p.grad is None else p.grad.detach().clone() for p in self.trainable_params(model)]

    # ── Adam 전처리 ─────────────────────────────────────────────────────────
    def _adam_diag(self, params, optimizer):
        """D = 1/(√v̂ + ε). 상태가 하나라도 없으면 None → 유클리드로 떨어진다."""
        if optimizer is None:
            return None
        grp_of = {}
        for grp in optimizer.param_groups:
            for q in grp["params"]:
                grp_of[id(q)] = grp
        out = []
        for p in params:
            st = optimizer.state.get(p, None)
            v = None if st is None else st.get("exp_avg_sq", None)
            if v is None:
                return None
            grp = grp_of.get(id(p), {})
            b2 = float(grp.get("betas", (0.9, 0.999))[1])
            eps_a = float(grp.get("eps", 1e-8))
            step = st.get("step", 0)
            step = float(step.item()) if torch.is_tensor(step) else float(step)
            bc = 1.0 - (b2**step) if step > 0 else 1.0
            out.append(1.0 / ((v / max(bc, 1e-12)).sqrt() + eps_a))
        return out

    @staticmethod
    def _sync(vals: list[float], device) -> list[float]:
        """랭크 간 스칼라를 **한 번의 collective 로** 맞춘다.

        no_shard FSDP 는 backward 에서 그래디언트를 all-reduce 하므로 랭크별 a,b 는 이미 같다.
        그래도 fp32 누적 순서로 마지막 비트가 갈릴 수 있고, 계수가 갈리면 랭크마다 **다른
        파라미터**가 된다(각자 자기 사본을 갱신하므로 복구되지 않는다). λ·게이트에서 겪은 사고와 같다.
        """
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return vals
        t = torch.tensor(vals, dtype=torch.float64, device=device)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.AVG)
        return [float(x) for x in t]

    def _move_norms(self, params, keys, A, B, D):
        """그룹별 실제 이동 크기 (‖D·g‖ = √Σ(D·g)²).

        ⚠ 투영에 쓰는 계량 √(gᵀDg) 와 **다른 양**이다. 투영은 1차 손실 변화 ⟨∇L, Δw⟩ = −gᵀDb 를
          0 으로 만드는 문제라 D 가 한 번 들어가고, 이동 크기는 ‖Δw‖ ∝ ‖D·g‖ 라 D 가 두 번 들어간다.
          균형(τ)은 **이동 크기** 기준이어야 "누가 가중치를 더 움직이는가" 를 맞추는 게 된다.
        D 가 없으면(euclid 계량이거나 Adam 상태가 없으면) 유클리드 노름비로 떨어진다 — 그때는
        '손실 그래디언트 크기' 를 맞추는 것이지 '이동량' 을 맞추는 게 아니다.
        """
        acc: dict[str, list[float]] = {}
        for i, p in enumerate(params):
            k = keys[i]
            t = acc.setdefault(k, [0.0, 0.0])
            d = None if D is None else D[i]
            a, b = A[i], B[i]
            if a is not None:
                t[0] += _dot(a, a, None if d is None else d * d)
            if b is not None:
                t[1] += _dot(b, b, None if d is None else d * d)
        return {k: (math.sqrt(max(v[0], 0.0)), math.sqrt(max(v[1], 0.0))) for k, v in acc.items()}

    def _balance(self, params, keys, g_ppo, B_grads, D, dev) -> dict:
        """그룹별 배수 m_k 를 g_OPSD 에 곱해 τ_k → τ* 로 맞춘다. **방향 조정보다 먼저** 부른다.

        m_k = clip( τ* · ‖D·g_PPO,k‖ / ‖D·g_OPSD,k‖ ,  lam_clip )
        τ_k 는 회차마다 흔들리므로 EMA(기본 β=0.05, 유효 창 20 스텝)로 눌러 쓴다.
        ⚠ 이 연산 뒤의 갱신은 **어떤 스칼라 손실의 그래디언트도 아니다**(GradNorm·PCGrad 계열과 같은 성질).
          수렴 보장은 잃지만 이 계열은 다목적 최적화의 표준 처방이다.
        """
        mn = self._move_norms(params, keys, g_ppo, B_grads, D)
        order = list(mn.keys())
        flat = self._sync([mn[k][0] for k in order] + [mn[k][1] for k in order], dev)
        n = len(order)
        mp = dict(zip(order, flat[:n]))
        mo = dict(zip(order, flat[n:]))

        mult: dict[str, float] = {}
        for k in order:
            if mp[k] <= self.eps or mo[k] <= self.eps:
                mult[k] = 1.0
                continue
            tau_k = mo[k] / mp[k]
            prev = self._tau_ema.get(k)
            tau_s = tau_k if prev is None else (1 - self.tau_ema) * prev + self.tau_ema * tau_k
            self._tau_ema[k] = tau_s
            mult[k] = min(max(self.tau / tau_s, self.lam_clip[0]), self.lam_clip[1])

        for i, p in enumerate(params):
            m = mult.get(keys[i], 1.0)
            if m != 1.0 and B_grads[i] is not None:
                B_grads[i].mul_(m)          # p.grad 제자리 수정

        vals = [v for v in mult.values() if v != 1.0]
        tb = [self._tau_ema[k] for k in order if k in self._tau_ema]
        # ⚠ 접두는 `ortho/` 다. `balance/` 로 두었더니 _print 의 `"ortho/tau_med" in st` 조건이 영영 거짓이라
        #   [ortho-balance] 줄이 한 번도 찍히지 않았다(2026-09-18 단위시험에서 발견). 계획서의 판정 지표가 그 줄이다.
        n_clip = sum(1 for v in mult.values()
                     if v <= self.lam_clip[0] * 1.000000001 or v >= self.lam_clip[1] * 0.999999999)
        return {
            "ortho/mult_med": _quantiles(sorted(vals))[2] if vals else 1.0,
            "ortho/mult_min": min(vals) if vals else 1.0,
            "ortho/mult_max": max(vals) if vals else 1.0,
            "ortho/tau_med": _quantiles(sorted(tb))[2] if tb else float("nan"),
            "ortho/tau_min": min(tb) if tb else float("nan"),
            "ortho/tau_max": max(tb) if tb else float("nan"),
            "ortho/n_groups": float(len(order)),
            # 클립에 붙은 그룹 비율 — 계획서 §4 의 중단 조건("계속 붙어 있으면 τ* 가 비현실적")을 재는 값이다.
            "ortho/mult_clipped_frac": n_clip / max(1, len(mult)),
        }

    # ── 결합 ────────────────────────────────────────────────────────────────
    def mix(self, model, g_ppo, optimizer=None) -> dict:
        """p.grad(= OPSD 그래디언트 b)를 읽어 g_ppo(= a)와 결합하고 결과를 p.grad 에 쓴다."""
        self.n_calls += 1
        named = self._named(model)
        params = [p for _, p in named]
        keys = [_group_key(n) for n, _ in named]
        B_grads = [p.grad for p in params]
        dev = next((g.device for g in B_grads if g is not None), None)
        if dev is None:
            dev = next((g.device for g in g_ppo if g is not None), torch.device("cpu"))

        D = self._adam_diag(params, optimizer) if self.metric == "adam" else None
        used_metric = self.metric if (D is not None or self.metric == "euclid") else "euclid(adam 상태 없음)"

        # ── 0) 크기 균형 (τ>0 일 때만). **방향 조정보다 먼저** — 순서가 뒤바뀌면
        #      투영 계수가 균형 전 크기로 잡혀 의미가 달라진다.
        bstats = {}
        if self.tau > 0:
            # 균형의 세분성은 scope 를 따른다: global = 전역 λ 하나(= 적응 λ), layer = 층별 λ_k,
            # tensor = 텐서별. 설계 문서 §4-A(global) / §4-B(layer) 가 이 두 경우다.
            bkeys = (["__global__"] * len(params) if self.scope == "global"
                     else (keys if self.scope == "layer" else [f"t{i}" for i in range(len(params))]))
            bstats = self._balance(params, bkeys, g_ppo, B_grads, D, dev)

        # ── 1) 텐서별 (aa, ab, bb) → collective 1회 ────────────────────────
        per = []
        for i, (a, b) in enumerate(zip(g_ppo, B_grads)):
            d = None if D is None else D[i]
            per.append((0.0 if a is None else _dot(a, a, d),
                        0.0 if (a is None or b is None) else _dot(a, b, d),
                        0.0 if b is None else _dot(b, b, d)))
        T = len(per)
        flat = self._sync([x[0] for x in per] + [x[1] for x in per] + [x[2] for x in per], dev)
        aa_t_, ab_t_, bb_t_ = flat[:T], flat[T : 2 * T], flat[2 * T :]

        # ── 2) scope 로 묶는다 (층 통계는 scope 와 무관하게 항상 만든다 — 로그용) ──
        lay: dict[str, list[float]] = {}
        order: list[str] = []
        for i, k in enumerate(keys):
            if k not in lay:
                lay[k] = [0.0, 0.0, 0.0]
                order.append(k)
            lay[k][0] += aa_t_[i]; lay[k][1] += ab_t_[i]; lay[k][2] += bb_t_[i]
        lay_cos = {k: (v[1] / math.sqrt(v[0] * v[2]) if v[0] > self.eps and v[2] > self.eps else 0.0)
                   for k, v in lay.items()}

        aa_g, ab_g, bb_g = sum(aa_t_), sum(ab_t_), sum(bb_t_)
        A_t, B_t = math.sqrt(max(aa_g, 0.0)), math.sqrt(max(bb_g, 0.0))
        cos_t = ab_g / (A_t * B_t) if A_t > 0 and B_t > 0 else 0.0

        def group_stats(i):
            if self.scope == "global":
                return "__global__", aa_g, ab_g, bb_g
            if self.scope == "layer":
                k = keys[i]
                return k, lay[k][0], lay[k][1], lay[k][2]
            return f"t{i}", aa_t_[i], ab_t_[i], bb_t_[i]

        cl = [lay_cos[k] for k in order]
        q = _quantiles(cl)
        stats = {
            "ortho/cos": cos_t,
            "ortho/norm_ppo": A_t,
            "ortho/norm_opsd": B_t,
            "ortho/norm_ratio": (B_t / A_t) if A_t > 0 else 0.0,
            "ortho/conflict": 1.0 if ab_g < 0 else 0.0,
            "ortho/metric_adam": 1.0 if used_metric == "adam" else 0.0,
            "ortho/skipped_opsd": 0.0,
            # ── 층별 분포 ([GV] 관측 3: 유사도는 층·스텝에 따라 부호까지 바뀐다) ──
            "ortho/layer_cos_min": q[0], "ortho/layer_cos_q25": q[1], "ortho/layer_cos_med": q[2],
            "ortho/layer_cos_q75": q[3], "ortho/layer_cos_max": q[4],
            "ortho/layer_neg_frac": (sum(1 for c in cl if c < 0) / len(cl)) if cl else 0.0,
            "ortho/n_layers": float(len(cl)),
        }

        # ⚠ bstats 를 합치지 않아 균형 통계가 통째로 버려지고 있었다(2026-09-18 단위시험에서 발견).
        #   그래서 [ortho-balance] 줄이 한 번도 안 찍혔고, 계획서 §4 의 판정 지표 τ_k·배수·클립 비율이
        #   로그에도 메트릭에도 남지 않았다. 균형을 켜고 돌렸다면 무엇이 일어났는지 볼 수 없었을 것이다.
        stats.update(bstats)

        if self.mode in ("log", "balance"):
            for p, a in zip(params, g_ppo):          # p.grad ← a + b
                if a is None:
                    continue
                p.grad = a.clone() if p.grad is None else p.grad.add_(a)
            stats["ortho/removed_frac"] = 0.0
            stats["ortho/scale"] = 1.0
            stats["ortho/fired_frac"] = 0.0
            if self.mode == "balance":
                stats["ortho/fired_frac"] = 1.0 if self.tau > 0 else 0.0
            self._print(stats, used_metric, lay_cos, order)
            return stats

        # ── 3) 그룹별 계수 → p.grad ────────────────────────────────────────
        # ⚠ GradVac 의 목표 φ̂^(t) 는 **루프에 들어가기 전에 확정**한다. 한 그룹에 파라미터가 여럿이라
        #   루프 안에서 EMA 를 갱신하면 두 번째 파라미터부터 φ̂^(t+1) 을 읽어 같은 그룹인데 계수가 달라진다.
        #   ([GV] Alg.1 은 line 13 에서 φ̂^(t), line 16 에서 φ̂^(t+1) — 한 스텝 안에서 섞이지 않는다.)
        tgt_of: dict[str, float] = {}
        phi_of: dict[str, float] = {}
        if self.mode == "gradvac":
            src = ({"__global__": (aa_g, ab_g, bb_g)} if self.scope == "global"
                   else ({k: tuple(v) for k, v in lay.items()} if self.scope == "layer"
                         else {f"t{i}": (aa_t_[i], ab_t_[i], bb_t_[i]) for i in range(T)}))
            for gk, (aa, ab, bb) in src.items():
                A = math.sqrt(max(aa, 0.0)); Bn = math.sqrt(max(bb, 0.0))
                phi = ab / (A * Bn) if A > self.eps and Bn > self.eps else 0.0
                phi_of[gk] = min(max(phi, -0.999999999), 0.999999999)
                tgt_of[gk] = min(max(self._ema.get(gk, 0.0), -0.999999999), 0.999999999)

        fired = 0
        n_groups = len(order) if self.scope == "layer" else (1 if self.scope == "global" else T)
        seen: set[str] = set()
        scale_sum = 0.0
        for i, p in enumerate(params):
            a, b = g_ppo[i], B_grads[i]
            gk, aa, ab, bb = group_stats(i)
            if a is None and b is None:
                p.grad = None
                continue
            if a is None or b is None:               # 한쪽만 이 파라미터를 건드렸다 — 그대로 둔다
                p.grad = b if b is not None else a.clone()
                scale_sum += 1.0
                continue

            alpha = beta_ = 0.0                       # a 에서 뺄 b 배수 / b 에서 뺄 a 배수
            s = 1.0
            # 층 제한 (OPSD_ORTHO_LAYERS): 방향 조정을 **재현되는 층에만** 건다.
            #   실측(docs/2026-09-18_1600)에서 부호가 재현된 것은 VLM L1–L6(양)과 마지막 층 L17(음)뿐이다.
            #   나머지 층의 cos 은 표본 잡음이라 거기서 투영하면 잡음을 따라 도는 것이 된다.
            #   균형(§0)은 층 제한과 무관하게 전 그룹에 적용된다 — 크기는 잡음에 훨씬 강하다.
            if self.layers_re is not None and not self.layers_re.search(keys[i]):
                p.grad = (b if a is None else (a.clone() if b is None else b.add_(a)))
                scale_sum += 1.0
                continue

            if self.mode == "gradvac":
                A = math.sqrt(max(aa, 0.0)); Bn = math.sqrt(max(bb, 0.0))
                phi, tgt = phi_of[gk], tgt_of[gk]      # 루프 전에 확정한 값 (위 ⚠ 참조)
                if phi < tgt:                          # [GV] Alg.1 line 13
                    # a2 = ‖a‖(φ^T√(1−φ²) − φ√(1−φ^T²)) / (‖b‖√(1−φ^T²))   ([GV] Eq.2)
                    num = A * (tgt * math.sqrt(1 - phi * phi) - phi * math.sqrt(1 - tgt * tgt))
                    den = Bn * math.sqrt(1 - tgt * tgt)
                    coef = num / den if abs(den) > self.eps else 0.0
                    coef = max(-self.max_scale, min(self.max_scale, coef))
                    if self.target in ("ppo", "both"):
                        alpha = -coef                  # a ← a + coef·b  (alpha 는 뺄 배수라 부호 반전)
                    if self.target in ("opsd", "both"):
                        # 대칭: b ← b + coef_b·a, coef_b = ‖b‖(…)/(‖a‖…) — φ 는 대칭이라 A↔B 만 바뀐다
                        num2 = Bn * (tgt * math.sqrt(1 - phi * phi) - phi * math.sqrt(1 - tgt * tgt))
                        den2 = A * math.sqrt(1 - tgt * tgt)
                        beta_ = -max(-self.max_scale, min(self.max_scale, num2 / den2 if abs(den2) > self.eps else 0.0))
                    if gk not in seen:
                        fired += 1
                if gk not in seen:                     # EMA 는 발화 여부와 무관하게 매 스텝 ([GV] Alg.1 line 16)
                    self._ema[gk] = (1 - self.ema_beta) * self._ema.get(gk, 0.0) + self.ema_beta * phi
                    seen.add(gk)
            else:
                conflict = ab < 0.0
                do_a = self.mode in ("ogd_opsd", "mutual", "mutual_rescale") or (self.mode == "pcgrad" and conflict)
                do_b = self.mode in ("ogd_ppo", "mutual", "mutual_rescale") or (self.mode == "pcgrad" and conflict)
                alpha = (ab / bb) if (do_a and bb > self.eps) else 0.0
                beta_ = (ab / aa) if (do_b and aa > self.eps) else 0.0
                if self.mode == "mutual_rescale":
                    c2 = (ab * ab / (aa * bb)) if (aa > self.eps and bb > self.eps) else 0.0
                    c2 = min(max(c2, 0.0), 0.999999999999)
                    s = min(1.0 / math.sqrt(1.0 - c2), self.max_scale)
                if (do_a or do_b) and gk not in seen:
                    fired += 1
                seen.add(gk)

            na = a.clone() if alpha != 0.0 else a      # a 는 스냅샷이라 훼손 금지
            if alpha != 0.0:
                na = na.add_(b, alpha=-alpha)
            nb = b.add_(a, alpha=-beta_) if beta_ != 0.0 else b   # b 는 p.grad — 제자리 수정 OK
            scale_sum += s
            g = nb.add_(na)
            p.grad = g.mul_(s) if s != 1.0 else g

        stats["ortho/removed_frac"] = abs(cos_t)
        stats["ortho/scale"] = scale_sum / max(1, len(params))
        stats["ortho/fired_frac"] = fired / max(1, n_groups)
        if self.mode == "gradvac" and self._ema:
            ev = list(self._ema.values())
            stats["ortho/gv_target_med"] = _quantiles(ev)[2]
        self._print(stats, used_metric, lay_cos, order)
        return stats

    def _print(self, st, used_metric, lay_cos, order):
        if not (self.n_calls <= 3 or self.n_calls % 20 == 0):
            return
        if self.tau > 0 and "ortho/tau_med" in st:
            print(
                f"[ortho-balance] τ*={self.tau} · 관측 τ_k med={st['ortho/tau_med']:.2f} "
                f"[{st['ortho/tau_min']:.2f}, {st['ortho/tau_max']:.2f}] → 배수 med={st['ortho/mult_med']:.3f} "
                f"[{st['ortho/mult_min']:.3f}, {st['ortho/mult_max']:.3f}] · 그룹 {int(st['ortho/n_groups'])}개"
                f" · 클립에 붙은 그룹 {100*st.get('ortho/mult_clipped_frac', 0.0):.0f}%",
                flush=True,
            )
        print(
            f"[ortho] #{self.n_calls} mode={self.mode} scope={self.scope} metric={used_metric} "
            f"target={self.target} cos={st['ortho/cos']:+.4f} ‖g_ppo‖={st['ortho/norm_ppo']:.4e} "
            f"‖g_opsd‖={st['ortho/norm_opsd']:.4e} B/A={st['ortho/norm_ratio']:.3f} "
            f"발화={st.get('ortho/fired_frac', 0.0):.2f} "
            + ("충돌" if st["ortho/conflict"] > 0 else "합의"),
            flush=True,
        )
        print(
            f"[ortho-layer] 층 {int(st['ortho/n_layers'])}개 cos 분포 "
            f"min={st['ortho/layer_cos_min']:+.3f} q25={st['ortho/layer_cos_q25']:+.3f} "
            f"med={st['ortho/layer_cos_med']:+.3f} q75={st['ortho/layer_cos_q75']:+.3f} "
            f"max={st['ortho/layer_cos_max']:+.3f} · 음수 층 비율={st['ortho/layer_neg_frac']:.2f}"
            + (f" · GV 목표 중앙값={st['ortho/gv_target_med']:+.3f}" if "ortho/gv_target_med" in st else ""),
            flush=True,
        )
        if self.n_calls <= 2:      # 한 번은 가장 음수/양수인 층 이름까지 (어디서 충돌하는지)
            s = sorted(order, key=lambda k: lay_cos[k])
            lo = ", ".join(f"{k.split('.')[-3] if k.count('.')>=3 else k}/{k.split('.')[-1]}={lay_cos[k]:+.2f}" for k in s[:4])
            hi = ", ".join(f"{k.split('.')[-3] if k.count('.')>=3 else k}/{k.split('.')[-1]}={lay_cos[k]:+.2f}" for k in s[-4:])
            print(f"[ortho-layer]   최저: {lo}\n[ortho-layer]   최고: {hi}", flush=True)

    def restore_only_ppo(self, model, g_ppo) -> dict:
        """OPSD 패스가 생략된 회차(OPSD_LAMBDA_SKIP_GAP) — PPO 그래디언트만 되돌린다.

        키 집합은 mix() 와 **같게** 돌려준다. all_reduce_dict 가 랭크마다 같은 키를 요구한다.
        """
        for p, a in zip(self.trainable_params(model), g_ppo):
            p.grad = None if a is None else a
        out = {f"ortho/{k}": 0.0 for k in ('cos', 'norm_ppo', 'norm_opsd', 'norm_ratio', 'conflict', 'metric_adam', 'removed_frac', 'fired_frac', 'layer_cos_min', 'layer_cos_q25', 'layer_cos_med', 'layer_cos_q75', 'layer_cos_max', 'layer_neg_frac', 'n_layers')}
        out["ortho/scale"] = 1.0
        out["ortho/skipped_opsd"] = 1.0
        return out
