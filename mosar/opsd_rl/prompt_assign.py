"""회차별 프롬프트 배정 파일 — 액터(쓰기) ↔ env(읽기) 통로 (2026-09-19, multi-prompt 자기증류).

형식: {"epoch": N, "assign": {"<instance_idx>": "<문장>", ...}}
  · 액터 rank 0 이 회차 N 의 롤아웃 통계를 처리한 직후 회차 N+1 용을 쓴다(os.replace 로 원자적).
  · env 는 **reset 시점에만** mtime 을 보고 다시 읽어 그 env 의 문장을 바꾼다 — 에피소드 중간에는 절대 안 바뀐다.
    관측의 `task_descriptions` 는 env 별 리스트라 리셋된 env 만 새 문장을 든다.
  · 파일이 없거나 인스턴스 키가 없으면 그 env 는 init 때의 문장(instruction_type 기반)을 그대로 쓴다.
"""
import json, os, pathlib



def _data(name: str) -> str:
    """A file in the repository's data/ directory (MOSAR_DATA overrides the location)."""
    root = os.environ.get("MOSAR_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
    return os.path.join(root, name)


def path() -> pathlib.Path:
    return pathlib.Path(os.environ["OPSD_PROMPT_ASSIGN"])

class Reader:
    """mtime 캐시 리더. read() 는 (바뀌었는가, assign dict) 를 돌려준다. `.epoch` 는 파일의 회차 라벨."""
    def __init__(self):
        self._mtime = None
        self._data = {}
        self.epoch = 0
    def read(self):
        p = path()
        try:
            mt = p.stat().st_mtime
        except OSError:
            return False, self._data
        if mt == self._mtime:
            return False, self._data
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            self._data = dict(d.get("assign", {}))
            self.epoch = int(d.get("epoch", 0) or 0)
            self._mtime = mt
            return True, self._data
        except Exception:
            return False, self._data     # 쓰는 중에 읽혔을 수 있다 — 다음 리셋에 다시 본다

def write(epoch: int, assign: dict) -> None:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"epoch": int(epoch), "assign": {str(k): v for k, v in assign.items()}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


# ══════════════════════════════════════════════════════════════════════════════════════
# 포켓 배정 (2026-09-19 22:xx) — **다시 파일이 진실이다.**
#
#   아래 `sample_sentence` 는 (회차, 인스턴스) 만으로 문장을 정할 수 있을 때의 방식이었다. 포켓 알고리즘이
#   들어오면서 배정이 **측정에 따라 움직이는 상태**(현직 교사·도전자 큐)에 의존하게 됐다 — env 는 그 상태를
#   알 수 없으므로 더 이상 스스로 뽑을 수 없다. 그래서 액터가 배정을 계산해 파일에 쓰고 env 는 읽기만 한다.
#
#   ⚠ 파일은 구조적으로 **한 회차 늦다.** env 는 롤아웃 N 의 마지막 청크에서 auto_reset 되며 그때 롤아웃 N+1
#     의 문장을 고정하는데, 액터가 회차 N 의 통계를 처리하는 건 그 **뒤**다. 즉 롤아웃 N+1 은 "N−1 까지의
#     통계로 만든 배정"을 쓴다. 이건 버그가 아니라 **정의**로 받는다:
#       · 승격이 한 회차 늦게 반영될 뿐이고,
#       · 점수 집계는 `_opsd_mp_after_stats` 가 **실제 토큰**에서 문장을 되읽어 세므로 밀림과 무관하게 정확하다.
#       · OPSD 쌍은 롤아웃 문장과 무관하게 액터가 그 자리에서 다시 인코딩한다 — 일치시킬 필요가 없다.
#     예전에 이 밀림을 버그로 보고 결정론 샘플러로 우회했지만, 포켓에서는 우회가 불가능하고 해로울 것도 없다.
#
#   파일이 없을 때의 기본값은 `canon_assign` — 슬롯 A 정식 vague · 슬롯 B 정식 specific, 즉 **`full` 팔과
#   완전히 같은 배치**다. 첫 회차에 파일이 늦어도 학습이 이상한 문장으로 시작하지 않는다.

def canon_assign(reg: dict, n_inst: int, n_tasks: int) -> dict:
    """안전 기본값: 인스턴스 i 의 과제 = i % K, 슬롯 = (i // K) % 2 → 0 정식 vague · 1 정식 specific."""
    tasks = reg["_meta"]["tasks"]; K = int(n_tasks)
    out = {}
    for i in range(int(n_inst)):
        c = reg[tasks[i % K]]["canon"]
        out[i] = c["vague"] if (i // K) % 2 == 0 else c["specific"]
    return out


# ══════════════════════════════════════════════════════════════════════════════════════
# (구) 결정론 샘플러 — 포켓 이전 방식. 아래를 쓰는 경로는 없다(참고·시험용으로 남긴다).
#   env 는 auto_reset 으로 롤아웃 N 의 마지막 청크에서 곧바로 리셋되어 다음 롤아웃의 문장을 그때 고정한다.
#   액터가 "N+1 배정" 파일을 쓰는 건 그 **뒤**라, 파일로 넘기면 한 회차가 밀린다(실측: 회차 3→2, 4→3, 5→4 배정 사용).
#   인스턴스의 env 는 롤아웃마다 정확히 한 번 리셋된다(성공 env 는 끝까지 얼림 → 매 회차 16/16 관측) →
#   **env 의 리셋 횟수 = 회차 번호**. env 가 이 함수로 자기 문장을 직접 뽑으면 파일도 경쟁도 없다.
#   액터(fsdp_actor_worker._opsd_mp_sample_assign)도 같은 식을 쓴다 — analysis/test_multiprompt_actor.py 가 두 구현의
#   1..40 회차 배정이 같음을 확인한다. 한쪽을 바꾸면 반드시 둘 다 바꾼다.
import random as _random

def sample_sentence(reg: dict, epoch: int, instance: int, n_tasks: int) -> str:
    """롤아웃 `epoch`(1-based) 에서 인스턴스 `instance` 가 쓸 문장. 과제 = instance % K, 군 = (instance // K) % 2 (0=bad, 1=good)."""
    tasks = reg["_meta"]["tasks"]; K = int(n_tasks)
    k = instance % K; t = tasks[k]
    r = _random.Random(104729 * (int(epoch) + 1) + 31 * k)
    pick = {0: r.choice(reg[t]["bad"]), 1: r.choice(reg[t]["good"])}
    return pick[(instance // K) % 2]

def load_registry():
    import json
    return json.load(open(_data("prompt_registry.json"), encoding="utf-8"))


# ══════════════════════════════════════════════════════════════════════════════════════
# 고정 4 프롬프트 · env 별 배정 (2026-09-20, GRPO P=4)
#
#   ⚠ **여기가 유일한 구현이다.** 런처(회차 1 부트스트랩)와 액터(매 회차 배정)가 같은 4개를 골라야 한다 —
#     갈리면 회차 1·2 만 다른 문장으로 돌고 아무 에러도 안 난다. 정렬 키를 (prior, 정규화문장)으로 두어
#     액터의 flat-id 공간 구현과도 **동률 처리까지** 같게 맞췄다. analysis/test_grpo_p4.py 가 대조한다.
import re as _re


# ══════════════════════════════════════════════════════════════════════════════════════
# t3c — 고정 교사 + 도전자 3 (2026-09-20 19:xx, 사용자 지시 "세팅을 아예 뜯어고친다")
#
#   "prompt_final.md 의 학습 10(과제·유형당 2) 만 학습에 쓰고 나머지로 평가. 4 섹션에 GRPO + OPSD.
#    교사는 정말 잘하는 놈으로 승격해 **고정**. 도전자 3명은 GRPO 도 받고 교사에게서 OPSD 도 받는다."
#
#   슬롯 4 = [교사, 도전자, 도전자, 도전자]. 도전자는 풀(학습 10 − 교사)을 **3개씩 순환**한다:
#     풀 10 이면 회차 1: 0,1,2 · 2: 3,4,5 · 3: 6,7,8 · 4: 9,0,1 · … → 10 회차마다 각 문장 정확히 3번.
#     풀 9 (교사가 학습 10 안에 있는 Bowl) 면 3 회차마다 각 문장 정확히 1번.
#   풀 순서는 make_final_split.py 가 유형을 번갈아 늘어놓은 순서라 한 회차의 3명이 서로 다른 유형이다.
#   (회차, 과제) 만으로 정해진다 — 측정 상태가 없으므로 **런처와 액터가 이 함수 하나를 부른다.** 재개도 재현된다.
#
#   ⚠ 이 규칙은 여기 한 곳에만 있다. 액터(fsdp_actor_worker._opsd_mp_slots)는 이 모듈을 import 해 부른다.
#     analysis/test_final_t3c.py 가 1..30 회차에서 런처 배정 == 액터 배정을 대조한다.

def final_split(path: str | None = None) -> dict:
    p = pathlib.Path(path or os.environ.get("OPSD_PROMPT_SPLIT", _data("prompt_final_split.json")))
    return json.loads(p.read_text(encoding="utf-8"))


# ════════════════════════════════════════════════════════
# js — jointall **다중 학생** (2026-09-22 17:2x 사용자 지시)
#
#   "teacher 는 jointall 세팅으로 고정(과제당 16 env 그대로), student 는 나머지 16 env 에서 3명(6/5/5),
#    task 별 학습 10 프롬프트에서 random 하게 고른다. distill 은 jointall 방식(teacher → student) 그대로."
#
#   인스턴스 i(과제 k=i%K, 절반 h=i//K):
#     h=0 → 16 env 전부 **교사 = 정식 specific**(registry canon.specific = sf_instr_map 값 — jointall 의 교사 문장)
#     h=1 → 학생 3명. env 0-5 학생 A · 6-10 학생 B · 11-15 학생 C (env_split=(6,5,5))
#   학생 3명 = random.Random(f"{seed}|{task}|{epoch}").sample(학습 10, 3) — (회차, 과제) 만으로 정해지므로
#   런처(회차 1 부트스트랩)와 액터(회차 N+2 쓰기)가 **이 함수 하나**를 부른다. 재개도 재현된다.
#   ⚠ 파일은 구조상 한 회차 늦다(위 포켓 주석) — 롤아웃 1·2 는 라벨 1, 그 뒤 롤아웃 r 은 라벨 r 을 쓴다.
#     액터는 학생 문장을 **실제 롤아웃 토큰**에서 되읽으므로(_opsd_js_collect) 라벨 밀림과 무관하게 정확하다.

def js_students(split: dict, task: str, epoch: int, n: int = 3, seed: int = 20260922) -> list[str]:
    """회차 `epoch`(1-based) 에 과제 `task` 가 쓸 학생 n 문장 — 학습 10 에서 결정론적 무작위."""
    pool = [r["text"] for r in split[task]["train"]]
    assert len(pool) >= n, f"{task}: 학습 문장 {len(pool)} < {n}"
    r = _random.Random(f"{int(seed)}|{task}|{int(epoch)}")
    return r.sample(pool, n)


def js_no_teacher() -> bool:
    """OPSD_JS_NO_TEACHER=1 (2026-11-09 리버탈 §3 "Frozen, MOSAR's gate"): **교사 인스턴스가 없다** — 모든 인스턴스가 학생(h=1).
    교사 = 동결 π0.5 ckpt 라 롤아웃할 이유가 없고, 학생 롤아웃 수는 MOSAR 와 같게 둔다(과제당 16 env · 6/5/5).
    인스턴스 수 = 과제 수(4, pipeline_stage_num=1) 이고 게이트의 T_k 는 엔진이 OPSD_TW_T_FIXED 상수로 받는다."""
    return False


def js_assign(split: dict, tasks: list[str], n_inst: int, n_env: int, n_tasks: int, epoch: int,
              teacher_of: dict, n_students: int = 3, env_split=(6, 5, 5), seed: int = 20260922) -> dict:
    """{인스턴스: [env 별 문장]} — h=0 교사 전부 · h=1 학생 n 명을 env_split 대로. (OPSD_JS_NO_TEACHER=1 이면 전부 h=1)"""
    K = int(n_tasks); n_env = int(n_env); env_split = tuple(int(x) for x in env_split)
    assert len(env_split) == int(n_students) and sum(env_split) == n_env, \
        f"env_split {env_split} 이 학생 {n_students} 명 · env {n_env} 와 안 맞는다"
    out = {}
    _nt = js_no_teacher()
    for i in range(int(n_inst)):
        k = i % K; h = 1 if _nt else i // K; t = tasks[k]
        if h == 0:
            out[i] = [teacher_of[t]] * n_env
        else:
            st = js_students(split, t, epoch, n=int(n_students), seed=seed)
            row = []
            for s, c in zip(st, env_split):
                row += [s] * c
            out[i] = row
    return out


def js_check(a: dict, split: dict, tasks: list[str], n_tasks: int, n_env: int, teacher_of: dict,
             n_students: int = 3, env_split=(6, 5, 5)) -> list[str]:
    """배정이 규칙대로인지 — 어긋난 점의 목록(비어 있으면 정상)."""
    K = int(n_tasks); bad = []
    _nt = js_no_teacher()
    for i, row in a.items():
        i = int(i); k = i % K; h = 1 if _nt else i // K; t = tasks[k]
        if len(row) != int(n_env):
            bad.append(f"인스턴스 {i}: env {len(row)} != {n_env}"); continue
        if h == 0:
            if set(row) != {teacher_of[t]}:
                bad.append(f"인스턴스 {i}(교사): 교사 한 문장이 아니다 {sorted({x[:24] for x in row})}")
        else:
            pool = {r["text"] for r in split[t]["train"]}
            uniq = []
            for x in row:
                if x not in uniq: uniq.append(x)
            if len(uniq) != int(n_students):
                bad.append(f"인스턴스 {i}(학생): 서로 다른 문장 {len(uniq)} != {n_students}")
            if any(x not in pool for x in uniq):
                bad.append(f"인스턴스 {i}(학생): 학습 10 밖 문장 {[x[:24] for x in uniq if x not in pool]}")
            if teacher_of[t] in uniq:
                bad.append(f"인스턴스 {i}(학생): 교사 문장이 학생 슬롯에 있다")
            if [row.count(x) for x in uniq] != list(env_split):
                bad.append(f"인스턴스 {i}(학생): env 배분 {[row.count(x) for x in uniq]} != {list(env_split)}")
    return bad
