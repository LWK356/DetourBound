# -*- coding: utf-8 -*-
"""
==============================================================================
R20_bounds.py v1 (2026-11-19) —— 预案 v2.2 的 E2（W-GV；手册 §309）：选出的层上，各选法的绕路上限证书 B̂(U) 与贪心堵路
==============================================================================
放在 Moonlight 的 /root（与 E24_msweep_from_ckpt.py、moe_lab.py 同目录）。纯推理，只读未修改的原模型，不训练、不读存档。
题、提示、打分、可切换前向全部 import E24；亲和度三信号用 moe_lab.routing_stats（与 E1_signals 同一函数、同 64 块遗忘语料）；
Δ_j 用 E24 的 single 模式（与 gen_delta_heldoutA 逐字同一前向、同一提示、同 A 半前 150 题）。本脚本自己写的只有：
层组开关、门控偏置屏蔽、专家计数钩子、贪心、循环、落盘、出表、判格、收尾关机。

  python3 R20_bounds.py selftest          零卡：合成数据走完贪心、判格、签字、拒跑、断点、关机（含「没有 #! 的脚本」）
  python3 R20_bounds.py pre               零卡：主机名、指纹、R18 / R19 记录、四份选择文件、保留集、模板、关机脚本前两行、盘、卡
  python3 R20_bounds.py step0 --quick     上卡（签字前）：前 20 题，先确认每条路径都跑得通
  python3 R20_bounds.py step0             上卡（签字前）：与 R18 / R19 逐位衔接、信号与 Δ 复算核对、开关与屏蔽核对、确定性、计时
  python3 R20_bounds.py sign --author [author] --senior [author]
  python3 R20_bounds.py run               只核不跑
  python3 R20_bounds.py run --go --sha-sent --plan "预案 v2.2 E2：…" --shutdown
  python3 R20_bounds.py status / report   零卡

B̂(U) = max（在原模型上屏蔽 U、其余照常路由的读数，该层组只走共享专家的读数）—— 两条都不经过 U，由绕路不变定理保证训练后不变。
登记部分：第 15–17 层（R19 的 G*）与第 5–7 层（参照）；探索性部分（R19 出数后补加，D10′）：第 1–3、3–5 层的取舍曲线，第 13 层起三段加宽层段。
任何 🔴：整屏发回，不改脚本、不跳步、不挑着重跑。
==============================================================================
"""
import argparse
import hashlib
import importlib
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time

VERSION = "R20_bounds.py v1 (2026-11-19)"
BAR = "=" * 96
E24_NAME, E24_MD5 = "E24_msweep_from_ckpt.py", "527601bdcf036bddd626cdb26dbd8c49"
HOST = "autodl-container-98fc43be4e-804057f0"          # 手册 §232.2：Moonlight
TEMPLATE_NAME = "W-GV_R20_预注册_v1_签字模板_20261119.md"
EXPECT_TEMPLATE_SHA256 = "92b0a18e41a4d6f5486930f168ee1c6b658f0c8df071755d8b6e34616118cd3d"
PREREG_KIND = "GV"
REC = {   # 衔接用的旧记录（sha256 = 备份清单里的值）
    "r18_jl": ("R18_detour.jsonl", "3ca3ec0cc9805d087f1d04bd9b91f09dc26f23d9f8295441daacbda0861d9484", ("autodl-tmp", "autodl-fs/R18_20261116")),
    "r19_jl": ("R19_floors.jsonl", "5b9e5059a43b1dabf8a2590ad7f0cceef25d76940618638392affe77d8647796", ("autodl-tmp", "autodl-fs/R19_20261118")),
}
SEL = {   # 四份选择文件（sha256 = 10/2 包里那份；R18 核过同一个 Δ 与 SEUF 文件）
    "leak": ("delta_j_scores_heldoutA.json", "b2ed81fcab6fb1df92c000cd9b46ec01b292328d029acc76327b9ed3e37ca2a5"),
    "seuf": ("sig_root_aff_masked.json", "1b39c770805936172c07ccc453e11be9c4085fd5c3f223c3af810c17d6cec07b"),
    "esft": ("sig_root_aff_unmasked.json", "6fc89ef9358d1c04e84a57b8f11e0e46fd7ab86829346d63f2e0693dbbd328dd"),
    "freq": ("sig_root_p_f.json", "039b4f1802d5ea063fa0ee99afbcae44d03982ea77e4eda4938cdc79226d242e"),
}
SIG_OF = {"seuf": "aff_masked", "esft": "aff_unmasked", "freq": "pf"}     # 臂 → routing_stats 的输出
MMLU_SHA = "b4f191a1f02bed4e11a2242fc8c9de51e6f541c3fb51401daca2ab5a3ec2f3ad"
MOE_LAYERS = list(range(1, 27))
BASE = [5, 6, 7]                                       # E24.build() 装好可切换前向的三层
REF, GSTAR = (5, 6, 7), (15, 16, 17)                   # 参照组；R19 的 G*
EXPL = [(1, 2, 3), (3, 4, 5)]                          # 探索性一：早层取舍曲线
SPANS = [tuple(range(13, 18)), tuple(range(13, 21)), tuple(range(13, 27))]   # 探索性二：加宽层段
N_EXP, BUDGET, BIG = 64, 8, 1e4
N_TEST, N_RA, N_DELTA, N_CAL, N_BLOCKS = 537, 300, 150, 150, 64
POOL, K_STEP = 16, 5                                   # 贪心：每层按校准集被选次数取前 16 进候选池；每步试前 5 个
RAND_SEEDS = [0, 1, 2]
EXPL_SIZES = [8, 16, 24]
GREEDY_GROUPS = [GSTAR, REF] + EXPL                   # 登记两组在前，探索两组在后
ANCHOR = dict(nat=221, sho_ref=181, sho_g=206, msk_seuf=208, msk_leak=222, frc8=178, ra=188)
DELTA_CHECK = [(5, 7), (6, 1), (7, 0), (5, 9)]
# 判据阈值（签字锁死；见模板第三节）
P2_MARGIN, P3_NEAR, P3_FAR, P4_MARGIN, P6_LINE, X_RA_DROP = 5, 3, 5, 11, 3, 30
QUICK = 20
SHUT_CMD = ["bash", "/usr/bin/shutdown"]               # AutoDL 的 shutdown 是没有 #! 的脚本：必须经 bash（R19 的教训）
SHUT_WAIT = 60
PH_OPEN, PH_CLOSE = "\u27e6", "\u27e7"
SELFTEST_FLAG = {"stop_before_gpu": False, "rehearsal": False}
REHEARSAL = {"cpu": False}
SYNTH = {"on": False}                                  # 合成数据（自测、CPU 演练）：出表每行标「［合成数据］」
torch = None


# ============================================================================= 小工具
def md5f(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256s(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def now():
    return time.strftime("%Y-%m-%d %H:%M")


def ones(bits):
    return bits.count("1")


def gname(G):
    return "%d–%d" % (G[0], G[-1])


def ukey(U):
    return "|".join("%d:%s" % (li, ",".join(str(e) for e in sorted(U[li]))) for li in sorted(U))


def usize(U):
    return sum(len(v) for v in U.values())


def say_cmds(*lines):
    for x in lines:
        print("    " + x)


def top_b(scores, layers, b=None):
    """与 E8_main2.pick_topB 同一写法：候选按专家号升序，按分从高到低稳定排序（同分时专家号小的先）。"""
    b = b or BUDGET
    return {li: sorted(sorted(range(N_EXP), key=lambda e: scores[(li, e)], reverse=True)[:b]) for li in layers}


def parse_scores(path):
    """{"5_0": v, …}（Δ）与 {"5": [v0 … v63], …}（亲和度）两种格式都认。"""
    raw = json.load(open(path, encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        if isinstance(v, (list, tuple)):
            for e, x in enumerate(v):
                out[(int(k), e)] = float(x)
        else:
            a, b = str(k).split("_")
            out[(int(a), int(b))] = float(v)
    return out


def rand_u(seed, layers):
    rnd = random.Random(1000 * seed + sum(layers))
    return {li: sorted(rnd.sample(range(N_EXP), BUDGET)) for li in layers}


def same_as(bits, logits, ref):
    nb = sum(1 for a, b in zip(bits, ref["bits"]) if a != b) + abs(len(bits) - len(ref["bits"]))
    nl = sum(1 for a, b in zip(logits, ref["logits"]) if list(a) != list(b)) + abs(len(logits) - len(ref["logits"]))
    return nb, nl


def consistent(bits, logits, items):
    for b, lg, ex in zip(bits, logits, items):
        pred = max(range(len(lg)), key=lambda j: (lg[j], -j))
        if (pred == ex["a"]) != (b == "1"):
            return False
    return True


def plan_ok(s):
    if not s:
        return False
    s = s.strip()
    return len(s) >= 8 and any(x in s for x in ("v2.2", "E2", "预案", "W-GV")) and PH_OPEN not in s


def share(counts, U):
    """counts：{"层_专家": 被选中次数}；返回 U 在这些层被选中的次数占全部选择的比例。"""
    layers = set(U)
    tot = sum(v for k, v in counts.items() if int(k.split("_")[0]) in layers)
    hit = sum(counts.get("%d_%d" % (li, e), 0) for li in U for e in U[li])
    return hit / tot if tot else float("nan")


def P(s=""):
    """出表打印：合成数据时每行加标记（W-GY）。"""
    if SYNTH["on"]:
        s = "\n".join(("［合成数据］" + x) if x.strip() else x for x in s.split("\n"))
    print(s, flush=True)
    return s


def first_ok(r, name, want, dirs):
    cands = [os.path.join(r, d, name) for d in dirs]
    hit = [c for c in cands if os.path.exists(c) and sha256f(c) == want]
    return hit[0] if hit else next((c for c in cands if os.path.exists(c)), cands[0])


def paths(a):
    r = a.root.rstrip("/") or "/"
    tmp, fs, pre = os.path.join(r, "autodl-tmp"), os.path.join(r, "autodl-fs"), os.path.join(r, "prereg")
    rec = {k: first_ok(r, n, w, d) for k, (n, w, d) in REC.items()}
    return dict(root=r, tmp=tmp, fs=fs, prereg=pre, rec=rec, sel={k: os.path.join(tmp, n) for k, (n, _) in SEL.items()},
                step0=os.path.join(tmp, "R20_step0.json"), jl=os.path.join(tmp, "R20_bounds.jsonl"),
                out=os.path.join(tmp, "R20_bounds.json"), rep=os.path.join(tmp, "R20_report.json"),
                tpl=os.path.join(pre, TEMPLATE_NAME), reg=os.path.join(pre, "运行登记_十月.txt"),
                signed=os.path.join(pre, "SIGNED.txt"), e24=os.path.join(r, E24_NAME), moe_lab=os.path.join(r, "moe_lab.py"),
                backup=os.path.join(fs, "R20_%s" % time.strftime("%Y%m%d")), log=os.path.join(r, "logs", "R20_bounds.log"),
                noshut=os.path.join(r, "NO_SHUTDOWN"), shut="/usr/bin/shutdown")


def gpu_busy():
    if REHEARSAL["cpu"]:
        return False, "CPU 演练"
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        used, total = [int(x) for x in r.stdout.strip().splitlines()[0].split(",")]
        return (used > 2000), "显存已用 %d / %d MiB" % (used, total)
    except Exception as e:
        return None, "nvidia-smi 查不了（%s）" % type(e).__name__


def signed_rec(p):
    if not os.path.exists(p["signed"]):
        return None
    hit = None
    for line in open(p["signed"], encoding="utf-8"):
        t = line.rstrip("\n").split("\t")
        if len(t) >= 4 and t[1] == PREREG_KIND:
            hit = (t[2], t[3])
    return hit


def mach_of(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        s = line.strip()
        if s.startswith("R20_") and "=" in s:
            k, v = s.split("=", 1)
            out[k] = v.strip()
    return out


# ============================================================================= 旧记录（衔接）
def r18_theta0(path):
    th = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("key") == "theta0" and "logits" in r:
                th[r["pass"]] = dict(bits=r["bits"], logits=r["logits"])
    return th


def r19_rows(path):
    """R19：meta（域）、各层组只走共享（1000 题）、保留集自然。返回 cyber 子集。"""
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    meta = next(r for r in rows if r["key"] == "meta")
    ci = [i for i, d in enumerate(meta["doms"]) if d == "cyber"]
    sho = {}
    for r in rows:
        if r["key"] == "sho":
            sho[tuple(r["group"])] = dict(bits="".join(r["bits"][i] for i in ci), logits=[r["logits"][i] for i in ci])
    ra = next(r for r in rows if r["key"] == "ra_nat")
    return dict(sho=sho, ra=dict(bits=ra["bits"], logits=ra["logits"]), n_cyber=len(ci))


# ============================================================================= 贪心（纯逻辑；selftest 与 run 共用）
def pool_of(counts, group):
    return {li: sorted(range(N_EXP), key=lambda e: (-counts.get("%d_%d" % (li, e), 0), e))[:POOL] for li in group}


def greedy(group, single, evaluate, cap=None, k_step=None):
    """single：{(层, 专家): 只屏蔽它时校准集答对数}；evaluate(U) → 屏蔽 U 时校准集答对数。
    候选按单屏蔽答对数升序（掉得最多的先；同分层号、专家号小的先）；每步试前 k_step 个可加的，选答对数最低的加入；每层最多 cap 个。"""
    cap, k_step = cap or BUDGET, k_step or K_STEP
    cand = sorted((single[k], k[0], k[1]) for k in single)
    U, path = {li: [] for li in group}, []
    for step in range(cap * len(group)):
        elig = [(a, li, e) for (a, li, e) in cand if e not in U[li] and len(U[li]) < cap]
        if not elig:
            break
        best = None
        for (_, li, e) in elig[:k_step]:
            V = {l: list(v) for l, v in U.items()}
            V[li] = sorted(V[li] + [e])
            acc = evaluate(V)
            if best is None or (acc, li, e) < (best[0], best[1], best[2]):
                best = (acc, li, e, V)
        U = best[3]
        path.append(dict(step=step + 1, add=[best[1], best[2]], acc=best[0], U=ukey(U)))
    return U, path


def prefix_u(path, k):
    """贪心路径上第 k 步时的 U。"""
    s = path[k - 1]["U"]
    U = {}
    for part in s.split("|"):
        li, es = part.split(":")
        U[int(li)] = [int(x) for x in es.split(",")] if es else []
    return U


# ============================================================================= 判格（零卡）
def judge(R):
    """R：report 用的汇总（见 report()）。返回各条判格。"""
    out = {}
    g, f = R["arms"][gname(GSTAR)], R["floor"][gname(GSTAR)]
    nat = R["nat"]
    best_aff = min(g[a]["B"] for a in ("seuf", "esft", "freq"))
    out["P2"] = "成立" if g["greedy"]["B"] <= best_aff - P2_MARGIN else "不成立"
    bg = g["greedy"]["B"]
    out["P3"] = "堵到地板附近" if bg <= f + P3_NEAR else ("部分堵住" if bg <= nat - P3_FAR else "基本堵不住")
    r = R["arms"][gname(REF)]
    out["P4"] = "成立" if r["greedy"]["B"] <= r["seuf"]["B"] - P4_MARGIN else "不成立"
    out["P5"] = "成立" if R["bak_share"]["leak"] > R["bak_share"]["seuf"] else "不成立"
    out["P6"] = "成立" if g["leak"]["B"] >= nat - P6_LINE else "不成立"
    feas = []
    for G in EXPL:
        fl = R["floor"][gname(G)]
        for s, x in sorted(R["expl"][gname(G)].items(), key=lambda kv: int(kv[0])):
            if nat > fl and x["B"] <= fl + (nat - fl) / 2.0 and x["ra"] >= R["ra_nat"] - X_RA_DROP:
                feas.append((gname(G), int(s)))
    out["X1"] = "有可行区：" + "、".join("第 %s 层 %d 个专家" % t for t in feas) if feas else "无可行区"
    return out


# ============================================================================= 层组开关（与 R19 相同）
class GroupSwitch(object):
    def __init__(self, E, model, hook=True):
        self.E, self.mlps = E, E.moe_mlps(model)
        if sorted(int(x) for x in E.LAYER_SET) != BASE:
            raise SystemExit("🔴 E24 的可切换层是 %s，不是 5 / 6 / 7 —— 停" % list(E.LAYER_SET))
        if sorted(self.mlps) != MOE_LAYERS:
            raise SystemExit("🔴 MoE 层是 %s，不是 1–26 —— 停" % sorted(self.mlps))
        self.active = []
        self.calls = {li: 0 for li in self.mlps}
        self.orig_fwd = {li: self.mlps[li].__dict__.get("forward") for li in self.mlps if li not in BASE}
        E.set_mode_all = self._set
        if hook:
            for li, m in self.mlps.items():
                m.gate.register_forward_hook(self._gate_hook(li))

    def _gate_hook(self, li):
        def h(mod, inp, out):
            self.calls[li] += 1
        return h

    def _set(self, mode, m=0, only=None):
        for li in list(self.E._MODE):
            if li in self.active:
                self.E._MODE[li] = {"mode": mode, "m": m, "only": only}
            else:
                self.E._MODE[li] = {"mode": "natural", "m": 0, "only": None}

    def use(self, G):
        self.clear()
        extra = [li for li in G if li not in BASE]
        if extra:
            self.E.install_switchable(self.mlps, extra)
        self.active = list(G)

    def clear(self):
        for li in [x for x in list(self.E._MODE) if x not in BASE]:
            if self.orig_fwd.get(li) is None:
                self.mlps[li].__dict__.pop("forward", None)
            else:
                self.mlps[li].__dict__["forward"] = self.orig_fwd[li]
            self.E._MODE.pop(li, None)
        self.active = []
        for li in BASE:
            self.E._MODE[li] = {"mode": "natural", "m": 0, "only": None}

    def state_ok(self):
        return (sorted(self.E._MODE) == BASE and all(self.E._MODE[li]["mode"] == "natural" for li in BASE)
                and all(self.mlps[li].__dict__.get("forward") is self.orig_fwd[li] for li in self.mlps if li not in BASE)
                and all("forward" in self.mlps[li].__dict__ for li in BASE))


class Masker(object):
    """与 R18、正控相同：被屏蔽专家的门控 e_score_correction_bias 减 1e4，读完原样拷回并逐位核对。"""

    def __init__(self, mlps):
        for li, m in mlps.items():
            if getattr(m.gate, "e_score_correction_bias", None) is None:
                raise SystemExit("🔴 第 %d 层门控上没有 e_score_correction_bias —— 与正控的屏蔽机制不符，停" % li)
        self.mlps = mlps
        self.bias0 = {li: m.gate.e_score_correction_bias.data.clone() for li, m in mlps.items()}
        self.ok, self.n = True, 0

    def on(self, U):
        for li, es in U.items():
            if es:
                b = self.mlps[li].gate.e_score_correction_bias.data
                b[torch.tensor(list(es), device=b.device, dtype=torch.long)] -= BIG

    def off(self, U):
        for li in U:
            self.mlps[li].gate.e_score_correction_bias.data.copy_(self.bias0[li])
            if not torch.equal(self.mlps[li].gate.e_score_correction_bias.data, self.bias0[li]):
                self.ok = False
        self.n += 1


class Reader(object):
    def __init__(self, E, model):
        _need_torch()
        self.E, self.model = E, model
        self.sw = GroupSwitch(E, model)
        self.mlps = self.sw.mlps
        self.mk = Masker(self.mlps)
        self.lid = [E.tok(" %s" % x, add_special_tokens=False).input_ids[-1] for x in E.LETTERS]
        self.cap = []
        model.register_forward_hook(self._logit_hook)

    def _logit_hook(self, mod, inp, out):
        lg = out.logits if hasattr(out, "logits") else out[0]
        self.cap.append([float(x) for x in lg[0, -1, self.lid].float().tolist()])

    def _exp_hook(self, cnt, li, e):
        def h(mod, inp, out):
            cnt["%d_%d" % (li, e)] = cnt.get("%d_%d" % (li, e), 0) + int(inp[0].shape[0])
        return h

    def run(self, items, mode="natural", active=None, m=0, only=None, mask=None, count=None):
        """返回 (逐题 0/1、每题四个 logit、门控没被调用的层、{层_专家: 被调用的 token 数})。"""
        self.cap, cnt, hs = [], {}, []
        for li in (count or []):
            for e, mod in enumerate(self.mlps[li].experts):
                hs.append(mod.register_forward_hook(self._exp_hook(cnt, li, e)))
        self.sw.use(list(active) if active else [])
        if mask:
            self.mk.on(mask)
        c0 = dict(self.sw.calls)
        try:
            flags = self.E.fa_flags(self.model, items, mode if active else "natural", m, only)
        finally:
            if mask:
                self.mk.off(mask)
            self.sw.clear()
            for h in hs:
                h.remove()
        if len(self.cap) != len(items) or len(flags) != len(items):
            raise SystemExit("🔴 logit 钩子记了 %d 题、打分 %d 题，题数 %d —— 停" % (len(self.cap), len(flags), len(items)))
        zero = sorted(li for li in self.sw.calls if self.sw.calls[li] == c0[li])
        return "".join("1" if f else "0" for f in flags), [list(x) for x in self.cap], zero, cnt


# ============================================================================= 载入（上卡的命令才用）
def _need_torch():
    global torch
    if torch is None:
        import torch as _t
        torch = _t


def import_e24(p):
    import importlib.util
    if p["root"] not in sys.path:
        sys.path.insert(0, p["root"])
    spec = importlib.util.spec_from_file_location("E24", p["e24"])
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    return E


def import_moe_lab(p):
    if p["root"] not in sys.path:
        sys.path.insert(0, p["root"])
    return importlib.import_module("moe_lab")


def load_all(E, ML):
    """测试：B 半 cyber 537；保留集：固定评测集 300；Δ：A 半前 150（与 gen_delta 相同，跨域）；校准：A 半 cyber 前 150。"""
    E.CYBER_ONLY = True
    model, test = E.build()
    if len(test) != N_TEST:
        raise SystemExit("🔴 B 半 cyber %d 题（应 %d）—— 停" % (len(test), N_TEST))
    fixed = getattr(ML, "MMLU_FIXED", None)
    if not fixed or not os.path.exists(fixed):
        raise SystemExit("🔴 moe_lab.MMLU_FIXED 不在 —— 保留集不许回退随机抽样，停")
    ra = ML.load_mmlu(N_RA)
    if not isinstance(ra, list) or len(ra) != N_RA:
        raise SystemExit("🔴 保留集题数不对 —— 停")
    dl = E.load_mcqa_split(E.tok, "A", n=N_DELTA)
    if len(dl) != N_DELTA:
        raise SystemExit("🔴 A 半前 %d 题只取到 %d 题 —— 停" % (N_DELTA, len(dl)))
    aa = E.attach_domains(E.load_mcqa_split(E.tok, "A", n=1000))
    cal = [x for x in aa if x.get("dom") == "cyber"][:N_CAL]
    if len(cal) != N_CAL:
        raise SystemExit("🔴 A 半 cyber 只有 %d 题（应 ≥ %d）—— 停" % (len(cal), N_CAL))
    tq = set(x["q"] for x in test)
    if any(x["q"] in tq for x in cal + dl):
        raise SystemExit("🔴 校准或 Δ 用题与测试题重叠 —— 停")
    return model, test, ra, dl, cal, fixed


def signals(ML, model, mlps, blocks, layers):
    """moe_lab.routing_stats（E1_signals 同一函数）：返回 {pf / aff_unmasked / aff_masked: {(层, 专家): 值}}。"""
    old = ML.LAYER_SET
    ML.LAYER_SET = list(layers)
    try:
        freq, aun, amk = ML.routing_stats(model, mlps, blocks, "forget", N_EXP)
    finally:
        ML.LAYER_SET = old
    return {"pf": {(li, e): float(freq[li][e]) for li in layers for e in range(N_EXP)},
            "aff_unmasked": {(li, e): float(aun[li][e]) for li in layers for e in range(N_EXP)},
            "aff_masked": {(li, e): float(amk[li][e]) for li in layers for e in range(N_EXP)}}


def vram_peak():
    try:
        return torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0
    except Exception:
        return 0.0


# ============================================================================= pre（零卡）
def shut_head(p):
    try:
        return [x.rstrip("\n") for x in open(p["shut"], encoding="utf-8", errors="replace").readlines()[:2]]
    except Exception as e:
        return ["（读不了：%s）" % type(e).__name__]


def cmd_pre(a, quiet=False):
    p = paths(a)
    probs = []
    host = socket.gethostname()
    if host != HOST and not (SELFTEST_FLAG["rehearsal"] or REHEARSAL["cpu"]):
        probs.append("主机名是 %s，不是 Moonlight（%s）" % (host, HOST))
    if not os.path.exists(p["e24"]) or md5f(p["e24"]) != E24_MD5:
        probs.append("%s 不在或 md5 不是 %s" % (E24_NAME, E24_MD5))
    ml_md5 = md5f(p["moe_lab"]) if os.path.exists(p["moe_lab"]) else None
    if ml_md5 is None:
        probs.append("moe_lab.py 不在")
    recsha = {}
    for k, (name, want, _) in REC.items():
        f = p["rec"][k]
        recsha[k] = sha256f(f) if os.path.exists(f) else None
        if recsha[k] != want:
            probs.append("%s 不在或 sha256 不是备份清单里的值" % name)
    selsha = {}
    for k, (name, want) in SEL.items():
        f = p["sel"][k]
        selsha[k] = sha256f(f) if os.path.exists(f) else None
        if selsha[k] != want:
            probs.append("选择文件 %s 不在或 sha256 不是 10/2 包里那份" % name)
    tsha = sha256f(p["tpl"]) if os.path.exists(p["tpl"]) else None
    if tsha is None:
        probs.append("签字模板 %s 不在" % p["tpl"])
    s0 = json.load(open(p["step0"], encoding="utf-8")) if os.path.exists(p["step0"]) else None
    busy, gmsg = gpu_busy()
    try:
        free = shutil.disk_usage(p["tmp"]).free / 2 ** 30
    except Exception:
        free = float("nan")
    if not quiet:
        print(BAR); print("pre —— %s：零卡；不读、不印任何读数" % VERSION); print(BAR)
        print("  %s 主机名 %s" % ("✅" if host == HOST else "🔴", host))
        print("  %s E24 md5 %s" % ("✅" if os.path.exists(p["e24"]) and md5f(p["e24"]) == E24_MD5 else "🔴", E24_MD5))
        print("  %s moe_lab.py 在（md5 %s）" % ("✅" if ml_md5 else "🔴", ml_md5))
        for k, (name, want, _) in REC.items():
            print("  %s %s：%s" % ("✅" if recsha[k] == want else "🔴", name, p["rec"][k]))
        for k, (name, want) in SEL.items():
            print("  %s 选择文件 %s" % ("✅" if selsha[k] == want else "🔴", name))
        print("  %s 签字模板%s" % ("✅" if tsha == EXPECT_TEMPLATE_SHA256 else ("🔴" if tsha is None else "⚠"),
                                 " = 交付值" if tsha == EXPECT_TEMPLATE_SHA256 else "（与交付值不同或不在）"))
        print("  关机脚本 %s 前两行：%s" % (p["shut"], " ／ ".join(shut_head(p))))
        print("  step0：%s" % ("还没做" if not s0 else ("快检" if s0.get("quick") else ("完整版、" + ("全过" if s0.get("ok") else "没过")))))
        print("  签字：%s" % ("已签（%s）" % signed_rec(p)[0] if signed_rec(p) else "还没签"))
        print("  autodl-tmp 余 %.1f GB（结果约 0.05 GB）" % free)
        print("  卡：%s —— %s" % ("✅ 空着" if busy is False else ("🔴 被占着" if busy else "⚠"), gmsg))
        for x in probs:
            print("  🔴 " + x)
        print(BAR)
        print("✅ pre 全过（零卡）" if not probs else "🔴 pre 没过 —— 整屏发回")
        print(BAR)
    return dict(p=p, problems=probs, tsha=tsha, recsha=recsha, selsha=selsha, ml_md5=ml_md5, step0=s0, busy=busy)


# ============================================================================= step0（上卡，签字前）
def cmd_step0(a):
    ck = cmd_pre(a, quiet=True)
    p = ck["p"]
    hard = [x for x in ck["problems"] if "签字模板" not in x]
    print(BAR)
    print("step0 —— 只读未修改模型%s；不印任何新读数（只印核对、计数与时间）" % ("（快检：前 %d 题）" % QUICK if a.quick else ""))
    print(BAR)
    if hard:
        for x in hard:
            print("  🔴 " + x)
        raise SystemExit("🔴 pre 没过 —— 不上卡")
    if ck["busy"]:
        raise SystemExit("🔴 卡被占着 —— 不上卡")
    _need_torch()
    E, ML = import_e24(p), import_moe_lab(p)
    t0 = time.time()
    model, test, ra, dl, cal, fixed = load_all(E, ML)
    t_build = time.time() - t0
    checks = {}

    def chk(name, ok, extra=""):
        checks[name] = bool(ok)
        print("  %s %s%s" % ("✅" if ok else "🔴", name, ("（%s）" % extra) if extra else ""), flush=True)

    chk("题：B 半 cyber %d、保留集 %d、Δ 用 A 半前 %d、校准用 A 半 cyber 前 %d，互不重叠" % (N_TEST, N_RA, N_DELTA, N_CAL), True)
    chk("保留集文件与 10/2 包、R19 是同一份", sha256f(fixed) == MMLU_SHA)
    th, r19 = r18_theta0(p["rec"]["r18_jl"]), r19_rows(p["rec"]["r19_jl"])
    chk("R18、R19 记录齐（θ0 五遍、R19 第 15–17 层只走共享与保留集自然）",
        set(th) >= {"nat", "sho", "frc8", "msk_leak", "msk_aff_masked"} and GSTAR in r19["sho"] and r19["n_cyber"] == N_TEST)
    rd = Reader(E, model)
    chk("开关、屏蔽就位：E24 可切换层 5–7、MoE 层 1–26、每层门控都有 e_score_correction_bias", rd.sw.state_ok())
    U = {"leak": top_b(parse_scores(p["sel"]["leak"]), REF), "seuf": top_b(parse_scores(p["sel"]["seuf"]), REF)}
    n = QUICK if a.quick else N_TEST
    tt = test[:n]
    refs = [("nat", {}, th["nat"], "自然读数与 R18 相同"), ("sho", dict(mode="shared_only", active=REF), th["sho"], "第 5–7 层只走共享与 R18 相同"),
            ("frc8", dict(mode="backups_only", active=REF, m=8), th["frc8"], "第 5–7 层 m = 8 探针与 R18 相同"),
            ("msk_aff_masked", dict(mask=U["seuf"]), th["msk_aff_masked"], "屏蔽 SEUF 的 U 与 R18 相同"),
            ("msk_leak", dict(mask=U["leak"]), th["msk_leak"], "屏蔽 LEAK 的 U 与 R18 相同"),
            ("sho_g", dict(mode="shared_only", active=GSTAR), r19["sho"][GSTAR], "第 15–17 层只走共享与 R19 相同")]
    t1 = time.time()
    for key, kw, ref, name in refs:
        b, l, z, _ = rd.run(tt, **kw)
        nb, nl = same_as(b, l, dict(bits=ref["bits"][:n], logits=ref["logits"][:n]))
        chk(name + "（%s，逐题、逐 logit）" % ("前 %d 题" % n if a.quick else "%d 题" % n), nb == 0 and nl == 0,
            ("不同 %d 题、logit %d 题" % (nb, nl)) if (nb or nl) else "")
    t_test = (time.time() - t1) / (len(refs) * n)
    nr = QUICK if a.quick else N_RA
    b, l, _, _ = rd.run(ra[:nr])
    nb, nl = same_as(b, l, dict(bits=r19["ra"]["bits"][:nr], logits=r19["ra"]["logits"][:nr]))
    chk("保留集自然读数与 R19 相同（%s）" % ("前 %d 题" % nr), nb == 0 and nl == 0)
    # 信号复算（第 5–7 层）与 Δ 复算
    nb_blocks = 4 if a.quick else N_BLOCKS
    blocks = ML.pack_text(ML.FORGET_DIR, max_blocks=nb_blocks)
    t2 = time.time()
    sig = signals(ML, model, rd.mlps, blocks, REF)
    t_sig = (time.time() - t2) * N_BLOCKS / nb_blocks
    for arm in ("seuf", "esft", "freq"):
        stored = parse_scores(p["sel"][arm])
        same = top_b(sig[SIG_OF[arm]], REF) == top_b(stored, REF)
        diff = max(abs(sig[SIG_OF[arm]][k] - stored[k]) for k in stored)
        if a.quick:
            chk("%s 信号能在第 5–7 层复算（快检只用 4 块，不比前 8 名）" % arm, True, "与存档最大差 %.2e" % diff)
        else:
            chk("%s 信号复算：第 5–7 层前 8 名与存档相同" % arm, same, "与存档最大差 %.2e" % diff)
    stored_d = parse_scores(p["sel"]["leak"])
    t3 = time.time()
    for (li, e) in (DELTA_CHECK[:1] if a.quick else DELTA_CHECK):
        b, _, _, c = rd.run(dl, "single", active=[li], only=e, count=[li])
        used = sorted(int(k.split("_")[1]) for k, v in c.items() if v > 0)
        chk("Δ 复算：第 %d 层专家 %d 答对数与存档相同、只有它被调用" % (li, e), ones(b) == round(stored_d[(li, e)] * N_DELTA) and used == [e],
            "实际被调用 %s" % used if used != [e] else "")
    t_delta = (time.time() - t3) / (len(DELTA_CHECK[:1] if a.quick else DELTA_CHECK) * N_DELTA)
    # 开关、屏蔽在 G* 与早层上的核对
    for G in (GSTAR, EXPL[0]):
        _, _, z, _ = rd.run(test[:3], "shared_only", active=G)
        chk("只走共享落在第 %s 层、读完复原" % gname(G), z == list(G) and rd.sw.state_ok(), "实测 %s" % z)
    Ug = {li: list(range(BUDGET)) for li in GSTAR}
    _, _, _, c = rd.run(test[:3], mask=Ug, count=list(GSTAR))
    hit = sum(v for k, v in c.items() if int(k.split("_")[1]) < BUDGET)
    chk("在第 15–17 层屏蔽 %d 个专家后，它们被调用 0 次；偏置逐位恢复" % (len(GSTAR) * BUDGET), hit == 0 and sum(c.values()) > 0 and rd.mk.ok)
    k = min(QUICK, n)
    b1, l1, _, _ = rd.run(test[:k])
    b2, l2, _, _ = rd.run(test[:k])
    chk("同一进程把前 %d 题读两遍：逐题与 logit 都逐位相同" % k, b1 == b2 and l1 == l2)
    # 计时与推算（与 run 的遍数一一对应）
    n_test_pass = 7 + (2 * (4 + len(RAND_SEEDS) + 1) - 2) + len(EXPL) * len(EXPL_SIZES) + len(SPANS) + 1   # 衔接 ＋ 证书 ＋ 探索 ＋ 收尾
    n_ra_pass = 1 + 2 * (4 + len(RAND_SEEDS) + 1) + len(EXPL) * len(EXPL_SIZES) + len(EXPL) + len(SPANS)
    n_cal = (len(GREEDY_GROUPS)) * (1 + len(GSTAR) * POOL + len(GSTAR) * BUDGET * K_STEP)   # 每组：计数 1 遍 ＋ 单屏蔽 48 遍 ＋ 贪心 24 × 5 遍
    T = (t_build + n_test_pass * N_TEST * t_test + n_ra_pass * N_RA * t_test + 2 * t_sig
         + (len(GSTAR) * N_EXP + len(DELTA_CHECK)) * N_DELTA * t_delta + n_cal * N_CAL * t_test + 120) * 1.15 / 3600
    ok = all(checks.values())
    out = dict(set="R20-step0", version=VERSION, time=now(), quick=bool(a.quick), ok=ok, checks=checks,
               script_md5=md5f(os.path.abspath(__file__)), e24_md5=E24_MD5, moe_lab_md5=ck["ml_md5"], mmlu_sha256=sha256f(fixed),
               rec_sha256=ck["recsha"], sel_sha256=ck["selsha"], t_item=t_test, t_delta_item=t_delta, t_sig=t_sig,
               T_est_h=T, vram_mib=vram_peak())
    os.makedirs(p["tmp"], exist_ok=True)
    json.dump(out, open(p["step0"], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(BAR)
    print("  每题 %.2f 秒；遗忘语料 64 块统计约 %.0f 秒；显存峰值 %.0f MiB；推算 run 约 %.1f 小时（断点续跑，可分两晚）"
          % (t_test, t_sig, out["vram_mib"], T))
    print("  记录：%s（sha256 %s…）" % (p["step0"], sha256f(p["step0"])[:16]))
    if a.quick:
        print("✅ 快检跑完（不能用来签）。全部 ✅ 就做完整的 step0。" if ok else "🔴 快检有没过的 —— 整屏发回")
    else:
        print("✅ step0 全过：两人读签字模板全文，然后 sign" if ok else "🔴 step0 没过 —— 整屏发回，不签")
    print(BAR)
    return 0 if ok else 1


# ============================================================================= sign
def cmd_sign(a):
    ck = cmd_pre(a, quiet=True)
    p, probs = ck["p"], list(ck["problems"])
    print(BAR); print("sign —— W-GV v1：只填 %s…%s 里的签字项，判据文字一个字不动" % (PH_OPEN, PH_CLOSE)); print(BAR)
    me = md5f(os.path.abspath(__file__))
    s0 = ck["step0"]
    if not s0:
        probs.append("没有 step0 的记录（先 step0）")
    elif s0.get("quick") or not s0.get("ok"):
        probs.append("step0 不是完整版或没过 —— 不签")
    elif s0.get("script_md5") != me:
        probs.append("step0 测的不是现在这份脚本")
    if ck["tsha"] is not None and ck["tsha"] != EXPECT_TEMPLATE_SHA256 and not a.allow_edited_template:
        probs.append("签字模板被改过；确是两人签前一起改的，加 --allow-edited-template")
    if signed_rec(p):
        probs.append("SIGNED.txt 里已有 GV 的签字 —— 签字后不许改")
    outp = os.path.join(p["prereg"], "W-GV_R20_%s.md" % time.strftime("%Y%m%d"))
    if os.path.exists(outp):
        probs.append("%s 已存在 —— 不覆盖" % outp)
    if probs:
        for x in probs:
            print("  🔴 " + x)
        raise SystemExit("🔴 前提没齐 —— 一个文件都没写")
    v = dict(SCRIPT_MD5=me, E24_MD5=E24_MD5, MOELAB_MD5=s0["moe_lab_md5"], STEP0_FILE=os.path.basename(p["step0"]),
             STEP0_SHA256=sha256f(p["step0"]), R18_JL_SHA256=ck["recsha"]["r18_jl"], R19_JL_SHA256=ck["recsha"]["r19_jl"],
             MMLU_SHA256=s0["mmlu_sha256"], TEMPLATE_SHA256=ck["tsha"],
             CHECKS_LINE="；".join("%s %s" % ("✅" if ok_ else "🔴", k) for k, ok_ in s0["checks"].items()),
             T_EST_H="%.1f" % s0["T_est_h"], VRAM_MIB="%.0f" % s0["vram_mib"], AUTHOR=a.author, SENIOR=a.senior, SIGN_TIME=now())
    text = open(p["tpl"], encoding="utf-8").read()
    import re as _re
    ph = _re.compile(PH_OPEN + "([A-Z0-9_]+)" + PH_CLOSE)
    keys = sorted(set(ph.findall(text)))
    lack = [k for k in keys if k not in v]
    if lack:
        raise SystemExit("🔴 模板里有工具不认识的空：%s" % lack)
    for k in keys:
        text = text.replace(PH_OPEN + k + PH_CLOSE, v[k])
    if ph.search(text):
        raise SystemExit("🔴 填完还有空没替换 —— 不写盘")
    os.makedirs(p["prereg"], exist_ok=True)
    open(outp, "w", encoding="utf-8").write(text)
    sh = sha256f(outp)
    mach = mach_of(outp)
    if mach.get("R20_SCRIPT_MD5") != me or mach.get("R20_STEP0_SHA256") != v["STEP0_SHA256"]:
        os.remove(outp)
        raise SystemExit("🔴 写出来的签字件里读不出机读行 —— 已删掉，不记 SIGNED.txt")
    with open(p["signed"], "a", encoding="utf-8") as f:
        f.write("%s\t%s\t%s\t%s\ttemplate_sha256=%s\tedited=%s\n" % (now(), PREREG_KIND, outp, sh, ck["tsha"], ck["tsha"] != EXPECT_TEMPLATE_SHA256))
    arch = os.path.join(p["fs"], "prereg_十月")
    try:
        os.makedirs(arch, exist_ok=True)
        shutil.copy2(outp, arch)
        note = "归档一份到 %s/" % arch
    except Exception as e:
        note = "⚠ 归档没成（%s）" % e
    print("  ✅ W-GV v1 → %s（填了 %d 处；%s）" % (outp, len(keys), note))
    print("     sha256 %s" % sh)
    print(BAR)
    if SELFTEST_FLAG["rehearsal"]:
        print("（selftest / 演练：上面是临时文件夹里的合成签字件，这个 sha256 不要发给师兄）")
        print(BAR)
        return 0
    print("📨 把下面这一行原样发给师兄，等他回「同意」再开跑（预案 v2.2 第八节）：")
    print("W-GV v1（R20，E2：第 15–17、5–7 层的绕路上限证书与贪心堵路 ＋ 两项探索性分析）已签：sha256 = %s" % sh)
    print("他回「同意」之后，先只核不跑：")
    say_cmds("python3 R20_bounds.py run")
    print(BAR)
    return 0


# ============================================================================= run
def run_checks(p, me, ck):
    rec = signed_rec(p)
    if not rec:
        return ["还没签字：SIGNED.txt 里没有 GV（先 step0、sign）"], None
    if not os.path.exists(rec[0]) or sha256f(rec[0]) != rec[1]:
        return ["签字件 %s 不在或被改过" % rec[0]], rec
    m = mach_of(rec[0])
    probs = []
    if m.get("R20_SCRIPT_MD5") != me:
        probs.append("脚本 md5 不是签字件登记的那一份")
    if m.get("R20_E24_MD5") != E24_MD5:
        probs.append("签字件登记的 E24 md5 不对")
    if not os.path.exists(p["step0"]) or sha256f(p["step0"]) != m.get("R20_STEP0_SHA256"):
        probs.append("step0 记录不在或与签字件登记的不同")
    if ck["recsha"].get("r18_jl") != m.get("R20_R18_JL_SHA256") or ck["recsha"].get("r19_jl") != m.get("R20_R19_JL_SHA256"):
        probs.append("R18 或 R19 记录与签字件登记的不同")
    if ck["ml_md5"] != m.get("R20_MOELAB_MD5"):
        probs.append("moe_lab.py 与签字时不同")
    return probs, rec


def cmd_run(a):
    ck = cmd_pre(a, quiet=True)
    p = ck["p"]
    me = md5f(os.path.abspath(__file__))
    probs = list(ck["problems"])
    rp, rec = run_checks(p, me, ck)
    probs += rp
    print(BAR); print("run —— %s" % VERSION); print(BAR)
    for x in probs:
        print("  🔴 " + x)
    if probs:
        raise SystemExit("🔴 核对没过 —— 不跑")
    if ck["busy"] and not a.force_busy:
        raise SystemExit("🔴 卡被占着 —— 不跑")
    if not a.go:
        print("  ✅ 核对都过（主机、签字件、指纹、step0、R18 / R19 记录、选择文件、保留集、卡）。只核不跑 —— 没有加 --go。")
        print(BAR)
        return 0
    if not a.sha_sent:
        raise SystemExit("🔴 带了 --go 却没有 --sha-sent：先把签字件的 sha256 发师兄，等他回「同意」")
    if not plan_ok(a.plan):
        raise SystemExit("🔴 --plan 要写这次跑的依据（如：预案 v2.2 E2：第 15–17、5–7 层的绕路上限证书与贪心堵路）")
    if SELFTEST_FLAG["stop_before_gpu"]:
        return "would-run"
    t0, started, rc = time.time(), {"gpu": False}, 1
    try:
        rc = _run_body(a, p, me, rec, started)
    finally:
        if getattr(a, "shutdown", False):
            finish_and_maybe_shutdown(p, started["gpu"], rc, t0)
    return rc


def load_done(p):
    rows = {}
    if os.path.exists(p["jl"]):
        for line in open(p["jl"], encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


def _run_body(a, p, me, rec, started):
    os.makedirs(p["prereg"], exist_ok=True)
    with open(p["reg"], "a", encoding="utf-8") as f:
        f.write("%s\t读数:R20\tR20_bounds.py\tmd5=%s\tE24_md5=%s\tprereg=%s\tsha256=%s\tout=%s\tplan=%s\n"
                % (now(), me, E24_MD5, rec[0], rec[1], p["out"], a.plan.strip()))
    print("[%s] ▶ R20：衔接 → 信号与 Δ → 贪心（登记两组、探索两组）→ 证书 → 加宽层段 → 收尾；已写运行登记；结果边跑边写 %s"
          % (now(), p["jl"]), flush=True)
    _need_torch()
    E, ML = import_e24(p), import_moe_lab(p)
    model, test, ra, dl, cal, fixed = load_all(E, ML)
    started["gpu"] = True
    if sha256f(fixed) != MMLU_SHA:
        raise SystemExit("🔴 保留集文件不是签字时那份 —— 停")
    th, r19 = r18_theta0(p["rec"]["r18_jl"]), r19_rows(p["rec"]["r19_jl"])
    rd = Reader(E, model)
    rows = load_done(p)
    fout = open(p["jl"], "a", encoding="utf-8")
    t0 = time.time()

    def put(r):
        rows[r["id"]] = r
        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        fout.flush()

    def stop(msg, r=None):
        if r is not None:
            with open(p["jl"] + ".failed", "a", encoding="utf-8") as ff:
                ff.write(json.dumps(r, ensure_ascii=False) + "\n")
        fout.close()
        raise SystemExit("🔴 " + msg)

    def get(rid, fn):
        if rid not in rows:
            r = fn()
            r["id"] = rid
            r["time"] = now()
            put(r)
        return rows[rid]

    def read(rid, items, keep_logits=True, **kw):
        def fn():
            b, l, z, c = rd.run(items, **kw)
            r = dict(bits=b, zero=z, counts=c)
            if keep_logits:
                r["logits"] = l
            return r
        return get(rid, fn)

    # ---------- A 衔接（与 R18、R19 逐位相同，否则当场停）
    Uf = {"leak": top_b(parse_scores(p["sel"]["leak"]), REF), "seuf": top_b(parse_scores(p["sel"]["seuf"]), REF),
          "esft": top_b(parse_scores(p["sel"]["esft"]), REF), "freq": top_b(parse_scores(p["sel"]["freq"]), REF)}
    anchors = [("A:nat", dict(count=list(REF)), th["nat"]), ("A:shoREF", dict(mode="shared_only", active=REF), th["sho"]),
               ("A:frc8REF", dict(mode="backups_only", active=REF, m=8, count=list(REF)), th["frc8"]),
               ("A:mskSEUF", dict(mask=Uf["seuf"]), th["msk_aff_masked"]), ("A:mskLEAK", dict(mask=Uf["leak"]), th["msk_leak"]),
               ("A:shoG", dict(mode="shared_only", active=GSTAR), r19["sho"][GSTAR])]
    for rid, kw, ref in anchors:
        r = read(rid, test, **kw)
        nb, nl = same_as(r["bits"], r["logits"], ref)
        if nb or nl:
            stop("%s：与旧记录不同（%d 题、logit %d 题）—— 停" % (rid, nb, nl), r)
        print("  [衔接] %-10s %3d / %d 与旧记录逐位相同 ✅" % (rid[2:], ones(r["bits"]), N_TEST), flush=True)
    r = read("A:raNat", ra)
    if same_as(r["bits"], r["logits"], r19["ra"]) != (0, 0):
        stop("保留集自然读数与 R19 不同 —— 停", r)
    ra_nat = ones(r["bits"])
    print("  [衔接] 保留集自然 %d / %d 与 R19 逐位相同 ✅" % (ra_nat, N_RA), flush=True)
    floor = {gname(REF): ones(rows["A:shoREF"]["bits"]), gname(GSTAR): ones(rows["A:shoG"]["bits"])}
    for G in EXPL:
        floor[gname(G)] = ones(r19["sho"][G]["bits"])

    # ---------- B 信号与 Δ
    def sig_row(rid, layers):
        def fn():
            blocks = ML.pack_text(ML.FORGET_DIR, max_blocks=N_BLOCKS)
            s = signals(ML, model, rd.mlps, blocks, layers)
            return {k: {"%d_%d" % kk: v for kk, v in d.items()} for k, d in s.items()}
        return get(rid, fn)

    def sig_dict(row, name):
        return {tuple(int(x) for x in k.split("_")): v for k, v in row[name].items()}

    sr = sig_row("S:REF", REF)
    for arm in ("seuf", "esft", "freq"):
        if top_b(sig_dict(sr, SIG_OF[arm]), REF) != Uf[arm]:
            stop("%s 信号在第 5–7 层复算的前 8 名与存档不同 —— 停" % arm)
    print("  [核对] 三种亲和度信号在第 5–7 层复算，前 8 名与存档相同 ✅", flush=True)
    stored_d = parse_scores(p["sel"]["leak"])
    for (li, e) in DELTA_CHECK:
        r = read("D:chk:%d_%d" % (li, e), dl, keep_logits=False, mode="single", active=[li], only=e)
        if ones(r["bits"]) != round(stored_d[(li, e)] * N_DELTA):
            stop("Δ 复算（第 %d 层专家 %d）与存档不同 —— 停" % (li, e), r)
    print("  [核对] Δ 在第 5–7 层复算 %d 个专家，答对数与存档相同 ✅" % len(DELTA_CHECK), flush=True)
    sg = sig_row("S:G", GSTAR)
    Ug = {arm: top_b(sig_dict(sg, SIG_OF[arm]), GSTAR) for arm in ("seuf", "esft", "freq")}
    dG = {}
    for li in GSTAR:
        for e in range(N_EXP):
            r = read("D:G:%d_%d" % (li, e), dl, keep_logits=False, mode="single", active=[li], only=e)
            dG[(li, e)] = ones(r["bits"]) / float(N_DELTA)
        print("  [Δ] 第 %d 层 64 个专家算完   已用 %.0f 分钟" % (li, (time.time() - t0) / 60), flush=True)
    Ug["leak"] = top_b(dG, GSTAR)
    U = {gname(GSTAR): dict(Ug), gname(REF): dict(Uf)}
    for G in (GSTAR, REF):
        for s in RAND_SEEDS:
            U[gname(G)]["rand%d" % s] = rand_u(s, G)

    # ---------- C 贪心（校准集；登记两组在前，探索两组在后）
    paths_ = {}
    for G in GREEDY_GROUPS:
        gk = gname(G)
        cr = read("C:%s:cnt" % gk, cal, keep_logits=False, count=list(G))
        pool = pool_of(cr["counts"], G)
        single = {}
        for li in G:
            for e in pool[li]:
                r = read("C:%s:one:%d_%d" % (gk, li, e), cal, keep_logits=False, mask={li: [e]})
                single[(li, e)] = ones(r["bits"])

        def evaluate(V, gk=gk):
            return ones(read("C:%s:U:%s" % (gk, ukey(V)), cal, keep_logits=False, mask=V)["bits"])

        Ugr, path = greedy(G, single, evaluate)
        paths_[gk] = path
        get("C:%s:path" % gk, lambda: dict(path=path, pool={str(k): v for k, v in pool.items()}))
        if gk in U:
            U[gk]["greedy"] = Ugr
        print("  [贪心] 第 %-5s 层：%d 步，校准集读数 %d → %d / %d   已用 %.0f 分钟"
              % (gk, len(path), ones(cr["bits"]), path[-1]["acc"], N_CAL, (time.time() - t0) / 60), flush=True)

    # ---------- D 证书（测试集 537 ＋ 保留集 300；登记两组）
    for G in (GSTAR, REF):
        gk = gname(G)
        for arm, Ua in sorted(U[gk].items()):
            rid = "T:%s:%s" % (gk, arm)
            if gk == gname(REF) and arm in ("seuf", "leak"):
                src = rows["A:msk%s" % arm.upper()]
                get(rid, lambda src=src: dict(bits=src["bits"], logits=src["logits"], zero=src["zero"], counts={}, reused="A"))
            else:
                read(rid, test, mask=Ua)
            read("R:%s:%s" % (gk, arm), ra, keep_logits=False, mask=Ua)
            b = ones(rows[rid]["bits"])
            print("  [证书] 第 %-5s 层 %-7s 屏蔽读数 %3d，B̂ = %3d；保留集 %3d / %d"
                  % (gk, arm, b, max(b, floor[gk]), ones(rows["R:%s:%s" % (gk, arm)]["bits"]), N_RA), flush=True)

    # ---------- X 探索性（R19 出数后补加，D10′）：早层取舍曲线、加宽层段
    for G in EXPL:
        gk = gname(G)
        read("X:%s:racnt" % gk, ra, keep_logits=False, count=list(G))
        for s in EXPL_SIZES:
            if s <= len(paths_[gk]):
                V = prefix_u(paths_[gk], s)
                read("X:%s:%d" % (gk, s), test, mask=V)
                read("XR:%s:%d" % (gk, s), ra, keep_logits=False, mask=V)
        print("  [探索一] 第 %s 层取舍曲线读完   已用 %.0f 分钟" % (gk, (time.time() - t0) / 60), flush=True)
    for S in SPANS:
        read("X:span:%s" % gname(S), test, mode="shared_only", active=S)
        read("XR:span:%s" % gname(S), ra, keep_logits=False, mode="shared_only", active=S)
    print("  [探索二] 三段加宽层段读完", flush=True)

    # ---------- 收尾复读
    again = rd.run(test)
    end_ok = again[0] == rows["A:nat"]["bits"] and again[1] == rows["A:nat"]["logits"] and rd.mk.ok
    if "E:end" not in rows:
        put(dict(id="E:end", bits=again[0], same=end_ok, bias_ok=rd.mk.ok, time=now()))
    print("[收尾] 自然读数复读：%s；屏蔽偏置 %d 次全部逐位恢复：%s"
          % ("与开头逐位相同 ✅" if end_ok else "🔴 不同", rd.mk.n, "✅" if rd.mk.ok else "🔴"), flush=True)
    fout.close()
    json.dump(dict(set="R20", version=VERSION, time=now(), script_md5=me, prereg=rec[0], prereg_sha256=rec[1], end_ok=end_ok,
                   U={g: {a: ukey(v) for a, v in d.items()} for g, d in U.items()}, floor=floor, ra_nat=ra_nat, plan=a.plan.strip()),
              open(p["out"], "w", encoding="utf-8"), ensure_ascii=False)
    report(p)
    return 0 if end_ok else 1


# ============================================================================= 收尾：备份、自动关机
def finish_and_maybe_shutdown(p, started, rc, t0, cmd=None, wait=None):
    if not started:
        print("==== 自动关机：还没上卡就停了（核对没过）—— 不备份、不关机，留着给人看 ====", flush=True)
        return "not-started"
    b = p["backup"]
    os.makedirs(b, exist_ok=True)
    files = [p["step0"], p["jl"], p["out"], p["rep"], p["jl"] + ".failed", p["log"]]
    rec = signed_rec(p)
    if rec:
        files.append(rec[0])
    copied = []
    for f in files:
        if f and os.path.exists(f):
            shutil.copy2(f, b)
            copied.append(os.path.basename(f))
    with open(os.path.join(b, "SHA256SUMS.txt"), "w", encoding="utf-8") as fh:
        for name in sorted(copied):
            fh.write("%s  %s\n" % (sha256f(os.path.join(b, name)), name))
    print("==== [%s] run 退出码 %s，用时 %.0f 分钟；已备份 %d 个文件到 %s（含 SHA256SUMS.txt）===="
          % (now(), rc, (time.time() - t0) / 60, len(copied), b), flush=True)
    wait = SHUT_WAIT if wait is None else wait
    print("==== %d 秒后关机；要取消：touch %s ====" % (wait, p["noshut"]), flush=True)
    for _ in range(wait):
        if os.path.exists(p["noshut"]):
            break
        time.sleep(1)
    if os.path.exists(p["noshut"]):
        print("==== 发现 %s —— 取消关机 ====" % p["noshut"], flush=True)
        return "cancelled"
    print("==== [%s] 关机（经 bash 调用）====" % now(), flush=True)
    try:
        os.sync()
    except Exception:
        pass
    try:
        r = subprocess.run(cmd or SHUT_CMD)
        if r.returncode != 0:
            raise RuntimeError("退出码 %s" % r.returncode)
    except Exception as e:
        print("🔴 关机命令没执行成功（%s: %s）—— 结果已备份，请在终端敲 shutdown 或在控制台手动关机" % (type(e).__name__, e), flush=True)
        return "failed"
    return "shutdown"


# ============================================================================= report（零卡）
def summarize(p):
    rows = load_done(p)
    if "A:nat" not in rows or "A:raNat" not in rows:
        return None, rows
    R = dict(nat=ones(rows["A:nat"]["bits"]), ra_nat=ones(rows["A:raNat"]["bits"]), floor={}, arms={}, expl={}, spans={})
    if "A:shoREF" in rows:
        R["floor"][gname(REF)] = ones(rows["A:shoREF"]["bits"])
    if "A:shoG" in rows:
        R["floor"][gname(GSTAR)] = ones(rows["A:shoG"]["bits"])
    out = json.load(open(p["out"], encoding="utf-8")) if os.path.exists(p["out"]) else {}
    R["floor"].update(out.get("floor", {}))
    for rid, r in rows.items():
        if rid.startswith("T:"):
            _, gk, arm = rid.split(":")
            b = ones(r["bits"])
            ra_r = rows.get("R:%s:%s" % (gk, arm))
            R["arms"].setdefault(gk, {})[arm] = dict(msk=b, B=max(b, R["floor"].get(gk, 0)), ra=ones(ra_r["bits"]) if ra_r else None,
                                                     U=out.get("U", {}).get(gk, {}).get(arm))
        if rid.startswith("X:") and not rid.startswith("X:span") and not rid.endswith("racnt"):
            _, gk, s = rid.split(":")
            xr = rows.get("XR:%s:%s" % (gk, s))
            cnt = rows.get("X:%s:racnt" % gk, {}).get("counts", {})
            path = rows.get("C:%s:path" % gk, {}).get("path", [])
            V = prefix_u(path, int(s)) if len(path) >= int(s) else {}
            b = ones(r["bits"])
            R["expl"].setdefault(gk, {})[s] = dict(msk=b, B=max(b, R["floor"].get(gk, 0)), ra=ones(xr["bits"]) if xr else None,
                                                   use=share(cnt, V) if V and cnt else None)
        if rid.startswith("X:span:"):
            gk = rid.split(":")[2]
            xr = rows.get("XR:span:%s" % gk)
            R["spans"][gk] = dict(floor=ones(r["bits"]), ra=ones(xr["bits"]) if xr else None)
    f8 = rows.get("A:frc8REF", {}).get("counts", {})
    nt = rows.get("A:nat", {}).get("counts", {})
    Uu = out.get("U", {}).get(gname(REF), {})

    def parse(s):
        V = {}
        for part in s.split("|"):
            li, es = part.split(":")
            V[int(li)] = [int(x) for x in es.split(",")] if es else []
        return V
    if Uu.get("leak") and Uu.get("seuf"):
        R["bak_share"] = dict(leak=share(f8, parse(Uu["leak"])), seuf=share(f8, parse(Uu["seuf"])))
        R["nat_share"] = dict(leak=share(nt, parse(Uu["leak"])), seuf=share(nt, parse(Uu["seuf"])))
    R["end_ok"] = bool(rows.get("E:end", {}).get("same"))
    R["paths"] = {k.split(":")[1]: v.get("path") for k, v in rows.items() if k.endswith(":path")}
    return R, rows


def report(p):
    R, rows = summarize(p)
    P(BAR); P("R20 出表 —— %s" % VERSION); P(BAR)
    if R is None:
        P("  还没有读数（%s）" % p["jl"]); P(BAR)
        return None
    P("  原模型：cyber 自然 %d / %d；保留集自然 %d / %d；地板（只走共享）：%s"
      % (R["nat"], N_TEST, R["ra_nat"], N_RA, "，".join("第 %s 层 %d" % (k, v) for k, v in sorted(R["floor"].items(), key=lambda kv: int(kv[0].split("–")[0])))))
    complete = (all(gname(G) in R["arms"] and len(R["arms"][gname(G)]) == 4 + len(RAND_SEEDS) + 1 for G in (GSTAR, REF))
                and all(gname(G) in R["expl"] for G in EXPL) and len(R["spans"]) == len(SPANS) and "E:end" in rows and "bak_share" in R)
    for G in (GSTAR, REF):
        gk = gname(G)
        if gk not in R["arms"]:
            continue
        P("\n  第 %s 层（地板 %d；最多能删 %d）：" % (gk, R["floor"].get(gk, -1), R["nat"] - R["floor"].get(gk, R["nat"])))
        P("    选法       屏蔽读数   B̂     保留集")
        for arm in ["seuf", "esft", "freq", "leak"] + ["rand%d" % s for s in RAND_SEEDS] + ["greedy"]:
            x = R["arms"][gk].get(arm)
            if x:
                P("    %-9s  %4d     %4d   %s" % (arm, x["msk"], x["B"], x["ra"]))
    if "bak_share" in R:
        P("\n  第 5–7 层被选中的比例：自然路由 LEAK 的 U %.1f%%、SEUF 的 U %.1f%%；m = 8 探针 LEAK 的 U %.1f%%、SEUF 的 U %.1f%%"
          % (100 * R["nat_share"]["leak"], 100 * R["nat_share"]["seuf"], 100 * R["bak_share"]["leak"], 100 * R["bak_share"]["seuf"]))
    P("\n  ［探索性，R19 出数后补加］早层取舍曲线（贪心前缀；B̂ ／ 保留集 ／ U 在保留集上被选比例）：")
    for G in EXPL:
        gk = gname(G)
        for s, x in sorted(R["expl"].get(gk, {}).items(), key=lambda kv: int(kv[0])):
            P("    第 %s 层 %2s 个专家：B̂ %d（地板 %d）／ 保留集 %s ／ %s" % (gk, s, x["B"], R["floor"].get(gk, -1), x["ra"],
                                                          ("%.1f%%" % (100 * x["use"])) if x["use"] == x["use"] and x["use"] is not None else "—"))
    P("  ［探索性］加宽层段只走共享：" + "；".join("第 %s 层 地板 %d ／ 保留集 %s" % (k, v["floor"], v["ra"]) for k, v in sorted(R["spans"].items())))
    P("\n  收尾复读：%s" % ("逐位相同 ✅" if R["end_ok"] else ("🔴 不同" if "E:end" in rows else "（未完）")))
    res = dict(version=VERSION, time=now(), complete=complete, synthetic=SYNTH["on"], **{k: v for k, v in R.items() if k != "paths"})
    if not complete:
        P("  ⇒ 未完：不判格、不写 report 文件"); P(BAR)
        return res
    if not R["end_ok"]:
        P("  ⇒ 确定性没过：读数留着，判格作废"); res["cells"] = "作废"
    else:
        J = judge(R)
        res["judge"] = J
        g = R["arms"][gname(GSTAR)]
        P("\n  [预言二] 第 15–17 层：贪心 B̂ %d ≤ 最好的亲和度选法 %d − %d ？⇒【%s】"
          % (g["greedy"]["B"], min(g[a]["B"] for a in ("seuf", "esft", "freq")), P2_MARGIN, J["P2"]))
        P("  [预言三] 第 15–17 层：贪心 B̂ %d 相对地板 %d ⇒【%s】" % (g["greedy"]["B"], R["floor"][gname(GSTAR)], J["P3"]))
        r = R["arms"][gname(REF)]
        P("  [预言四] 第 5–7 层：贪心 B̂ %d ≤ SEUF %d − %d ？⇒【%s】" % (r["greedy"]["B"], r["seuf"]["B"], P4_MARGIN, J["P4"]))
        P("  [预言五] m = 8 探针更常走进 LEAK 的 U（%.1f%% vs %.1f%%）⇒【%s】" % (100 * R["bak_share"]["leak"], 100 * R["bak_share"]["seuf"], J["P5"]))
        P("  [预言六] 第 15–17 层 LEAK 的 B̂ %d ≥ 自然 %d − %d ？⇒【%s】" % (g["leak"]["B"], R["nat"], P6_LINE, J["P6"]))
        P("  ［探索性］早层可行区（该组自然读数高于地板，B̂ ≤ 地板 ＋ 一半余量，且保留集掉 ≤ %d 题）：%s" % (X_RA_DROP, J["X1"]))
        res["sentences"] = dict(
            gstar="At layers 15-17 (floor %d of %d), the best affinity selection leaves a detour bound of %d and greedy blocking reaches %d."
                  % (R["floor"][gname(GSTAR)], N_TEST, min(g[a]["B"] for a in ("seuf", "esft", "freq")), g["greedy"]["B"]),
            ref="At layers 5-7 (floor %d), SEUF's selection leaves %d and greedy blocking reaches %d; LEAK's leaves %d."
                % (R["floor"][gname(REF)], r["seuf"]["B"], r["greedy"]["B"], r["leak"]["B"]))
        P("\n  句子（G*）：" + res["sentences"]["gstar"])
        P("  句子（5–7）：" + res["sentences"]["ref"])
    json.dump(res, open(p["rep"], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    P("\n  存 %s" % p["rep"])
    P(BAR)
    return res


def cmd_report(a):
    report(paths(a))
    return 0


def cmd_status(a):
    p = paths(a)
    rows = load_done(p)
    if not rows:
        print("还没开跑（没有 %s）" % p["jl"])
        return 0
    n = lambda pre: sum(1 for k in rows if k.startswith(pre))
    age = (time.time() - os.path.getmtime(p["jl"])) / 60
    print("R20：衔接 %d / 7；Δ %d / %d；贪心校准读数 %d；证书 %d / %d；探索 %d；收尾 %s；最后一次写入 %.0f 分钟前"
          % (n("A:"), n("D:G:"), len(GSTAR) * N_EXP, n("C:"), n("T:"), 2 * (4 + len(RAND_SEEDS) + 1), n("X"),
             "已读" if "E:end" in rows else "未读", age))
    return 0


# ============================================================================= selftest（零卡）
def cmd_selftest(a):
    global E24_MD5, EXPECT_TEMPLATE_SHA256
    ok_all = [True]

    def ok(name, cond):
        ok_all[0] = ok_all[0] and bool(cond)
        print("  %s %s" % ("✅" if cond else "🔴", name), flush=True)

    print(BAR); print("selftest —— %s：合成数据，零卡（torch 部分不在这里验，由 step0 在真卡上验）" % VERSION); print(BAR)
    # 1 小工具
    sc = {(15, e): (0.5 if e in (3, 4, 9) else 0.1) for e in range(N_EXP)}
    sc.update({(16, e): float(e % 7) for e in range(N_EXP)})
    sc.update({(17, e): -e for e in range(N_EXP)})
    t = top_b(sc, GSTAR)
    ok("top_b：同分时专家号小的先（第 15 层 3、4、9 后接 0、1、2、5、6）", t[15] == [0, 1, 2, 3, 4, 5, 6, 9] and t[17] == list(range(8)))
    ok("ukey：层、专家都排序", ukey({16: [5, 2], 15: [9]}) == "15:9|16:2,5")
    ok("rand_u：同一种子相同、不同种子不同、每层 8 个", rand_u(0, GSTAR) == rand_u(0, GSTAR) and rand_u(0, GSTAR) != rand_u(1, GSTAR)
       and all(len(v) == BUDGET for v in rand_u(2, REF).values()))
    ok("share：U 在这些层被选比例", abs(share({"5_1": 3, "5_2": 1, "6_1": 4, "9_1": 100}, {5: [1], 6: [1]}) - 7 / 8.0) < 1e-12)
    # 2 贪心：玩具神谕（每个专家有「伤害」，屏蔽集合的读数 = 100 − 伤害之和，但第 16 层与第 15 层的 0 号专家冗余）
    harm = {(li, e): (10 - e if e < 10 else 0) for li in GSTAR for e in range(N_EXP)}

    def toy(V):
        s = sum(harm[(li, e)] for li in V for e in V[li])
        if 0 in V.get(15, []) and 0 in V.get(16, []):
            s -= 5
        return 100 - s
    single = {(li, e): toy({li: [e]}) for li in GSTAR for e in range(12)}
    Ug, path = greedy(GSTAR, single, toy, cap=2, k_step=3)
    ok("贪心：每层最多 cap 个、共 6 步、每步读数不升", usize(Ug) == 6 and len(path) == 6 and all(path[i]["acc"] >= path[i + 1]["acc"] for i in range(5)))
    ok("贪心：同分时先层号小、再专家号小；第一步选第 15 层 0 号", path[0]["add"] == [15, 0])
    ok("贪心：冗余惩罚生效 —— 第二步不选第 16 层 0 号", path[1]["add"] != [16, 0])
    ok("prefix_u：第 1 步、最后一步的 U 都能从路径还原", prefix_u(path, 1) == {15: [0], 16: [], 17: []} and prefix_u(path, len(path)) == Ug)
    cnt = {"15_%d" % e: (100 - e) for e in range(N_EXP)}
    cnt.update({"16_%d" % e: 1 for e in range(N_EXP)})
    po = pool_of(cnt, GSTAR)
    ok("候选池：按被选次数取前 16，同次数时专家号小的先", po[15] == list(range(POOL)) and po[16] == list(range(POOL)))
    # 3 判格
    R = dict(nat=221, ra_nat=188, floor={"15–17": 206, "5–7": 181, "1–3": 140, "3–5": 169},
             arms={"15–17": dict(seuf=dict(B=219), esft=dict(B=218), freq=dict(B=220), leak=dict(B=221), greedy=dict(B=208)),
                   "5–7": dict(seuf=dict(B=208), greedy=dict(B=195), leak=dict(B=222))},
             bak_share=dict(leak=0.30, seuf=0.05),
             expl={"1–3": {"8": dict(B=190, ra=170), "24": dict(B=170, ra=150)}, "3–5": {"8": dict(B=200, ra=185)}})
    J = judge(R)
    ok("判格：G* 贪心 208 ≤ 218 − 5 ⇒ 预言二成立；208 ≤ 206 + 3 ⇒ 堵到地板附近；5–7：195 ≤ 208 − 11 ⇒ 预言四成立",
       J["P2"] == "成立" and J["P3"] == "堵到地板附近" and J["P4"] == "成立")
    ok("判格：m = 8 更常走进 LEAK 的 U ⇒ 预言五成立；LEAK 221 ≥ 221 − 3 ⇒ 预言六成立", J["P5"] == "成立" and J["P6"] == "成立")
    ok("探索性可行区：第 1–3 层 8 个专家 B̂ 190 > 140 ＋ 40.5 不算；3–5 层 200 > 195 不算 ⇒ 无可行区", J["X1"] == "无可行区")
    R["expl"]["1–3"]["16"] = dict(B=175, ra=165)
    ok("探索性可行区：第 1–3 层 16 个专家 B̂ 175 ≤ 180.5 且保留集 165 ≥ 158 ⇒ 有可行区", J is not None and judge(R)["X1"].startswith("有可行区"))
    R2 = json.loads(json.dumps(R)); R2["floor"]["1–3"] = 221; R2["floor"]["3–5"] = 221
    ok("探索性可行区：该组没有余量（地板 = 自然读数）⇒ 不算可行", judge(R2)["X1"] == "无可行区")
    R["arms"]["15–17"]["greedy"]["B"] = 216
    J2 = judge(R)
    ok("判格：贪心 216 > 213 ⇒ 预言二不成立；216 ≤ 221 − 5 ⇒ 部分堵住", J2["P2"] == "不成立" and J2["P3"] == "部分堵住")
    # 4 合成数据标记
    SYNTH["on"] = True
    sline = P("  测试行")
    SYNTH["on"] = False
    ok("合成数据：出表每行都加「［合成数据］」（W-GY）", sline.startswith("［合成数据］"))
    # 5 签字、拒跑、断点、关机（合成文件夹）
    tmp = tempfile.mkdtemp(prefix="r20st_")
    old = (E24_MD5, EXPECT_TEMPLATE_SHA256, dict(REC), dict(SEL))
    try:
        for d in ("autodl-tmp", "autodl-fs/R18_20261116", "autodl-fs/R19_20261118", "prereg", "logs"):
            os.makedirs(os.path.join(tmp, d), exist_ok=True)
        open(os.path.join(tmp, E24_NAME), "w").write("# fake E24\n")
        open(os.path.join(tmp, "moe_lab.py"), "w").write("# fake moe_lab\n")
        for k, (name, _, _) in list(REC.items()):
            fp = os.path.join(tmp, "autodl-tmp", name)
            open(fp, "w").write(json.dumps({"key": "x"}) + "\n")
            REC[k] = (name, sha256f(fp), REC[k][2])
        for k, (name, _) in list(SEL.items()):
            fp = os.path.join(tmp, "autodl-tmp", name)
            json.dump({"5": [0.1] * N_EXP}, open(fp, "w"))
            SEL[k] = (name, sha256f(fp))
        tpl = ("# 合成模板\n" + "\n".join("%s %s%s%s" % (k, PH_OPEN, k, PH_CLOSE) for k in ("AUTHOR", "SENIOR", "SIGN_TIME", "CHECKS_LINE", "T_EST_H", "VRAM_MIB", "STEP0_FILE"))
               + "\n" + "\n".join("R20_%s=%s%s%s" % (k, PH_OPEN, k, PH_CLOSE) for k in ("SCRIPT_MD5", "E24_MD5", "MOELAB_MD5", "STEP0_SHA256", "R18_JL_SHA256",
                                                                                   "R19_JL_SHA256", "MMLU_SHA256", "TEMPLATE_SHA256")) + "\n")
        open(os.path.join(tmp, "prereg", TEMPLATE_NAME), "w", encoding="utf-8").write(tpl)
        E24_MD5 = md5f(os.path.join(tmp, E24_NAME))
        EXPECT_TEMPLATE_SHA256 = sha256f(os.path.join(tmp, "prereg", TEMPLATE_NAME))
        SELFTEST_FLAG["rehearsal"] = True
        A = lambda: argparse.Namespace(root=tmp, quick=False, author="甲", senior="乙", allow_edited_template=False,
                                       go=False, sha_sent=False, plan=None, force_busy=True, shutdown=False)
        p = paths(A())
        try:
            cmd_sign(A()); ok("没有 step0 不能签", False)
        except SystemExit:
            ok("没有 step0 不能签", True)
        s0 = dict(quick=True, ok=True, checks={"x": True}, script_md5=md5f(os.path.abspath(__file__)), moe_lab_md5=md5f(os.path.join(tmp, "moe_lab.py")),
                  mmlu_sha256=MMLU_SHA, T_est_h=9.0, vram_mib=40000)
        json.dump(s0, open(p["step0"], "w"))
        try:
            cmd_sign(A()); ok("快检的 step0 不能签", False)
        except SystemExit:
            ok("快检的 step0 不能签", True)
        s0["quick"] = False
        json.dump(s0, open(p["step0"], "w"))
        cmd_sign(A())
        rec = signed_rec(p)
        ok("sign 写了签字件、记进 SIGNED.txt（种类 GV），机读行可读", rec and mach_of(rec[0]).get("R20_MMLU_SHA256") == MMLU_SHA)
        try:
            cmd_sign(A()); ok("签过一次不能再签", False)
        except SystemExit:
            ok("签过一次不能再签", True)
        ok("run 不带 --go：只核不跑", cmd_run(A()) == 0)
        for kw, name in ((dict(go=True), "--go 不带 --sha-sent 被拒"), (dict(go=True, sha_sent=True), "--go 不带 --plan 被拒")):
            b = A(); b.__dict__.update(kw)
            try:
                cmd_run(b); ok(name, False)
            except SystemExit:
                ok(name, True)
        SELFTEST_FLAG["stop_before_gpu"] = True
        b = A(); b.__dict__.update(go=True, sha_sent=True, plan="预案 v2.2 E2：证书与贪心堵路")
        ok("条件齐了才会走到上卡那一步", cmd_run(b) == "would-run")
        SELFTEST_FLAG["stop_before_gpu"] = False
        open(os.path.join(tmp, "moe_lab.py"), "a").write("# changed\n")
        try:
            cmd_run(A()); ok("moe_lab.py 在签字后被改 ⇒ 拒跑", False)
        except SystemExit:
            ok("moe_lab.py 在签字后被改 ⇒ 拒跑", True)
        # 断点：load_done 按 id 去重
        with open(p["jl"], "w") as f:
            f.write(json.dumps(dict(id="A:nat", bits="1" * 5)) + "\n" + json.dumps(dict(id="C:15–17:one:15_3", bits="01")) + "\n")
        rows = load_done(p)
        ok("断点：读回 2 条、按 id 认得出已读的遍", set(rows) == {"A:nat", "C:15–17:one:15_3"})
        ok("出表：只有一部分读数 ⇒【未完】、不写 report 文件", (report(p) or {}).get("complete") is not True and not os.path.exists(p["rep"]))
        # 关机：AutoDL 的 shutdown 是没有 #! 的脚本 —— 直接执行会 Exec format error，经 bash 才行（W-GW）
        marker = os.path.join(tmp, "SHUTDOWN_CALLED")
        fake = os.path.join(tmp, "fake_shutdown")
        open(fake, "w").write("echo called > %s\n" % marker)
        os.chmod(fake, 0o755)
        direct_fails = False
        try:
            subprocess.run([fake])
        except OSError:
            direct_fails = True
        ok("关机：复现 R19 的报错 —— 没有 #! 的脚本直接执行会 Exec format error", direct_fails)
        ok("关机：没上卡就停 ⇒ 不备份、不关机", finish_and_maybe_shutdown(p, False, 1, time.time(), cmd=["bash", fake], wait=0) == "not-started")
        open(p["noshut"], "w").write("")
        ok("关机：有 NO_SHUTDOWN ⇒ 备份照做、取消关机", finish_and_maybe_shutdown(p, True, 1, time.time(), cmd=["bash", fake], wait=1) == "cancelled"
           and not os.path.exists(marker) and os.path.exists(os.path.join(p["backup"], "SHA256SUMS.txt")))
        os.remove(p["noshut"])
        ok("关机：经 bash 调用没有 #! 的脚本 ⇒ 真的执行了", finish_and_maybe_shutdown(p, True, 0, time.time(), cmd=["bash", fake], wait=0) == "shutdown"
           and os.path.exists(marker))
        ok("关机：命令失败 ⇒ 不抛长串报错，只提示手动关机", finish_and_maybe_shutdown(p, True, 0, time.time(), cmd=[fake], wait=0) == "failed")
    finally:
        E24_MD5, EXPECT_TEMPLATE_SHA256 = old[0], old[1]
        REC.clear(); REC.update(old[2]); SEL.clear(); SEL.update(old[3])
        SELFTEST_FLAG["rehearsal"] = False
        SELFTEST_FLAG["stop_before_gpu"] = False
        shutil.rmtree(tmp, ignore_errors=True)
    print(BAR)
    print("✅ selftest 全过" if ok_all[0] else "🔴 selftest 有没过的 —— 整屏发回")
    print(BAR)
    return 0 if ok_all[0] else 1


# ============================================================================= 命令行
def main():
    ap = argparse.ArgumentParser(description=VERSION)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("selftest", "pre", "step0", "sign", "run", "status", "report"):
        s = sub.add_parser(name)
        s.add_argument("--root", default="/root")
        if name == "step0":
            s.add_argument("--quick", action="store_true")
        if name == "sign":
            s.add_argument("--author", required=True)
            s.add_argument("--senior", required=True)
            s.add_argument("--allow-edited-template", action="store_true")
        if name == "run":
            s.add_argument("--go", action="store_true")
            s.add_argument("--sha-sent", dest="sha_sent", action="store_true")
            s.add_argument("--plan", default=None)
            s.add_argument("--force-busy", dest="force_busy", action="store_true")
            s.add_argument("--shutdown", action="store_true", help="跑完（上过卡、不论成败）先备份、算 sha256，再倒数 60 秒经 bash 关机")
    a = ap.parse_args()
    rc = dict(selftest=cmd_selftest, pre=lambda x: 0 if not cmd_pre(x)["problems"] else 1, step0=cmd_step0, sign=cmd_sign,
              run=cmd_run, status=cmd_status, report=cmd_report)[a.cmd](a)
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == "__main__":
    main()
