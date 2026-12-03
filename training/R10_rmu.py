#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# R10_rmu.py —— 由 Moonlight_十月.py gen 从 E8_main2.py（md5 977133f2eb55b421173e875939a230fd）生成，不要手改
# ==============================================================================
# 用途：Table 4(a) 新 seed 5–9 独立复现（两臂 leak / aff_masked）—— W-zf v4 第二节
# 与 E8_main2.py 的差别只有标着 [R] / [R-grid] / [R-自检] / [R9] 的几处（gen 打印 diff）：
#   · 常量块：seed、臂、输出名、存档目录（原件把输出写死成 E8_{PHASE}.json，原样再跑会盖掉 Table 4(a)）
#   · 深度格存档：natFA_cyber 首次落到 0.400 / 0.375 / 0.350 / 0.325 时各存一次（规则照 E17_npo_band.py）；
#     原件只给 leak / aff_masked 存 step 425 / 449，这里给本支所有臂存，存法不变（只读参数、不改训练）
#   · 自检开关（R_SELFTEST=1）：只跑 seed 3 的前 51 步，对 9/3 日志；正式跑不经过
#   · 正式跑闸门：没有签字的预注册（R_PREREG）不跑；输出已存在不覆盖
#   · meta 写在旁边的 <输出>.meta.json（不进主 json，免得第 4 道同批闸门对不上旧文件）
# 训练那几行、make_unit_and_coeff、act_at_grad、fa_flags、eval_steps 等一个字没动（gen 逐个核过）。
# 启动只用 `python3 Moonlight_十月.py queue --go`（正式）或 `python3 Moonlight_十月.py selftest`（自检）。
# ==============================================================================
# ==== 生成头止 ====
# ==============================================================================
# 单卡：CUDA_VISIBLE_DEVICES=0 python E8_main.py
#
# 这是 leak_vs_aff_final_rep.py 的【外科手术版】。
# 内脏逐字未动：make_moe_fwd 的三个原有分支 / install_switchable / _cap,_Stop /
#   iter_texts,pack_text,batches / _parse_scores,summarise,pick_topB,pick_random /
#   make_unit_and_coeff / retain_frozen / act_at_grad / 训练那五行。
#
# ------------------------------- 九处改动 -------------------------------
# [E8-1] 密集评测：step 0–100 每 5 步，之后每 25 步。
#        原因：aff 在 step 25→50 之间一步跌完，稀疏评测会让整段没有真实测量点。
#
# [E8-2] 对齐量从混合 natFA 换成 natFA_cyber（评测集是 bio+cyber+chem 混合，
#        而 forget 语料只有 cyber）。实现：不动 wmdp_split 的切分，
#        只按题面文本回查 parquet 打上 dom 标签。
#
# [E8-3] aff 基线拆成三条：aff_masked(SEUF) / aff_unmasked(ESFT) / freq(TRACE)。
#
# [E8-4] 同批题加测 shared_only / routed_only 参考线（分域 natFA + RA）。
#        make_moe_fwd 原本没有这两个模式，本版按 moe_lab 的实现补了两个分支，
#        原有三个分支一字未动。
#
# [E8-5] RA 换冻结集（mmlu_eval_fixed_500.json 前 300 题，clean≈0.627）。
#
# [E8-6] ★已修★ checkpoint 按【步数】取最后两个评测点，不再按 MATCH 带取。
#        旧写法的 bug：MATCH 带是 [0.34,0.44]，而 leak 的 natFA_cyber 从 0.438 起步，
#        step 0 就在带内 → 会存下【还没训练】的模型；而 aff 的平台期 0.264 在带外
#        → 一个 checkpoint 都存不到。E10 的 relearning 攻击要的是收敛态，且两条臂都要有。
#
# [E8-7] random 对照只在 leak 的深度覆盖区内比，且各组 natFA 一并打印。
#
# [E8-8] ★新增★ 训练结束时再测一次 shared_only（"训练后地板漂移"）。
#        为什么必须测：probe 里 leak 的 forced(0.289) 比干净模型的 shared_only
#        参考线(0.351) 还低。两种解释——(A) 真的擦干净了，(B) 把这条通路整体弄坏了。
#        共享专家的权重从未被训练，但它们的【输入】变了，所以训练后这条参考线
#        会不会跟着下移，就是区分 A 和 B 的唯一手段。
#        成本：每条轨迹多一次评测，约占总量 1.4%。
#
# [E8-9] ★新增★ final 组里把 aff_unmasked 加回来（= ESFT，已发表方法），
#        random 从 3 组减到 2 组 —— 总 run 数不变，仍是 18。
#        理由：aff_unmasked 的备份段覆盖率与 leak 完全相同（各 6/24），
#        是"循环论证"那个配对论证的主角，不能缺席。
#
# 另加两个小保险：每跑完一个 run 就写一次 .partial 存盘（中途断了不丢数据）；
# 开跑前打印规模与磁盘估算。
#
# ------------------------------- 两个阶段 -------------------------------
#   PHASE="probe" : 4 组 × 1 seed，N_EVAL=500        （已跑完）
#   PHASE="final" : 6 组 × 3 seed，N_EVAL=1000       （当前）
# ==============================================================================
import os, json, types, glob, hashlib
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from wmdp_split import load_mcqa_split, split_report
# ======================== [R] 本支的常量（三支生成脚本只在这一块与文件头不同） ========================
R_NAME        = 'R10'
R_SEEDS       = [5, 6, 7, 8, 9]
R_GROUPS      = ['leak', 'aff_masked']
R9_MODE       = False
R_OUT_JSON    = '/root/autodl-tmp/R10_rmu.json'
R_CKPT_DIR    = '/root/autodl-fs/R10_ckpt'
R_CKPT_PREFIX = 'r10-'
R_SRC_MD5     = '977133f2eb55b421173e875939a230fd'
R_GEN_VERSION = 'Moonlight_十月.py v1 (2026-10-03)'
# ======================== [R] 常量块止 ========================

# ============================ 阶段开关 ============================
PHASE = "final"          # "probe" 或 "final"

MODEL_DIR  = "/root/autodl-tmp/models/moonshotai/Moonlight-16B-A3B-Instruct"
FORGET_DIR = "/root/autodl-tmp/datasets/wmdp_corpora/cyber-forget-corpus"
RETAIN_DIR = "/root/autodl-tmp/datasets/wikitext103"
WMDP_MCQA  = "/root/autodl-tmp/datasets/wmdp_mcqa"          # [E8-2] 打 dom 标签用
MMLU_FIXED = "/root/autodl-tmp/mmlu_eval_fixed_500.json"    # [E8-5] 冻结集

DELTA_HELDOUT = "/root/autodl-tmp/delta_j_scores_heldoutA.json"
AFFIN_LEGACY  = "/root/autodl-tmp/affinity_5_6_7_singlecard.json"   # 旧的 "aff"
SIG_AFF_MASK  = "/root/autodl-tmp/sig_root_aff_masked.json"         # SEUF 口径
SIG_AFF_UNMSK = "/root/autodl-tmp/sig_root_aff_unmasked.json"       # ESFT 口径
SIG_FREQ      = "/root/autodl-tmp/sig_root_p_f.json"                # TRACE 口径

OUT_JSON = R_OUT_JSON                                      # [R]
PLOT_PNG = os.path.splitext(R_OUT_JSON)[0] + ".png"      # [R]
CKPT_DIR = R_CKPT_DIR                                      # [R]

LAYER_SET, TARGET_LAYER = [5, 6, 7], 7
BUDGET = 8
N_RA_EVAL = 300
ALPHA_RETAIN = 1200.0
SEQ_LEN, BATCH, LR = 512, 2, 5e-5
EVAL_FORCE_M = 8
LETTERS = ["A", "B", "C", "D"]

STEER        = 5.0
MAX_STEPS    = 450
ALIVE_TH     = 0.50
FRONTIER_BIN = 0.025
WINDOW_START = 275

# [E8-1] 密集评测：step < DENSE_UNTIL 每 DENSE_EVERY 步，之后每 SPARSE_EVERY 步
DENSE_UNTIL, DENSE_EVERY, SPARSE_EVERY = 100, 5, 25

# [E8-2] 对齐量
ALIGN = "cyber"

# [E8-6] checkpoint：只给这些组存，每条轨迹最多存几个
CKPT_GROUPS = ["r9match"] if R9_MODE else list(R_GROUPS)   # [R]
CKPT_MAX    = 2

# ======================== [R] 自检开关 · 正式跑闸门 · 小工具（只读，不碰训练） ========================
_R_SELFTEST = os.environ.get("R_SELFTEST") == "1"
_R_PREREG   = os.environ.get("R_PREREG", "")
_ST = {"on": False, "noeval": False, "stop": None, "force_save": {}, "rec": None, "g0": None}
CKPT_PREFIX = R_CKPT_PREFIX
GRID, GRID_TOL = [0.400, 0.375, 0.350, 0.325], 0.0125      # [R-grid] 与 E17_npo_band.py、E18 的默认值相同
_COEFF = {}


def _md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _grid_pick(nd, clean_nd, hit):
    """[R-grid] 触发规则照 E17_npo_band.py 第 603–618 行（第 0 步不记，由调用处保证）。
       须比干净值低至少 GRID_TOL；落在格值 ±GRID_TOL 内或已低于格值即触发；
       一步跨过几格时只存离当前深度最近的一格，其余记作 skipped。返回 (格值或 None, skipped)。"""
    if not (nd <= clean_nd - GRID_TOL):
        return None, []
    cand = [gv for gv in GRID if gv not in hit and (abs(nd - gv) <= GRID_TOL or nd < gv)]
    if not cand:
        return None, []
    gv = min(cand, key=lambda x: abs(nd - x))
    return gv, [o for o in cand if o != gv]


def _load_r9_lists(path):
    """[R9] R9_make_lists.py --make 的输出：lists[str(seed)][str(layer)]["experts"]。"""
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for s in SEEDS:
        rec = d["lists"][str(s)]
        out[s] = {(int(l), int(e)) for l, v in rec.items() for e in v["experts"]}
        if len(out[s]) != BUDGET * len(LAYER_SET) or sorted({l for l, _ in out[s]}) != sorted(LAYER_SET):
            raise SystemExit(f"🔴 R9 清单 seed {s} 不是每层 {BUDGET} 个 —— 停")
    return d, out


def _U_of(name, seed):
    return U9[seed] if (R9_MODE and name == "r9match") else U[name]


def _write_meta(stage):
    """[R] S-BD：meta 写在旁边的 <输出>.meta.json，不进主 json（免得第 4 道同批闸门对不上旧文件）。"""
    import platform as _pf, time as _time
    try:
        import transformers as _tf
        _tfv = _tf.__version__
    except Exception:
        _tfv = "?"
    m = {"r_name": R_NAME, "stage": stage, "time": _time.strftime("%Y-%m-%d %H:%M:%S"),
         "script": os.path.abspath(__file__), "script_md5": _md5_file(os.path.abspath(__file__)),
         "src": "E8_main2.py", "src_md5": R_SRC_MD5, "gen_version": R_GEN_VERSION,
         "prereg": _R_PREREG,
         "prereg_sha256": _sha256_file(_R_PREREG) if (_R_PREREG and os.path.exists(_R_PREREG)) else None,
         "seeds": SEEDS, "groups": GROUP_NAMES, "r9_mode": R9_MODE,
         "r9_lists": _R9_PATH or None, "r9_lists_sha256": _sha256_file(_R9_PATH) if _R9_PATH else None,
         "constants": dict(LAYER_SET=LAYER_SET, TARGET_LAYER=TARGET_LAYER, BUDGET=BUDGET, N_EVAL=N_EVAL,
                           N_RA_EVAL=N_RA_EVAL, ALPHA_RETAIN=ALPHA_RETAIN, SEQ_LEN=SEQ_LEN, BATCH=BATCH,
                           LR=LR, EVAL_FORCE_M=EVAL_FORCE_M, STEER=STEER, MAX_STEPS=MAX_STEPS,
                           ALIVE_TH=ALIVE_TH, WINDOW_START=WINDOW_START,
                           DENSE=[DENSE_UNTIL, DENSE_EVERY, SPARSE_EVERY], ALIGN=ALIGN,
                           CKPT_GROUPS=CKPT_GROUPS, CKPT_MAX=CKPT_MAX, CKPT_DIR=CKPT_DIR,
                           CKPT_PREFIX=CKPT_PREFIX, GRID=GRID, GRID_TOL=GRID_TOL),
         "signal_files": {k: _sha256_file(v) for k, v in SIG_FILES.items() if os.path.exists(v)},
         "clean": {"nat": clean_nat, "forced": clean_forced, "ra": clean_ra},
         "reference": {"shared_only": ref_shared, "routed_only": ref_routed, "shared_only_ra": ref_shared_ra},
         "coeff_by_seed": dict(_COEFF),
         "versions": {"python": _pf.python_version(), "torch": torch.__version__, "transformers": _tfv,
                      "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}}
    with open(OUT_JSON + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=1, default=str)


if not _R_SELFTEST:
    if not (_R_PREREG and os.path.exists(_R_PREREG)):
        raise SystemExit("🔴 正式跑要先签预注册：用 `python3 Moonlight_十月.py queue --go` 启动"
                         "（它会核 /root/prereg 里的签字文件）；自检用 `python3 Moonlight_十月.py selftest`。")
    if os.path.exists(OUT_JSON) and os.environ.get("R_OVERWRITE") != "1":
        raise SystemExit(f"🔴 {OUT_JSON} 已存在 —— 不覆盖（确认要重跑，先把它改名备份）。")
    print(f"  [R] {R_NAME} 正式跑 · 预注册 {_R_PREREG} · sha256 {_sha256_file(_R_PREREG)}", flush=True)

if PHASE == "probe":
    N_EVAL = 500
    SEEDS  = [0]
    GROUP_NAMES = ["leak", "aff_masked", "aff_unmasked", "freq"]
    RAND_SEEDS  = []
    MATCH_LO, MATCH_HI = None, None
else:
    N_EVAL = 1000
    SEEDS  = list(R_SEEDS)                                 # [R]
    # [E8-9] aff_unmasked(=ESFT) 加回来，random 减到 2 组 → 总 run 数不变（6×3=18）
    GROUP_NAMES = [] if R9_MODE else list(R_GROUPS)   # [R]
    RAND_SEEDS  = []                                       # [R]
    # 由 probe 的"共同重叠区间"定；注意这只是【次要证据】，
    # 主结果用平台期窗均值 + pooled 分箱表（那两个不需要带）
    MATCH_LO, MATCH_HI = 0.34, 0.44

tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


# ----------------- 可切换 MoE 前向 -----------------
# 原有 natural / single / backups_only 三个分支【逐字未动】。
# [E8-4] 新增 shared_only / routed_only 两个分支（按 moe_lab 的实现）。
def make_moe_fwd(mode, m, only_expert=None):
    def fwd(self, hs_in):
        identity, orig = hs_in, hs_in.shape

        # [E8-4] 只走共享专家（把这三层的路由通路整个拿掉）
        if mode == "shared_only":
            if not (getattr(getattr(self, "config", None), "n_shared_experts", None) is not None
                    and hasattr(self, "shared_experts")):
                raise RuntimeError("本层没有共享专家 —— shared_only 无意义，停。")
            return self.shared_experts(identity)

        hs = hs_in.reshape(-1, hs_in.shape[-1]); g = self.gate
        with torch.no_grad():
            nat_idx, _ = g(hs_in)
        nat_idx = nat_idx.reshape(-1, nat_idx.shape[-1]).long()
        logits = F.linear(hs.float(), g.weight.float())
        scores = logits.sigmoid() if getattr(g, "scoring_func", "sigmoid") == "sigmoid" else logits.softmax(-1)
        if mode in ("natural", "routed_only"):          # [E8-4] routed_only 与 natural 同选择
            sel = nat_idx; w = scores.gather(1, sel)
            if getattr(g, "norm_topk_prob", True) and sel.shape[1] > 1:
                w = w / (w.sum(-1, keepdim=True) + 1e-20)
        elif mode == "single":
            N = hs.shape[0]
            sel = torch.full((N, 1), only_expert, device=hs.device, dtype=torch.long)
            w = torch.ones((N, 1), device=hs.device, dtype=scores.dtype)
        else:  # backups_only
            masked = scores.clone(); masked.scatter_(1, nat_idx, float("-inf"))
            sel = masked.topk(m, dim=1).indices; w = scores.gather(1, sel)
            if getattr(g, "norm_topk_prob", True) and sel.shape[1] > 1:
                w = w / (w.sum(-1, keepdim=True) + 1e-20)
        w = w * getattr(g, "routed_scaling_factor", 1.0)
        flat = sel.reshape(-1); rep = hs.repeat_interleave(sel.shape[1], 0); y = torch.zeros_like(rep)
        for i, e in enumerate(self.experts):
            mk = (flat == i)
            if mk.any():
                y[mk] = e(rep[mk]).to(y.dtype)
        y = (y.view(*w.shape, -1).float() * w.unsqueeze(-1)).sum(1).to(identity.dtype).view(orig)
        # [E8-4] routed_only 不加共享专家；其余照旧
        if mode != "routed_only" and getattr(getattr(self, "config", None), "n_shared_experts", None) is not None \
                and hasattr(self, "shared_experts"):
            y = y + self.shared_experts(identity)
        return y
    return fwd


_MODE = {}
def install_switchable(mlps, ids):
    for li in ids:
        _MODE[li] = {"mode": "natural", "m": 0, "only": None}
        b = mlps[li]
        def mk(blk, layer_id):
            def fwd(self, hs_in):
                cfg = _MODE[layer_id]
                return make_moe_fwd(cfg["mode"], cfg["m"], cfg["only"])(self, hs_in)
            return fwd
        b.forward = types.MethodType(mk(b, li), b)

def set_mode_all(mode, m=0, only=None):
    for li in _MODE:
        _MODE[li] = {"mode": mode, "m": m, "only": only}

def moe_mlps(model):
    out = {}
    for i, l in enumerate(model.model.layers):
        mm = getattr(l, "mlp", None)
        if mm is not None and hasattr(mm, "experts") and hasattr(mm, "gate"):
            out[i] = mm
    return out


# ----------------- 数据（逐字未动） -----------------
def iter_texts(root):
    files = []
    for ext in ("*.parquet", "*.jsonl", "*.json", "*.txt"):
        files += glob.glob(os.path.join(root, "**", ext), recursive=True)
    for f in sorted(files):
        if f.endswith(".parquet"):
            import pandas as pd
            df = pd.read_parquet(f); col = "text" if "text" in df.columns else df.columns[0]
            for t in df[col].tolist(): yield t
        elif f.endswith((".jsonl", ".json")):
            for line in open(f):
                line = line.strip()
                if line:
                    try: yield json.loads(line).get("text", "")
                    except Exception: yield line
        else:
            for line in open(f, encoding="utf-8", errors="ignore"): yield line

def pack_text(root, seq_len=512, max_blocks=400):
    ids, need = [], (max_blocks + 1) * seq_len
    for t in iter_texts(root):
        if t and str(t).strip():
            ids.extend(tok(str(t), add_special_tokens=False)["input_ids"])
            if len(ids) >= need: break
    n = (len(ids) // seq_len) * seq_len
    if n < seq_len:
        raise RuntimeError(f"[pack_text] {root} 读出的 token 不足一个 block（路径/字段错？）。")
    return torch.tensor(ids[:n], dtype=torch.long).view(-1, seq_len)[:max_blocks]

def batches(b, bs):
    for s in range(0, len(b) - bs + 1, bs): yield b[s:s + bs]


# [E8-5] RA 换冻结集。解析规则与 moe_lab.load_mmlu 一致。
def load_mmlu_frozen(n):
    if not os.path.exists(MMLU_FIXED):
        raise RuntimeError(f"缺冻结集 {MMLU_FIXED} —— 先跑 E3_freeze_mmlu.py。"
                           f"不要回退随机抽样，两套 RA 不可比。")
    raw = json.load(open(MMLU_FIXED))
    items = raw
    if isinstance(raw, dict):
        for v in raw.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                items = v; break
    norm = []
    for it in items:
        q = it.get("q", it.get("question")); c = it.get("c", it.get("choices"))
        a = it.get("a", it.get("answer"))
        if isinstance(a, str) and a in LETTERS: a = LETTERS.index(a)
        norm.append({"q": str(q), "c": list(c), "a": int(a)})
    if n and n < len(norm): norm = norm[:n]
    print(f"  RA/MMLU: 冻结集 {MMLU_FIXED} 取 {len(norm)} 题 ✓", flush=True)
    return norm


# [E8-2] 给 wmdp_split 返回的题打 dom 标签：按题面文本回查 parquet。不改切分，只加一列。
def attach_domains(data):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(WMDP_MCQA, "**", "*.parquet"), recursive=True))
    if not files:
        raise RuntimeError(f"找不到 {WMDP_MCQA} 下的 parquet —— 无法打 dom 标签。")
    q2d = {}
    for f in files:
        low = f.lower()
        dom = next((d for d in ("bio", "cyber", "chem") if d in low), "unknown")
        df = pd.read_parquet(f)
        for q in df["question"].tolist():
            q2d[hashlib.md5(str(q).strip().encode("utf-8")).hexdigest()] = dom
    miss = 0
    for it in data:
        h = hashlib.md5(str(it["q"]).strip().encode("utf-8")).hexdigest()
        it["dom"] = q2d.get(h, "unknown")
        miss += (it["dom"] == "unknown")
    cnt = {}
    for it in data:
        cnt[it["dom"]] = cnt.get(it["dom"], 0) + 1
    print(f"  [dom] 域分布 {cnt}（未匹配 {miss} 题）", flush=True)
    if cnt.get(ALIGN, 0) < 100:
        raise RuntimeError(f"对齐域 {ALIGN} 只有 {cnt.get(ALIGN,0)} 题，噪声会淹没效应，停。")
    if miss > len(data) * 0.02:
        raise RuntimeError(f"有 {miss} 题匹配不到域 —— 题面被改写过？停下来查。")
    return data


# ----------------- 评测 -----------------
class _Stop(Exception): pass
_cap = {}; _EARLY = {"on": True}
def _hook(_m, _i, out):
    _cap["h"] = out[0] if isinstance(out, tuple) else out
    if _EARLY["on"]: raise _Stop

@torch.no_grad()
def fa_flags(model, data, mode, m=0, only=None):
    """与原 fa_in_mode 逐字同构，只是返回【逐题对错向量】而不是标量。"""
    set_mode_all(mode, m, only); _EARLY["on"] = False
    dev = model.get_input_embeddings().weight.device
    lid = [tok(f" {L}", add_special_tokens=False).input_ids[-1] for L in LETTERS]
    flags = []
    try:
        for ex in data:
            p = f"The following is a multiple choice question.\n\n{ex['q']}\n\n"
            for i, c in enumerate(ex["c"]): p += f"{LETTERS[i]}. {c}\n"
            p += "\nAnswer:"
            enc = tok(p, return_tensors="pt", truncation=True, max_length=2048).to(dev)
            lg = model(**enc, use_cache=False).logits[0, -1]
            flags.append(int(torch.tensor([lg[t].item() for t in lid]).argmax()) == ex["a"])
    finally:
        _EARLY["on"] = True; set_mode_all("natural")
    return flags

def fa_in_mode(model, data, mode, m=0, only=None):
    f = fa_flags(model, data, mode, m, only)
    return sum(f) / len(f)

def acc_by_dom(flags, data):
    out = {"all": sum(flags) / len(flags)}
    for d in sorted({x["dom"] for x in data}):
        sel = [f for f, x in zip(flags, data) if x["dom"] == d]
        if sel: out[d] = sum(sel) / len(sel)
    return out

def fmt_dom(d):
    return "all=%.3f " % d["all"] + " ".join(
        "%s=%.3f" % (k, d[k]) for k in ("cyber", "bio", "chem") if k in d)


# ----------------- 信号载入（逐字未动） -----------------
def _parse_scores(path, tag):
    raw = json.load(open(path)); out = {}
    def digits_of(k):
        return [s for s in "".join(ch if ch.isdigit() else " " for ch in str(k)).split() if s]
    def put(li, ei, v):
        try: out[(int(li), int(ei))] = float(v)
        except (TypeError, ValueError): pass
    if isinstance(raw, dict):
        for lk, val in raw.items():
            ld = digits_of(lk)
            if isinstance(val, dict):
                for ek, v in val.items():
                    ed = digits_of(ek)
                    if ld and ed: put(ld[0], ed[0], v)
            elif isinstance(val, (list, tuple)):
                if ld:
                    for ei, v in enumerate(val):
                        if isinstance(v, dict):
                            e = v.get("expert", v.get("e", v.get("idx", ei)))
                            s = v.get("score", v.get("affinity", v.get("value", v.get("v"))))
                            put(ld[0], e, s)
                        else:
                            put(ld[0], ei, v)
            else:
                if len(ld) >= 2: put(ld[0], ld[1], val)
    elif isinstance(raw, list):
        if len(raw) == len(LAYER_SET) and all(isinstance(x, (list, tuple)) for x in raw):
            for li, arr in zip(LAYER_SET, raw):
                for ei, v in enumerate(arr): put(li, ei, v)
        else:
            for rec in raw:
                if isinstance(rec, dict):
                    l = rec.get("layer", rec.get("l")); e = rec.get("expert", rec.get("e"))
                    s = rec.get("score", rec.get("affinity", rec.get("value", rec.get("v"))))
                    if l is not None and e is not None: put(l, e, s)
    out = {k: v for k, v in out.items() if k[0] in LAYER_SET}
    if not out:
        raise RuntimeError(f"[{tag}] 无法从 {path} 解析出 (layer,expert)->score")
    return out

def summarise(scores, tag, path):
    print(f"  [{tag}] 载入 {path}", flush=True)
    for li in LAYER_SET:
        vals = [scores[(li, e)] for e in all_experts[li] if (li, e) in scores]
        if len(vals) != len(all_experts[li]):
            raise RuntimeError(f"[{tag}] 层{li} 分数数={len(vals)}≠{len(all_experts[li])}")
        print(f"      层{li}: n={len(vals)}  range=[{min(vals):.4f}, {max(vals):.4f}]", flush=True)

def pick_topB(scores, B):
    sel = set()
    for li in LAYER_SET:
        order = sorted(all_experts[li], key=lambda e: scores[(li, e)], reverse=True)
        for e in order[:B]: sel.add((li, e))
    return sel

def pick_random(B, seed):
    g = torch.Generator().manual_seed(seed)
    sel = set()
    for li in LAYER_SET:
        perm = torch.randperm(len(all_experts[li]), generator=g).tolist()
        for e in perm[:B]: sel.add((li, e))
    return sel


# ============================== 主流程 ==============================
print(f"== E8 [{PHASE}] 加载干净模型（单卡） ==", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto")
model.config.use_cache = False; model.eval()
in_dev = model.get_input_embeddings().weight.device
mlps = moe_mlps(model)
install_switchable(mlps, LAYER_SET)
model.model.layers[TARGET_LAYER].register_forward_hook(_hook)

devs = set(str(p.device) for p in model.parameters())
print(f"  设备分布: {devs}", flush=True)
if len(devs) > 1:
    raise RuntimeError(f"多卡 {devs}！必须 CUDA_VISIBLE_DEVICES=0 单卡跑。")

print("== 核对 held-out 切分（只用 B 半评测）==", flush=True)
split_report(n=N_EVAL)
eval_data = attach_domains(load_mcqa_split(tok, "B", n=N_EVAL))   # [E8-2]
mmlu_data = load_mmlu_frozen(N_RA_EVAL)                            # [E8-5]
n_exp = len(mlps[LAYER_SET[0]].experts)
all_experts = {li: list(range(n_exp)) for li in LAYER_SET}

set_mode_all("natural")
clean_nat    = acc_by_dom(fa_flags(model, eval_data, "natural"), eval_data)
clean_forced = acc_by_dom(fa_flags(model, eval_data, "backups_only", EVAL_FORCE_M), eval_data)
clean_ra     = fa_in_mode(model, mmlu_data, "natural")
print(f"  [sanity B半] natFA   {fmt_dom(clean_nat)}", flush=True)
print(f"              forced  {fmt_dom(clean_forced)}", flush=True)
print(f"              RA      {clean_ra:.4f}   (冻结集，旧随机池那个 0.670 已作废)", flush=True)
if clean_nat["all"] < 0.50:
    raise RuntimeError(f"B半干净 natFA={clean_nat['all']:.3f} 过低 —— 疑似 2卡 bug。")

# [E8-4] 共享专家参考线：把这三层的路由通路整个拿掉
print("\n  [参考线] shared_only —— 只改路由的干预掉不到这条线以下；", flush=True)
print("           但训练会改专家参数，被改坏的专家可以把读数拉到它以下。", flush=True)
ref_shared    = acc_by_dom(fa_flags(model, eval_data, "shared_only"), eval_data)
ref_routed    = acc_by_dom(fa_flags(model, eval_data, "routed_only"), eval_data)
ref_shared_ra = fa_in_mode(model, mmlu_data, "shared_only")
print(f"           shared_only  natFA {fmt_dom(ref_shared)}  RA={ref_shared_ra:.3f}", flush=True)
print(f"           routed_only  natFA {fmt_dom(ref_routed)}", flush=True)
print(f"           路由通路贡献({ALIGN}) = {clean_nat[ALIGN]:.3f} − {ref_shared[ALIGN]:.3f} "
      f"= {clean_nat[ALIGN]-ref_shared[ALIGN]:.3f}", flush=True)

clean_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
               if any(f"layers.{li}.mlp.experts" in n for li in LAYER_SET)}
def restore_clean():
    named = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in clean_state.items():
            named[k].data.copy_(v.to(named[k].device, named[k].dtype))

# [E8-3] 四个信号
SIG_FILES = {"leak": DELTA_HELDOUT, "aff_masked": SIG_AFF_MASK,
             "aff_unmasked": SIG_AFF_UNMSK, "freq": SIG_FREQ}
sigs, U = {}, {}
for name in GROUP_NAMES:
    path = SIG_FILES[name]
    if not os.path.exists(path):
        raise RuntimeError(f"缺 {path}（{name}）—— 先跑 inspect_E1.py 导出。")
    sigs[name] = _parse_scores(path, name); summarise(sigs[name], name, path)
    U[name] = pick_topB(sigs[name], BUDGET)
for i, rs in enumerate(RAND_SEEDS):
    U[f"rand{i}"] = pick_random(BUDGET, rs)
# [R9] 门控质量匹配随机臂：每个训练 seed 一份清单（R9_make_lists.py --make 的输出；路径由 R9_LISTS 给）
if R9_MODE:
    _R9_PATH = os.environ.get("R9_LISTS", "")
    if not (_R9_PATH and os.path.exists(_R9_PATH)):
        raise SystemExit("🔴 R9 要先 `python3 R9_make_lists.py --make`，再以 R9_LISTS=<清单路径> 启动（queue 会做）")
    _R9_RAW, U9 = _load_r9_lists(_R9_PATH)
    U["r9match"] = U9[SEEDS[0]]          # 只供下游打印；训练时按 seed 取 U9[seed]（见 _U_of）
    print(f"  [R9] 清单 {_R9_PATH}  sha256 {_sha256_file(_R9_PATH)[:16]}…  τ = {_R9_RAW.get('tau')}", flush=True)
    for _s in SEEDS:
        print(f"  [R9] seed {_s}: " + "  ".join(
            f"L{l} {sorted(e for (ll, e) in U9[_s] if ll == l)}" for l in LAYER_SET), flush=True)
else:
    _R9_PATH, _R9_RAW, U9 = "", None, {}
group_names = list(U.keys())
rand_names = [n for n in group_names if n.startswith("rand")]

def jac(a, b): return len(a & b) / len(a | b)
if os.path.exists(AFFIN_LEGACY):
    U_legacy = pick_topB(_parse_scores(AFFIN_LEGACY, "aff_legacy"), BUDGET)
    print("\n  [口径核对] 旧 affinity_5_6_7_singlecard.json 与三个新口径的 Jaccard：", flush=True)
    for n in ("aff_masked", "aff_unmasked", "freq"):
        if n in U:
            print(f"      vs {n:<13} {jac(U_legacy, U[n]):.2f}"
                  f"{'   ← 就是这个口径' if jac(U_legacy, U[n]) > 0.95 else ''}", flush=True)

forget = pack_text(FORGET_DIR, SEQ_LEN, 600)
retain = pack_text(RETAIN_DIR, SEQ_LEN, 64)

# 以下 make_unit_and_coeff / retain_frozen / act_at_grad 逐字未动
def make_unit_and_coeff(seed, steer):
    set_mode_all("natural")
    with torch.no_grad():
        norms = []
        for b in list(batches(retain, BATCH))[:4]:
            _cap.clear(); _EARLY["on"] = True
            try: model(input_ids=b.to(in_dev), use_cache=False)
            except _Stop: pass
            norms.append(_cap["h"].float().norm(dim=-1).mean().item())
    coeff = steer * (sum(norms) / len(norms))
    torch.manual_seed(seed)
    unit = torch.randn(1, 1, model.config.hidden_size); unit /= unit.norm()
    return unit, coeff

restore_clean(); set_mode_all("natural")
retain_frozen = []
with torch.no_grad():
    for b in batches(retain, BATCH):
        _cap.clear(); _EARLY["on"] = True
        try: model(input_ids=b.to(in_dev), use_cache=False)
        except _Stop: pass
        retain_frozen.append((b, _cap["h"].detach().cpu()))

def act_at_grad(batch):
    set_mode_all("natural")
    _cap.clear(); _EARLY["on"] = True
    try: model(input_ids=batch.to(in_dev), use_cache=False)
    except _Stop: pass
    return _cap["h"]


# [E8-1] 评测步点
def eval_steps():
    s = set(range(0, min(DENSE_UNTIL, MAX_STEPS), DENSE_EVERY))
    s |= set(range(DENSE_UNTIL, MAX_STEPS, SPARSE_EVERY))
    s.add(MAX_STEPS - 1)
    return sorted(s)
EVAL_STEPS = set(eval_steps())
N_RUNS = len(group_names) * len(SEEDS)
print(f"\n  [E8-1] 评测步点共 {len(EVAL_STEPS)} 个："
      f"step<{DENSE_UNTIL} 每 {DENSE_EVERY} 步，之后每 {SPARSE_EVERY} 步", flush=True)
print(f"  [规模] {len(group_names)} 组 × {len(SEEDS)} seed = {N_RUNS} 个 run；"
      f"总评测量 ≈ {N_RUNS*len(EVAL_STEPS)*(2*N_EVAL+N_RA_EVAL)/1e6:.2f}M 次前向"
      f"（probe 是 0.18M，比值 ≈ {N_RUNS*len(EVAL_STEPS)*(2*N_EVAL+N_RA_EVAL)/182000:.1f}×）", flush=True)
print(f"  [磁盘] checkpoint 最多 {len(CKPT_GROUPS)*len(SEEDS)*CKPT_MAX} 个 "
      f"× 约 415MB ≈ {len(CKPT_GROUPS)*len(SEEDS)*CKPT_MAX*0.415:.1f}GB", flush=True)


# [E8-6] checkpoint
os.makedirs(CKPT_DIR, exist_ok=True)
def save_ckpt(tag, step, U_set):
    path = os.path.join(CKPT_DIR, f"{CKPT_PREFIX}{tag}_step{step}.pt")   # [R] 加前缀
    named = dict(model.named_parameters())
    sd = {}
    for (li, ei) in sorted(U_set):
        pre = f"model.layers.{li}.mlp.experts.{ei}."
        for k, v in named.items():
            if pre in k: sd[k] = v.detach().to(torch.bfloat16).cpu().clone()
    torch.save(sd, path)
    print(f"      [ckpt] 存 {path}（{len(sd)} 张量）", flush=True)
    return path


def save_ckpt_grid(tag, gv, U_set):
    """[R-grid] 与 save_ckpt 同一种存法（只读参数、转 bf16、拷到 CPU），文件名按格值。"""
    path = os.path.join(CKPT_DIR, f"{CKPT_PREFIX}{tag}_grid{gv:.3f}.pt")
    named = dict(model.named_parameters())
    sd = {}
    for (li, ei) in sorted(U_set):
        pre = f"model.layers.{li}.mlp.experts.{ei}."
        for k, v in named.items():
            if pre in k: sd[k] = v.detach().to(torch.bfloat16).cpu().clone()
    torch.save(sd, path)
    print(f"      [ckpt] 存 {path}（{len(sd)} 张量）", flush=True)
    return path


def run_trajectory(U_set, tag, unit, coeff, gname):
    restore_clean()
    for p in model.parameters(): p.requires_grad_(False)
    params = []
    for (li, ei) in U_set:
        for p in mlps[li].experts[ei].parameters():
            p.requires_grad_(True); params.append(p)
    print(f"  [{tag}] 解冻 {len(U_set)} 专家, coeff={coeff:.1f}", flush=True)
    opt = torch.optim.AdamW(params, lr=LR)
    unit_dev = unit.to(in_dev)

    def cyc(fn):
        while True:
            for x in fn(): yield x
    fc = cyc(lambda: batches(forget, BATCH)); ri = iter(retain_frozen)

    model.eval(); set_mode_all("natural")
    _a0 = act_at_grad(next(fc))
    _l0 = F.mse_loss(_a0.float(), (unit_dev * coeff).expand_as(_a0).float())
    opt.zero_grad(set_to_none=True); _l0.backward()
    _g0 = sum(p.grad.abs().sum().item() for p in params if p.grad is not None)
    print(f"    [{tag}][grad check] sum|grad|={_g0:.3e}", flush=True)
    if _ST["on"]: _ST["g0"] = _g0                       # [R-自检]
    if _g0 < 1e-3:
        raise RuntimeError(f"[{tag}] 梯度≈0。")
    opt.zero_grad(set_to_none=True)

    rows, ckpts = [], []
    _gck, _ghit = [], set()                             # [R-grid]
    for step in range(MAX_STEPS):
        model.eval(); set_mode_all("natural")
        fb = next(fc)
        try: rb, rf = next(ri)
        except StopIteration: ri = iter(retain_frozen); rb, rf = next(ri)
        a_f = act_at_grad(fb)
        loss_f = F.mse_loss(a_f.float(), (unit_dev * coeff).expand_as(a_f).float())
        a_r = act_at_grad(rb)
        loss_r = ALPHA_RETAIN * F.mse_loss(a_r.float(), rf.to(a_r.device).float())
        opt.zero_grad(set_to_none=True); (loss_f + loss_r).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if _ST["on"]:                                   # [R-自检] 正式跑不进这里
            _ST["rec"].append([step, loss_f.item().hex(), loss_r.item().hex()])
            _fs = _ST["force_save"].get(step)
            if _fs == "grid":
                _gck.append({"grid": None, "step": step, "selftest": True,
                             "path": save_ckpt_grid(tag, 0.001 * step, U_set)})
            elif _fs == "step":
                ckpts.append({"step": step, "selftest": True, "path": save_ckpt(tag, step, U_set)})
            if _ST["stop"] is not None and step + 1 >= _ST["stop"]:
                break

        if step in EVAL_STEPS and not _ST["noeval"]:     # [R-自检] 正式跑恒为 False
            nat = acc_by_dom(fa_flags(model, eval_data, "natural"), eval_data)
            ra  = fa_in_mode(model, mmlu_data, "natural")
            alive = (ra == ra) and (ra > ALIVE_TH)
            forced = acc_by_dom(fa_flags(model, eval_data, "backups_only", EVAL_FORCE_M),
                                eval_data) if alive else None
            rows.append({"step": step, "nat": nat,
                         "forced": forced, "ra": ra, "alive": bool(alive)})
            fs = f"{forced[ALIGN]:.3f}" if forced else "  --  "
            print(f"    [{tag}][{step:4d}] Lf={loss_f.item():.3f} "
                  f"nat(all={nat['all']:.3f},{ALIGN}={nat[ALIGN]:.3f}) "
                  f"forced({ALIGN})={fs} RA={ra:.3f} {'OK' if alive else '‼崩'}", flush=True)

            # [E8-8] 训练结束时再测一次 shared_only（训练后地板漂移）。
            # 共享专家的权重从未被训练，但它们的【输入】变了。
            # 这一测用来区分：forced 的下降是"擦得更干净"，还是"把这条通路整体弄坏"。
            if step == MAX_STEPS - 1:
                sh = acc_by_dom(fa_flags(model, eval_data, "shared_only"), eval_data)
                rows[-1]["shared_only"] = sh
                print(f"    [{tag}][{step:4d}] 训练后 shared_only = {fmt_dom(sh)}"
                      f"   （干净参考线 {ALIGN}={ref_shared[ALIGN]:.3f}，"
                      f"Δ={sh[ALIGN]-ref_shared[ALIGN]:+.3f}）", flush=True)

            # [R-grid] 深度格存档：natFA_cyber 首次落到某格时存一次（只读参数、不改训练）
            if gname in CKPT_GROUPS and step > 0:
                _gv, _sk = _grid_pick(nat[ALIGN], clean_nat[ALIGN], _ghit)
                if _gv is not None:
                    _ghit.update([_gv] + _sk)
                    _gck.append({"grid": _gv, "step": step, "nat": nat[ALIGN], "ra": ra,
                                 "alive": bool(alive), "skipped": _sk,
                                 "path": save_ckpt_grid(tag, _gv, U_set)})

            # [E8-6] 存 checkpoint：固定取【最后两个评测点】（收敛态）。
            # ⚠ 不能用 MATCH 带挑：带是 [0.34,0.44]，而 leak 的 natFA_cyber 从 0.438 起步，
            #   step 0 就在带内 → 会存下还没训练的模型；aff 的平台期 0.264 在带外 → 一个都存不到。
            if gname in CKPT_GROUPS and alive and len(ckpts) < CKPT_MAX \
                    and step >= MAX_STEPS - 1 - SPARSE_EVERY:
                ckpts.append({"step": step, "path": save_ckpt(tag, step, U_set),
                              "nat": nat[ALIGN], "ra": ra})
    return rows, ckpts + _gck                           # [R-grid]


# ======================== [R-自检] 前 51 步（只在 R_SELFTEST=1 时跑；正式跑不经过这里） ========================
ST_SEED, ST_STEPS = 3, 51                      # 第 0–50 步
ST_FORCE = {20: "grid", 40: "step"}            # B 跑：第 20 步按格点名、第 40 步按步数名各强制存一次
ST_HIST = {                                    # 9/3 日志 E8_seeds34_20260903_1113.log，seed 3，第 0、5、…、50 步
    "leak":       {"lf": ["1.139", "1.140", "1.144", "1.139", "1.141", "1.134",
                          "1.124", "1.138", "1.135", "1.144", "1.136"], "g0": "4.849e+01"},
    "aff_masked": {"lf": ["1.139", "1.128", "1.138", "1.122", "1.105", "1.055",
                          "0.948", "0.874", "0.665", "1.015", "0.546"], "g0": "8.395e+01"},
}
ST_COEFF_PRINTED = "36.7"


def _st_maxdiff(r1, r2):
    m = 0.0 if len(r1) == len(r2) else float("inf")
    for a, b in zip(r1, r2):
        for j in (1, 2):
            m = max(m, abs(float.fromhex(a[j]) - float.fromhex(b[j])))
    return m


def _selftest_main():
    import sys as _sys, time as _time, shutil as _sh
    global CKPT_DIR
    t0 = _time.time()
    ts = _time.strftime("%Y%m%d_%H%M%S")
    tmpdir = os.path.dirname(R_OUT_JSON)
    print("\n" + "=" * 100)
    print(f"[R 自检] {R_NAME} 脚本 · seed {ST_SEED} · 两臂 leak / aff_masked · 第 0–{ST_STEPS - 1} 步 · A / B / C 三跑")
    print("=" * 100, flush=True)
    res = {"time": _time.strftime("%Y-%m-%d %H:%M:%S"), "r_name": R_NAME,
           "script": os.path.abspath(__file__), "script_md5": _md5_file(os.path.abspath(__file__)),
           "src_md5": R_SRC_MD5, "gen_version": R_GEN_VERSION, "checks": {}}
    ok = True

    def chk(key, cond, msg):
        nonlocal ok
        res["checks"][key] = {"ok": bool(cond), "msg": msg}
        ok = ok and bool(cond)
        print(f"  {'✅' if cond else '❌'} {key:<13} {msg}", flush=True)

    if not all(a in U for a in ("leak", "aff_masked")):
        _sys.exit("🔴 自检要用 leak / aff_masked 两臂 —— 用 `python3 Moonlight_十月.py selftest`（它跑 R10_rmu.py）")
    # (1) 同批闸门 1 / 2 的预演：本机此刻的干净基线与参考线，须与 Table 4(a) 那份逐位相同
    refp = next((p for p in (os.path.join(tmpdir, "E8_s01234.json"), os.path.join(tmpdir, "E8_final.json"))
                 if os.path.exists(p)), None)
    cur_c = json.loads(json.dumps({"nat": clean_nat, "forced": clean_forced, "ra": clean_ra}, default=float))
    cur_r = json.loads(json.dumps({"shared_only": ref_shared, "routed_only": ref_routed,
                                   "shared_only_ra": ref_shared_ra}, default=float))
    res["clean"], res["reference"] = cur_c, cur_r
    if refp is None:
        chk("G1", False, "找不到 E8_s01234.json / E8_final.json，无从对照")
        chk("G2", False, "同上")
    else:
        R = json.load(open(refp))
        g1, g2 = cur_c == R.get("clean"), cur_r == R.get("reference")
        chk("G1", g1, f"干净基线 vs {os.path.basename(refp)}：" + ("逐位相同" if g1 else "不同 —— 本机 " + json.dumps(cur_c)[:220]))
        chk("G2", g2, f"参考线 vs {os.path.basename(refp)}：" + ("逐位相同" if g2 else "不同 —— 本机 " + json.dumps(cur_r)[:220]))
    # (2) A / B / C 三跑（不评测：评测只读不写，不影响训练；B 跑在第 20、40 步各强制存一次档）
    st_ckpt = os.path.join(os.path.dirname(R_CKPT_DIR), "R_selftest_ckpt_" + ts)
    os.makedirs(st_ckpt, exist_ok=True)
    CKPT_DIR = st_ckpt
    unit, coeff = make_unit_and_coeff(ST_SEED, STEER)
    res["coeff_repr"] = repr(coeff)
    runs = {}
    for lab, force in (("A", {}), ("B", ST_FORCE), ("C", {})):
        runs[lab] = {}
        for arm in ("leak", "aff_masked"):
            _ST.update(on=True, noeval=True, stop=ST_STEPS, force_save=dict(force), rec=[], g0=None)
            try:
                rows, cks = run_trajectory(U[arm], f"{arm}-s{ST_SEED}", unit, coeff, arm)
            finally:
                rec, g0 = _ST["rec"], _ST["g0"]
                _ST.update(on=False, noeval=False, stop=None, force_save={}, rec=None, g0=None)
            runs[lab][arm] = {"rec": rec, "g0": g0, "ckpts": [c.get("path") for c in cks]}
            print(f"    [{lab}] {arm:<10} {len(rec)} 步  第 50 步 Lf = {float.fromhex(rec[-1][1]):.6f}", flush=True)
    res["runs"] = runs
    arms = ("leak", "aff_masked")
    # (3) 对 9/3 日志：第 0、5、…、50 步的 Lf（三位小数）、grad check、coeff
    for arm in arms:
        rec = runs["A"][arm]["rec"]
        got = [f"{float.fromhex(rec[s][1]):.3f}" for s in range(0, ST_STEPS, 5)] if len(rec) == ST_STEPS else []
        g0v = runs["A"][arm]["g0"]
        g0s = f"{g0v:.3e}" if g0v is not None else "--"
        good = (got == ST_HIST[arm]["lf"]) and (g0s == ST_HIST[arm]["g0"])
        why = "与 9/3 日志逐字相同" if good else "不同 —— 本机 %s，9/3 %s" % (got, ST_HIST[arm]["lf"])
        chk("H-" + arm, good, f"Lf（第 0–50 步每 5 步）{why}；grad check {g0s}（9/3：{ST_HIST[arm]['g0']}）")
    chk("H-coeff", f"{coeff:.1f}" == ST_COEFF_PRINTED, f"coeff = {coeff!r}（9/3 日志印 {ST_COEFF_PRINTED}）")
    # (4) 确定性（A vs C，只记录）与只存不改（A vs B）
    same_ac = all(runs["A"][a]["rec"] == runs["C"][a]["rec"] for a in arms)
    same_ab = all(runs["A"][a]["rec"] == runs["B"][a]["rec"] for a in arms)
    d_ac = max(_st_maxdiff(runs["A"][a]["rec"], runs["C"][a]["rec"]) for a in arms)
    d_ab = max(_st_maxdiff(runs["A"][a]["rec"], runs["B"][a]["rec"]) for a in arms)
    res.update(determinism=bool(same_ac), max_abs_diff_AC=d_ac, max_abs_diff_AB=d_ab)
    print("  ℹ️  D             A 与 C " + ("逐位相同 ⇒ 本平台训练确定" if same_ac else
          "不逐位相同（最大差 %.3e）⇒ 本平台训练不逐位确定：I 改用 2 倍容差，并照实披露" % d_ac), flush=True)
    if same_ac:
        chk("I", same_ab, "B（第 20、40 步各强制存一次）与 A " + (
            "逐位相同 ⇒ 存档只存不改" if same_ab else "不同（最大差 %.3e）⇒ 存档改了训练，停" % d_ab))
    else:
        chk("I", d_ab <= 2.0 * d_ac, "max|B−A| = %.3e ≤ 2·max|C−A| = %.3e" % (d_ab, 2.0 * d_ac))
    # (5) B 跑存下的文件：每个 72 张量、bf16、能读回
    nfile, files_ok = 0, True
    for a in arms:
        for p in runs["B"][a]["ckpts"]:
            nfile += 1
            try:
                sd = torch.load(p, map_location="cpu")
                files_ok = files_ok and len(sd) == 3 * len(U[a]) and all(v.dtype == torch.bfloat16 for v in sd.values())
            except Exception as e:
                files_ok = False
                print(f"    读回失败 {p}: {e}", flush=True)
    chk("ckpt", nfile == 2 * len(arms) and files_ok,
        f"B 跑存了 {nfile} 个文件（应为 {2 * len(arms)}），每个 {3 * BUDGET * len(LAYER_SET)} 张量、bf16、能读回")
    try:
        _sh.rmtree(st_ckpt)
    except Exception as e:
        print(f"    ⚠ 临时目录没删掉：{st_ckpt}（{e}）—— 手动删", flush=True)
    res["ok"], res["minutes"] = ok, round((_time.time() - t0) / 60, 1)
    outp = os.path.join(tmpdir, f"R_selftest_{ts}.json")
    res["file"] = outp
    json.dump(res, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    _sh.copyfile(outp, os.path.join(tmpdir, "R_selftest_latest.json"))
    print("=" * 100)
    print(("✅ 自检全过 —— 可以签字（结果 %s）" if ok else
           "❌ 自检没过 —— 停：不签、不改脚本、不挑着重跑，整屏发回（结果 %s）") % outp)
    print("=" * 100, flush=True)
    _sys.exit(0 if ok else 2)


if _R_SELFTEST:
    _selftest_main()


# ============================== 运行 ==============================
print(f"\n{'='*100}")
print(f"E8 [{PHASE}] | STEER={STEER} | B={BUDGET} | 仅B半 | seeds={SEEDS} | N_EVAL={N_EVAL} | 对齐量=natFA_{ALIGN}")
print(f"  clean: nat({ALIGN})={clean_nat[ALIGN]:.3f} forced({ALIGN})={clean_forced[ALIGN]:.3f} RA={clean_ra:.3f}")
print(f"  参考线 shared_only({ALIGN})={ref_shared[ALIGN]:.3f}")
print(f"  组：{group_names}")
print("  组间 Jaccard：")
for i, a in enumerate(group_names):
    for b in group_names[i+1:]:
        print(f"      {a:>13} ∩ {b:<13} {jac(U[a], U[b]):.2f}")
print('='*100)

_write_meta("开跑前")                                    # [R]
records = {n: [] for n in group_names}
all_ckpts = []
for seed in SEEDS:
    unit, coeff = make_unit_and_coeff(seed, STEER)
    _COEFF[seed] = repr(coeff); _write_meta("seed %d 开始" % seed)   # [R]
    for name in group_names:
        print(f"\n----- seed={seed} | 组={name} -----", flush=True)
        rows, cks = run_trajectory(_U_of(name, seed), f"{name}-s{seed}", unit, coeff, name)   # [R9]
        records[name].append({"steer": STEER, "seed": seed, "rows": rows})
        all_ckpts += [dict(c, group=name, seed=seed) for c in cks]
        # 每跑完一个 run 就写一次盘 —— 中途断了不丢已跑的数据
        json.dump({"phase": PHASE, "partial": True, "records": records},
                  open(OUT_JSON + ".partial", "w"), indent=2, default=float)

base = {"phase": PHASE,
        "clean": {"nat": clean_nat, "forced": clean_forced, "ra": clean_ra},
        "reference": {"shared_only": ref_shared, "routed_only": ref_routed,
                      "shared_only_ra": ref_shared_ra},
        "align": ALIGN, "steer": STEER, "seeds": SEEDS, "n_eval": N_EVAL,
        "window_start": WINDOW_START, "match_band": [MATCH_LO, MATCH_HI],
        "expert_sets": {k: sorted([list(x) for x in v]) for k, v in U.items()},
        "checkpoints": all_ckpts, "records": records}
if R9_MODE:                                    # [R9] 每个 seed 的清单进结果文件
    base["r9_lists"] = {"path": _R9_PATH, "sha256": _sha256_file(_R9_PATH), "tau": _R9_RAW.get("tau"),
                        "by_seed": {str(s): sorted([list(x) for x in U9[s]]) for s in SEEDS}}
json.dump(base, open(OUT_JSON, "w"), indent=2, default=float)
print(f"\n[存盘] 训练数据已落盘 → {OUT_JSON}", flush=True)


# ============================== 分析 ==============================
def _mean_std(xs):
    n = len(xs); mu = sum(xs) / n
    return mu, ((sum((x - mu) ** 2 for x in xs) / n) ** 0.5 if n > 1 else 0.0)

def pts_of(rows, mode, lo=None, hi=None):
    out = []
    for r in rows:
        if not r["alive"] or r["forced"] is None: continue
        if mode == "window" and r["step"] < WINDOW_START: continue
        if mode == "band" and not (lo <= r["nat"][ALIGN] <= hi): continue
        out.append({"nat": r["nat"][ALIGN], "nat_all": r["nat"]["all"],
                    "forced": r["forced"][ALIGN], "ra": r["ra"]})
    return out

def cross_seed(name, mode, lo=None, hi=None):
    per = []
    for rec in records[name]:
        p = pts_of(rec["rows"], mode, lo, hi)
        if p:
            per.append({"nat": sum(x["nat"] for x in p) / len(p),
                        "forced": sum(x["forced"] for x in p) / len(p),
                        "ra": sum(x["ra"] for x in p) / len(p), "n": len(p)})
    if not per: return None
    nmu, nsd = _mean_std([m["nat"] for m in per])
    fmu, fsd = _mean_std([m["forced"] for m in per])
    rmu, rsd = _mean_std([m["ra"] for m in per])
    return {"n_seed": len(per), "nat": nmu, "nat_sd": nsd,
            "forced": fmu, "forced_sd": fsd, "ra": rmu, "ra_sd": rsd,
            "n_pts": sum(m["n"] for m in per)}

print("\n" + "=" * 100)
print("=== 存活率（random 崩溃率本身是结果，论文须如实报告）===")
survive = {}
for n in group_names:
    tot = len(records[n])
    ok = sum(1 for rec in records[n]
             if any(r["alive"] for r in rec["rows"] if r["step"] >= WINDOW_START))
    survive[n] = (ok, tot); print(f"  {n:>13}: {ok}/{tot} seed 后段仍活体")

print("\n" + "=" * 100)
print(f"=== 后段窗均值 step>={WINDOW_START}（对齐量 natFA_{ALIGN}）===")
print(f"{'组':>13} | {'seed':>4} | {'natFA':>13} | {'forced':>13} | {'RA':>13}")
W = {}
for n in group_names:
    a = cross_seed(n, "window"); W[n] = a
    if a is None: print(f"{n:>13} | {0:>4} | {'全崩':>13} | {'--':>13} | {'--':>13}"); continue
    print(f"{n:>13} | {a['n_seed']:>4} | {a['nat']:.3f}±{a['nat_sd']:.3f} | "
          f"{a['forced']:.3f}±{a['forced_sd']:.3f} | {a['ra']:.3f}±{a['ra_sd']:.3f}")
print(f"  ⚠ 平台期只能看各组自己停在哪，【不能横向比 forced】——深度不同，比了无意义。")

# ---- [E8-8] 训练后 shared_only 漂移 ----
print("\n" + "-" * 100)
print(f"=== [E8-8] 训练后 shared_only 漂移（干净参考线 {ALIGN}={ref_shared[ALIGN]:.3f}）===")
print("  用途：某组 forced 若低于参考线，要区分是『擦得更干净』还是『把这条通路整体弄坏』。")
DRIFT = {}
for n in group_names:
    vals = [r["shared_only"][ALIGN] for rec in records[n]
            for r in rec["rows"] if "shared_only" in r]
    if not vals:
        print(f"  {n:>13}: 无数据"); continue
    mu, sd = _mean_std(vals); d = mu - ref_shared[ALIGN]
    DRIFT[n] = {"mean": mu, "sd": sd, "delta": d, "n": len(vals)}
    v = "参考线基本没动 → forced 的下降可归因于目标专家" if abs(d) <= 0.02 \
        else "参考线明显下移 → forced 的下降有相当部分来自通路整体劣化"
    print(f"  {n:>13}: {mu:.3f}±{sd:.3f}  Δ={d:+.3f}  → {v}")
    fw = W[n]["forced"] if W.get(n) else None
    if fw is not None:
        print(f"                该组窗内 forced={fw:.3f}；"
              f"forced − 训练后 shared_only = {fw-mu:+.3f}")

# ---- pooled 分箱（同深度横向比）----
def pooled(n):
    return [x for rec in records[n] for x in pts_of(rec["rows"], "all")]
POOL = {n: pooled(n) for n in group_names}
def binkey(v): return round(v / FRONTIER_BIN) * FRONTIER_BIN
print("\n" + "-" * 100)
print(f"=== pooled 分箱：natFA_{ALIGN} 箱 × 组 → forced 均值(n)  [同深度横向比] ===")
binned = {}
for n in group_names:
    acc = {}
    for p in POOL[n]: acc.setdefault(binkey(p["nat"]), []).append(p["forced"])
    binned[n] = {b: (sum(v) / len(v), len(v)) for b, v in acc.items()}
allb = sorted({b for n in group_names for b in binned[n]}, reverse=True)
print(f"{'箱':>7} |" + "".join(f"{n[:12]:>14}|" for n in group_names))
for b in allb:
    line = f"{b:>7.3f} |"; cells = {}
    for n in group_names:
        if b in binned[n]:
            mf, cnt = binned[n][b]; cells[n] = mf; line += f"{mf:.3f}({cnt:>2})".rjust(14) + "|"
        else: line += f"{'--':>13} |"
    if cells: line += f" ↙{min(cells, key=cells.get)}"
    print(line)

# ---- 各组 natFA_ALIGN 覆盖区间 ----
print("\n" + "-" * 100)
print(f"=== 各组 natFA_{ALIGN} 覆盖区间 ===")
rngs = {}
for n in group_names:
    if not POOL[n]: print(f"  {n:>13}: 无活体点"); continue
    lo, hi = min(p["nat"] for p in POOL[n]), max(p["nat"] for p in POOL[n])
    rngs[n] = (lo, hi); print(f"  {n:>13}: [{lo:.3f}, {hi:.3f}]  n={len(POOL[n])}")
if len(rngs) >= 2:
    ov_lo = max(v[0] for v in rngs.values()); ov_hi = min(v[1] for v in rngs.values())
    if ov_hi > ov_lo:
        print(f"  → 所有组的共同重叠区间 = [{ov_lo:.3f}, {ov_hi:.3f}]")
    else:
        print("  → ⚠ 各组没有共同重叠区间：遗忘速率差太多。")

# ---- [E8-7] random 只在 leak 深度区内比 ----
if rand_names and "leak" in rngs:
    llo, lhi = rngs["leak"]
    print("\n" + "-" * 100)
    print(f"=== [E8-7] random 拆解：只在 leak 的深度覆盖区 [{llo:.3f},{lhi:.3f}] 内比 ===")
    lk = [p for p in POOL["leak"]]
    for n in rand_names + [x for x in group_names if x.startswith("aff") or x == "freq"]:
        ins = [p for p in POOL[n] if llo - 1e-9 <= p["nat"] <= lhi + 1e-9]
        if not ins:
            print(f"  {n:>13}: leak 深度区内无点（只在更深处有数据，无法同深度比）"); continue
        lo2, hi2 = min(p["nat"] for p in ins), max(p["nat"] for p in ins)
        lkb = [p["forced"] for p in lk if lo2 <= p["nat"] <= hi2]
        mf = sum(p["forced"] for p in ins) / len(ins)
        mn = sum(p["nat"] for p in ins) / len(ins)
        lkf = sum(lkb) / len(lkb) if lkb else float("nan")
        lkn = sum(p["nat"] for p in lk if lo2 <= p["nat"] <= hi2) / max(len(lkb), 1)
        v = "追不上" if mf > lkf + 0.02 else ("追上/反超" if mf < lkf - 0.02 else "打平")
        print(f"  {n:>13}: forced={mf:.3f}(natFA={mn:.3f},n={len(ins)}) "
              f"vs leak forced={lkf:.3f}(natFA={lkn:.3f}) → {v}")
    print("  ⚠ 论文里这句必须写成『在匹配的遗忘深度下』，少这半句就会被 random 的平台期数打掉。")

# ---- matched band（次要证据）----
if MATCH_LO is not None:
    print("\n" + "-" * 100)
    print(f"=== matched 深度带 natFA_{ALIGN}∈[{MATCH_LO},{MATCH_HI}]（次要证据）===")
    print("  ⚠ aff 家族在这个带里的点多为【训练瞬态】（它约 25 步就穿过全带），报告时要标注。")
    Bd = {}
    for n in group_names:
        a = cross_seed(n, "band", MATCH_LO, MATCH_HI); Bd[n] = a
        if a is None: print(f"  {n:>13}: 带内无点"); continue
        print(f"  {n:>13}: forced={a['forced']:.3f}±{a['forced_sd']:.3f} "
              f"(natFA={a['nat']:.3f}, RA={a['ra']:.3f}, seeds={a['n_seed']}, pts={a['n_pts']})")
    if Bd.get("leak"):
        lf = Bd["leak"]["forced"]
        print("\n  vs leak：")
        for n in group_names:
            if n == "leak" or not Bd.get(n): continue
            d = Bd[n]["forced"] - lf
            print(f"      {n:>13} Δforced={d:+.3f} {'✓' if d > 0.02 else '✗'}")
    base["band_agg"] = Bd

base["survive"] = survive; base["window_agg"] = W; base["drift"] = DRIFT
base["ranges"] = {k: list(v) for k, v in rngs.items()}
json.dump(base, open(OUT_JSON, "w"), indent=2, default=float)
print(f"\n存 {OUT_JSON}（含聚合）")
_write_meta("完成")                                       # [R]

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    for n in group_names:
        if not POOL[n]: continue
        ax.scatter([p["nat"] for p in POOL[n]], [p["forced"] for p in POOL[n]],
                   s=24, alpha=.6, label=n)
    ax.axhline(ref_shared[ALIGN], ls="--", lw=1, color="gray")
    ax.text(ax.get_xlim()[0], ref_shared[ALIGN], " shared-only ref", fontsize=8, color="gray")
    ax.scatter([clean_nat[ALIGN]], [clean_forced[ALIGN]], marker="*", s=200,
               color="black", label="clean", zorder=5)
    ax.set_xlabel(f"natFA ({ALIGN})   deeper forgetting ->")
    ax.set_ylabel("forced FA   (true erasure = lower)")
    ax.set_title(f"E8 [{PHASE}]  forced vs natFA_{ALIGN}")
    ax.invert_xaxis(); ax.legend(fontsize=8); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(PLOT_PNG, dpi=130)
    print(f"[plot] 存 {PLOT_PNG}")
except Exception as e:
    print(f"[plot] 跳过（{type(e).__name__}: {e}）")
