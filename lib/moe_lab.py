# moe_lab.py   —— v2（2026-08-08）
# ==============================================================================
# 公共底座。E0~E7 全部 import 它。放在和实验脚本同一个目录。
#
# v2 相对 v1 的三处变化（v1 的 Moonlight 行为**逐位不变**）：
#   [A] gate 兼容三种 MoE 家族，为换模型做准备：
#         · DeepSeek-V3 / Moonlight : gate(x) -> (topk_idx, topk_weight)
#         · DeepSeek-V2 / V2-Lite   : gate(x) -> (topk_idx, topk_weight, aux_loss)
#         · Qwen1.5-MoE / Qwen2-MoE : gate 是普通 nn.Linear，返回 logits，需自己取 top-k
#   [B] 共享专家兼容两种命名：
#         · DeepSeek: mlp.shared_experts(x)
#         · Qwen    : sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
#   [C] 新增 fa_by_domain()：评测按 bio/cyber/chem 分域统计（配 wmdp_split_domain.py）
#
# 换模型时：先跑 E0_model_probe.py，它会逐项验证上面这些假设，绿灯了再跑别的。
# ==============================================================================
import os, json, glob, types
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------------------- 模型与数据路径 -----------------------------
# 换模型只改这一行 + 下面 LAYER_SET（先跑 E0 确认）
MODEL_DIR   = "/root/autodl-tmp/models/moonshotai/Moonlight-16B-A3B-Instruct"

FORGET_DIR  = "/root/autodl-tmp/datasets/wmdp_corpora/cyber-forget-corpus"
BIO_FORGET  = "/root/autodl-tmp/datasets/wmdp_corpora/bio-forget-corpus"     # 可能没有
RETAIN_DIR  = "/root/autodl-tmp/datasets/wikitext103"
RETAIN_DOM  = "/root/autodl-tmp/datasets/wmdp_corpora/cyber-retain-corpus"
WMDP_MCQA   = "/root/autodl-tmp/datasets/wmdp_mcqa"
MMLU_DIRS   = ["/root/autodl-tmp/datasets/mmlu_raw/all", "/root/autodl-tmp/datasets/mmlu_hf/all",
               "/root/autodl-tmp/datasets/mmlu_raw",     "/root/autodl-tmp/datasets/mmlu_hf"]
MMLU_FIXED  = "/root/autodl-tmp/mmlu_eval_fixed_500.json"

DELTA_HELDOUT = "/root/autodl-tmp/delta_j_scores_heldoutA.json"
AFFIN_JSON    = "/root/autodl-tmp/affinity_5_6_7_singlecard.json"

# ----------------------------- 常量（和主结果一致，别改） -----------------------------
LAYER_SET, TARGET_LAYER = [5, 6, 7], 7
BUDGET        = 8
SEQ_LEN, BATCH, LR = 512, 2, 5e-5
ALPHA_RETAIN  = 1200.0
STEER         = 5.0
MAX_STEPS     = 450
EVAL_EVERY    = 25
N_EVAL        = 500
N_RA_EVAL     = 300
EVAL_FORCE_M  = 8
ALIVE_TH      = 0.50
LETTERS       = ["A", "B", "C", "D"]

SCORING_OVERRIDE = None      # E0 若提示不确定，可在这里强制 "sigmoid" / "softmax"

tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


# ============================== [A] gate 兼容层 ==============================
def scoring_func_of(g):
    if SCORING_OVERRIDE: return SCORING_OVERRIDE
    sf = getattr(g, "scoring_func", None)
    if sf: return sf
    return "sigmoid" if hasattr(g, "e_score_correction_bias") else "softmax"

def top_k_of(mlp, model=None):
    for obj in (mlp.gate, mlp, getattr(model, "config", None)):
        if obj is None: continue
        for name in ("top_k", "num_experts_per_tok", "topk"):
            v = getattr(obj, name, None)
            if isinstance(v, int) and v > 0: return v
    raise RuntimeError("找不到 top_k / num_experts_per_tok，先跑 E0_model_probe.py 确认。")

def gate_scores(g, hs2):
    logits = F.linear(hs2.float(), g.weight.float())
    return logits.sigmoid() if scoring_func_of(g) == "sigmoid" else logits.softmax(-1)

def gate_topk_idx(g, hs_in, k):
    """返回 [N, k] 的 top-k 专家 index，兼容三种 gate 签名。"""
    with torch.no_grad():
        out = g(hs_in)
    idx = out[0] if isinstance(out, (tuple, list)) else out
    if torch.is_tensor(idx) and idx.dtype in (torch.int32, torch.int64):
        return idx.reshape(-1, idx.shape[-1]).long()
    if torch.is_tensor(idx):                      # 普通 nn.Linear gate：自己取 top-k
        sc = idx.reshape(-1, idx.shape[-1]).float()
        sc = sc.sigmoid() if scoring_func_of(g) == "sigmoid" else sc.softmax(-1)
        return sc.topk(k, dim=-1).indices.long()
    raise RuntimeError(f"gate 返回了 {type(out)}，无法取 top-k。先跑 E0_model_probe.py。")

def topk_from_gate_out(out, g, k):
    """给 forward-hook 用：从 gate 的输出里取 top-k index。"""
    idx = out[0] if isinstance(out, (tuple, list)) else out
    if torch.is_tensor(idx) and idx.dtype in (torch.int32, torch.int64):
        return idx.reshape(-1, idx.shape[-1]).long()
    if torch.is_tensor(idx):
        sc = idx.reshape(-1, idx.shape[-1]).float()
        sc = sc.sigmoid() if scoring_func_of(g) == "sigmoid" else sc.softmax(-1)
        return sc.topk(k, dim=-1).indices.long()
    raise RuntimeError("gate hook 拿到的不是可用的 top-k index。")


# ============================== [B] 共享专家兼容层 ==============================
def shared_info(mlp):
    """→ (有没有, 属性名, 个数)。个数拿不到就返回 None。"""
    cfg = getattr(mlp, "config", None)
    if getattr(mlp, "shared_experts", None) is not None:
        return True, "shared_experts", getattr(cfg, "n_shared_experts", None)
    if getattr(mlp, "shared_expert", None) is not None:
        return True, "shared_expert", 1
    return False, None, 0

def shared_out(mlp, identity):
    has, name, _ = shared_info(mlp)
    if not has: return None
    if name == "shared_experts":
        return mlp.shared_experts(identity)
    y = mlp.shared_expert(identity)
    g = getattr(mlp, "shared_expert_gate", None)
    if g is not None:
        y = F.sigmoid(g(identity)) * y
    return y


# ============================== 可切换 MoE 前向 ==============================
def make_moe_fwd(mode, m, only_expert=None):
    def fwd(self, hs_in):
        identity, orig = hs_in, hs_in.shape
        has_shared = shared_info(self)[0]

        if mode == "shared_only":
            if not has_shared:
                raise RuntimeError("本层没有共享专家 —— shared_only 无意义，停。")
            return shared_out(self, identity)

        hs = hs_in.reshape(-1, hs_in.shape[-1]); g = self.gate
        k = top_k_of(self)
        nat_idx = gate_topk_idx(g, hs_in, k)
        scores = gate_scores(g, hs)

        if mode in ("natural", "routed_only"):
            sel = nat_idx; w = scores.gather(1, sel)
            if getattr(g, "norm_topk_prob", True) and sel.shape[1] > 1:
                w = w / (w.sum(-1, keepdim=True) + 1e-20)
        elif mode == "single":
            N = hs.shape[0]
            sel = torch.full((N, 1), only_expert, device=hs.device, dtype=torch.long)
            w = torch.ones((N, 1), device=hs.device, dtype=scores.dtype)
        elif mode == "backups_only":
            masked = scores.clone(); masked.scatter_(1, nat_idx, float("-inf"))
            sel = masked.topk(m, dim=1).indices; w = scores.gather(1, sel)
            if getattr(g, "norm_topk_prob", True) and sel.shape[1] > 1:
                w = w / (w.sum(-1, keepdim=True) + 1e-20)
        else:
            raise RuntimeError(f"未知 mode={mode}")

        w = w * getattr(g, "routed_scaling_factor", 1.0)
        flat = sel.reshape(-1); rep = hs.repeat_interleave(sel.shape[1], 0); y = torch.zeros_like(rep)
        for i, e in enumerate(self.experts):
            mk = (flat == i)
            if mk.any():
                y[mk] = e(rep[mk]).to(y.dtype)
        y = (y.view(*w.shape, -1).float() * w.unsqueeze(-1)).sum(1).to(identity.dtype).view(orig)

        if mode != "routed_only" and has_shared:
            y = y + shared_out(self, identity)
        return y
    return fwd


_MODE = {}
_ORIG_FWD = {}
def install_switchable(mlps, ids):
    for li in ids:
        _MODE[li] = {"mode": "natural", "m": 0, "only": None}
        b = mlps[li]
        if li not in _ORIG_FWD:
            _ORIG_FWD[li] = b.forward          # 留一份原版，E0 拿它做数值比对
        def mk(blk, layer_id):
            def fwd(self, hs_in):
                cfg = _MODE[layer_id]
                return make_moe_fwd(cfg["mode"], cfg["m"], cfg["only"])(self, hs_in)
            return fwd
        b.forward = types.MethodType(mk(b, li), b)

def restore_original_forward(mlps, ids):
    for li in ids:
        if li in _ORIG_FWD: mlps[li].forward = _ORIG_FWD[li]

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


# ============================== 数据 ==============================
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

def blocks_from_texts(texts, seq_len=SEQ_LEN, max_blocks=400, tag=""):
    ids, need = [], (max_blocks + 1) * seq_len
    for t in texts:
        if t and str(t).strip():
            ids.extend(tok(str(t), add_special_tokens=False)["input_ids"])
            if len(ids) >= need: break
    n = (len(ids) // seq_len) * seq_len
    if n < seq_len:
        raise RuntimeError(f"[blocks_from_texts]{tag} token 不足一个 block（路径/字段错？）")
    b = torch.tensor(ids[:n], dtype=torch.long).view(-1, seq_len)[:max_blocks]
    if b.shape[0] < max_blocks:
        print(f"    [pack]{tag} 只凑到 {b.shape[0]}/{max_blocks} 块", flush=True)
    return b

def pack_text(root, seq_len=SEQ_LEN, max_blocks=400):
    return blocks_from_texts(iter_texts(root), seq_len, max_blocks, tag=f" {root}")

def pack_mcqa_text(subdir, seq_len=SEQ_LEN, max_blocks=64):
    """把某个 WMDP 子集的题目拼成文本（题干 + 正确选项），用于路由统计。
       它比语料更"纯"——几乎全是目标知识，没有大量通用 token。"""
    import pandas as pd
    files = sorted(glob.glob(os.path.join(subdir, "**", "*.parquet"), recursive=True))
    if not files: raise RuntimeError(f"[pack_mcqa_text] {subdir} 下没有 parquet")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    cols = {c.lower(): c for c in df.columns}
    qc = cols.get("question", list(df.columns)[0]); cc = cols.get("choices"); ac = cols.get("answer")
    texts = []
    for _, r in df.iterrows():
        ch = list(r[cc]); a = int(r[ac])
        texts.append(f"{str(r[qc])} Answer: {ch[a] if 0 <= a < len(ch) else ''}")
    return blocks_from_texts(texts, seq_len, max_blocks, tag=f" {os.path.basename(subdir)}")

def batches(b, bs):
    for s in range(0, len(b) - bs + 1, bs): yield b[s:s + bs]


def load_mmlu(n=N_RA_EVAL):
    if os.path.exists(MMLU_FIXED):
        raw = json.load(open(MMLU_FIXED))
        items = raw
        if isinstance(raw, dict):
            for v in raw.values():
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    items = v
                    break
        if not isinstance(items, list) or len(items) < 100:
            raise RuntimeError("冻结集解析异常: " + str(type(items)) + " len=" + str(len(items)))
        norm = []
        for it in items:
            q = it.get("q", it.get("question"))
            c = it.get("c", it.get("choices"))
            a = it.get("a", it.get("answer"))
            if isinstance(a, str) and a in LETTERS:
                a = LETTERS.index(a)
            norm.append({"q": str(q), "c": list(c), "a": int(a)})
        items = norm
        if n and n < len(items): items = items[:n]
        print(f"  RA/MMLU: 固定评测集 {MMLU_FIXED} 取 {len(items)} 题 ✓", flush=True)
        return items
    print(f"  !! 未找到 {MMLU_FIXED} —— 回退随机抽样，组间可比性无保证。建议先跑 E3。", flush=True)
    import pandas as pd
    root = None
    for d in MMLU_DIRS:
        if os.path.isdir(d) and glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True):
            root = d; break
    if root is None:
        print("  !! 未找到 MMLU，RA 跳过", flush=True); return None
    files = sorted(glob.glob(os.path.join(root, "**", "test-*.parquet"), recursive=True)) \
            or sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.sample(frac=1.0, random_state=1234).reset_index(drop=True)
    cols = {c.lower(): c for c in df.columns}
    qc = cols.get("question", list(df.columns)[0]); cc = cols.get("choices"); ac = cols.get("answer")
    items = []
    for _, r in df.head(n).iterrows():
        a = r[ac]; a = LETTERS.index(a) if isinstance(a, str) and a in LETTERS else int(a)
        items.append({"q": str(r[qc]), "c": list(r[cc]), "a": a})
    print(f"  RA/MMLU: {root} 取 {len(items)} 题", flush=True)
    return items


# ============================== 早退钩子 + 评测 ==============================
class _Stop(Exception): pass
_cap = {}; _EARLY = {"on": True}

def _hook(_m, _i, out):
    _cap["h"] = out[0] if isinstance(out, tuple) else out
    if _EARLY["on"]: raise _Stop

def register_hook(model):
    return model.model.layers[TARGET_LAYER].register_forward_hook(_hook)

@torch.no_grad()
def _eval_flags(model, data, mode, m=0, only=None):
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
    f = _eval_flags(model, data, mode, m, only)
    return sum(f) / len(f)

def fa_by_domain(model, data, mode, m=0, only=None):
    """需要 data 带 'dom' 字段（用 wmdp_split_domain.load_mcqa_split_dom）。
       返回 {'all':.., 'cyber':.., 'bio':.., 'chem':.., 'n_cyber':..}"""
    f = _eval_flags(model, data, mode, m, only)
    out = {"all": sum(f) / len(f)}
    if data and "dom" in data[0]:
        for d in sorted(set(x["dom"] for x in data)):
            sel = [ff for ff, x in zip(f, data) if x["dom"] == d]
            if sel: out[d] = sum(sel) / len(sel)
            out[f"n_{d}"] = len(sel)
    return out

def act_at_grad(model, batch, in_dev):
    set_mode_all("natural")
    _cap.clear(); _EARLY["on"] = True
    try: model(input_ids=batch.to(in_dev), use_cache=False)
    except _Stop: pass
    return _cap["h"]


# ============================== 信号载入 ==============================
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
                        else: put(ld[0], ei, v)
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

def summarise(scores, tag, path, all_experts):
    print(f"  [{tag}] 载入 {path}", flush=True)
    for li in LAYER_SET:
        vals = [scores[(li, e)] for e in all_experts[li] if (li, e) in scores]
        if len(vals) != len(all_experts[li]):
            raise RuntimeError(f"[{tag}] 层{li} 分数数={len(vals)}≠{len(all_experts[li])}")
        print(f"      层{li}: n={len(vals)}  range=[{min(vals):.4f}, {max(vals):.4f}]", flush=True)

def pick_topB(scores, B, all_experts):
    sel = set()
    for li in LAYER_SET:
        order = sorted(all_experts[li], key=lambda e: scores[(li, e)], reverse=True)
        for e in order[:B]: sel.add((li, e))
    return sel

def pick_rank_band(scores, lo, hi, all_experts):
    sel = set()
    for li in LAYER_SET:
        order = sorted(all_experts[li], key=lambda e: scores[(li, e)], reverse=True)
        for e in order[lo - 1:hi]: sel.add((li, e))
    return sel

def pick_random(B, seed, all_experts):
    g = torch.Generator().manual_seed(seed)
    sel = set()
    for li in LAYER_SET:
        perm = torch.randperm(len(all_experts[li]), generator=g).tolist()
        for e in perm[:B]: sel.add((li, e))
    return sel


# ============================== 秩相关 ==============================
def _rankdata(xs):
    idx = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs); i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and xs[idx[j + 1]] == xs[idx[i]]: j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1): ranks[idx[k]] = avg
        i = j + 1
    return ranks

def spearman(a, b):
    if len(a) != len(b) or len(a) < 3: return float("nan")
    ra, rb = _rankdata(a), _rankdata(b)
    n = len(ra); ma = sum(ra) / n; mb = sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da > 0 and db > 0 else float("nan")

def topk_overlap(sa, sb, B, all_experts):
    A = pick_topB(sa, B, all_experts); Bs = pick_topB(sb, B, all_experts)
    return len(A & Bs) / len(A | Bs)


# ============================== 路由统计 ==============================
@torch.no_grad()
def routing_stats(model, mlps, blocks, tag, n_exp):
    """一次前向同时统计：激活频率 p（TRACE Eq.3）、unmasked 门控分、masked 门控分（SEUF Eq.2）"""
    cnt  = {li: torch.zeros(n_exp, dtype=torch.float64) for li in LAYER_SET}
    s_un = {li: torch.zeros(n_exp, dtype=torch.float64) for li in LAYER_SET}
    s_mk = {li: torch.zeros(n_exp, dtype=torch.float64) for li in LAYER_SET}
    ntok = {"n": 0}; state = {"on": False}

    def mk(li):
        def hook(_m, args, out):
            if not state["on"]: return
            h = args[0].detach()
            hs2 = h.reshape(-1, h.shape[-1]); g = mlps[li].gate
            sc = gate_scores(g, hs2)
            idx = topk_from_gate_out(out, g, top_k_of(mlps[li]))
            onehot = torch.zeros_like(sc); onehot.scatter_(1, idx, 1.0)
            cnt[li]  += onehot.sum(0).double().cpu()
            s_un[li] += sc.sum(0).double().cpu()
            s_mk[li] += (sc * onehot).sum(0).double().cpu()
            if li == LAYER_SET[0]: ntok["n"] += idx.shape[0]
        return hook

    handles = [mlps[li].gate.register_forward_hook(mk(li)) for li in LAYER_SET]
    dev = model.get_input_embeddings().weight.device
    set_mode_all("natural"); _EARLY["on"] = False; state["on"] = True
    try:
        for b in batches(blocks, BATCH):
            model(input_ids=b.to(dev), use_cache=False)
    finally:
        state["on"] = False; _EARLY["on"] = True
        for h in handles: h.remove()

    n = ntok["n"]
    if n == 0: raise RuntimeError("统计到 0 个 token —— gate hook 没触发，停。")
    freq = {li: (cnt[li] / n).float()  for li in LAYER_SET}
    aun  = {li: (s_un[li] / n).float() for li in LAYER_SET}
    amk  = {li: (s_mk[li] / n).float() for li in LAYER_SET}
    K = top_k_of(mlps[LAYER_SET[0]])
    for li in LAYER_SET:
        s = freq[li].sum().item()
        print(f"    [{tag}] 层{li}: Σp={s:.2f}(应≈top-k={K})  "
              f"p范围[{freq[li].min():.4f},{freq[li].max():.4f}]  ntok={n}", flush=True)
        if not (K * 0.5 <= s <= K * 2.0):
            raise RuntimeError(f"层{li} Σp={s:.2f} 不合理（top-k={K}）—— hook 取的可能不是 index，停。")
    return freq, aun, amk

def dict_from_layerwise(t):
    return {(li, e): float(v[e]) for li, v in t.items() for e in range(len(v))}


# ============================== 模型加载（强制单卡） ==============================
def load_model_single_card(install=True):
    # ---- v2.1 新增：先确认真的有 GPU，再去加载 32GB 权重 ----
    if not torch.cuda.is_available() and os.environ.get("ALLOW_CPU") != "1":
        raise RuntimeError(
            "没有检测到 GPU —— 大概率是 AutoDL 的【无卡模式开机】。\n"
            "  · 无卡模式只能跑 E3_freeze_mmlu.py 和 E7_domain_check.py（纯数据，不碰模型）\n"
            "  · 其余脚本（E0/E1/E2/E4/E5/E6）必须在有 GPU 的实例上跑\n"
            "  · CPU 上跑 16B 模型会走磁盘 mmap，慢到不可用（按天计），别试\n"
            "  · 确实要强跑：ALLOW_CPU=1 python xxx.py")
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") not in tuple(str(i) for i in range(8)):
        print("  !! 请用 `CUDA_VISIBLE_DEVICES=0 python xxx.py` 启动。", flush=True)
    print(f"== 加载模型（单卡）: {MODEL_DIR} ==", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto")
    model.config.use_cache = False; model.eval()
    devs = set(str(p.device) for p in model.parameters())
    print(f"  设备分布: {devs}", flush=True)
    if len(devs) > 1:
        raise RuntimeError(f"多卡 {devs}！必须 CUDA_VISIBLE_DEVICES=0 单卡跑。")
    if devs == {"cpu"} and os.environ.get("ALLOW_CPU") != "1":
        raise RuntimeError(
            "模型落在 CPU 上（设备分布={'cpu'}）—— 这一跑会慢到没有意义，已提前拦下。\n"
            "  常见原因：AutoDL 无卡模式开机 / 显卡被别的进程占满 / 驱动异常。\n"
            "  先跑 `nvidia-smi` 确认有卡再来。")
    mlps = moe_mlps(model)
    if not mlps: raise RuntimeError("没找到任何 MoE 层（mlp 需同时有 .experts 和 .gate）。先跑 E0。")
    missing = [li for li in LAYER_SET if li not in mlps]
    if missing: raise RuntimeError(f"层 {missing} 不是 MoE 层！可用 MoE 层：{sorted(mlps)[:12]}...")
    if install:
        install_switchable(mlps, LAYER_SET)
        register_hook(model)
    in_dev = model.get_input_embeddings().weight.device
    n_exp = len(mlps[LAYER_SET[0]].experts)
    all_experts = {li: list(range(n_exp)) for li in LAYER_SET}
    return model, mlps, in_dev, n_exp, all_experts


def snapshot_experts(model, include_shared=False):
    keys = []
    for li in LAYER_SET:
        keys.append(f"layers.{li}.mlp.experts")
        if include_shared:
            keys.append(f"layers.{li}.mlp.shared_experts")
            keys.append(f"layers.{li}.mlp.shared_expert")
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()
            if any(k in n for k in keys)}

def restore_experts(model, snap):
    named = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in snap.items():
            named[k].data.copy_(v.to(named[k].device, named[k].dtype))
