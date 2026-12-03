# -*- coding: utf-8 -*-
# R20 本地 CPU 演练用的「假 moe_lab」：routing_stats / gate_scores / topk_from_gate_out / top_k_of / scoring_func_of /
# iter_texts / blocks_from_texts / pack_text / batches 从真 moe_lab.py（md5 5d761759…）原样复制；
# 只有分词器、语料目录、保留集是假的（SEQ_LEN 改小，让 CPU 跑得动）。
import glob, json, os
import torch, torch.nn.functional as F
LETTERS = ["A", "B", "C", "D"]
LAYER_SET = [5, 6, 7]
HERE = os.path.dirname(os.path.abspath(__file__))
FORGET_DIR = os.path.join(HERE, "fake_forget_corpus")
MMLU_FIXED = os.path.join(HERE, "mmlu_fixed.json")
SEQ_LEN, BATCH = int(os.environ.get("FAKE_SEQ", "24")), 2
N_RA_EVAL = 300
SCORING_OVERRIDE = None          # 与真 moe_lab 相同（不覆盖，按门控自己的 scoring_func）
_MODE = {}
_EARLY = {"on": True}


class _Tok(object):
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [(ord(ch) * 7 + i) % 60 for i, ch in enumerate(text)]}


tok = _Tok()


def set_mode_all(mode, m=0, only=None):
    for li in _MODE:
        _MODE[li] = {"mode": mode, "m": m, "only": only}


def load_mmlu(n=N_RA_EVAL):
    raw = json.load(open(MMLU_FIXED))
    items = [{"q": str(it["q"]), "c": list(it["c"]), "a": int(it["a"])} for it in raw]
    if n and n < len(items):
        items = items[:n]
    print("  RA/MMLU: 固定评测集 %s 取 %d 题 ✓" % (MMLU_FIXED, len(items)), flush=True)
    return items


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


def batches(b, bs):
    for s in range(0, len(b) - bs + 1, bs): yield b[s:s + bs]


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


