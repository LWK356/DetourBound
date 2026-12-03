# -*- coding: utf-8 -*-
# R20 本地 CPU 演练用的「假 E24」（由 R19 演练版改出：专家数可调 FAKE_NE；加 A 半与 load_mcqa_split / attach_domains）：27 层、第 1–26 层是带共享专家的 MoE；B 半含 cyber / bio / chem 三个域；
# build() 与真 E24 一样认 CYBER_ONLY。接口与 E24_msweep_from_ckpt.py 相同；
# make_moe_fwd / install_switchable / set_mode_all / moe_mlps / fa_flags / acc_by_dom / snapshot_experts / restore /
# load_ckpt_into / qid_list 从真 E24 原样复制；只有模型与题是假的（小模型、537 道假题）。
import hashlib, os, types
import torch, torch.nn as nn, torch.nn.functional as F

LAYER_SET = [5, 6, 7]
LETTERS = ["A", "B", "C", "D"]
ALIGN = "cyber"
CYBER_ONLY = True
VOCAB, H, INTER, NE, TOPK, NLAYERS = 72, 16, 8, int(os.environ.get("FAKE_NE", "64")), 6, 27
N_DOM = {"cyber": int(os.environ.get("FAKE_CYBER", "21")), "bio": int(os.environ.get("FAKE_BIO", "14")), "chem": int(os.environ.get("FAKE_CHEM", "5"))}


class _Enc(dict):
    def to(self, dev):
        return _Enc({k: v.to(dev) for k, v in self.items()})


class _Tok(object):
    pad_token = "<pad>"
    eos_token = "<eos>"

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None, add_special_tokens=True):
        if text in (" A", " B", " C", " D"):
            ids = [64 + "ABCD".index(text[1])]
        else:
            ids = [(ord(ch) * 7 + i) % 60 for i, ch in enumerate(text)][-48:]
        if return_tensors == "pt":
            return _Enc(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long))
        return types.SimpleNamespace(input_ids=ids)


tok = _Tok()


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(NE, H) * 0.5)
        self.e_score_correction_bias = nn.Parameter(torch.zeros(NE), requires_grad=False)
        self.scoring_func, self.norm_topk_prob, self.routed_scaling_factor, self.top_k = "sigmoid", True, 2.446, TOPK

    def forward(self, hs_in):
        hs = hs_in.reshape(-1, hs_in.shape[-1])
        scores = F.linear(hs.float(), self.weight.float()).sigmoid()
        choice = scores + self.e_score_correction_bias.float()
        idx = choice.topk(self.top_k, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * self.routed_scaling_factor
        return idx, w


class MLP(nn.Module):
    def __init__(self, inter=INTER):
        super().__init__()
        self.gate_proj = nn.Linear(H, inter, bias=False)
        self.up_proj = nn.Linear(H, inter, bias=False)
        self.down_proj = nn.Linear(inter, H, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(n_shared_experts=2)
        self.gate = Gate()
        self.experts = nn.ModuleList([MLP() for _ in range(NE)])
        self.shared_experts = MLP(2 * INTER)

    def forward(self, hs_in):                       # 「原生」前向：与 E24 自然模式数学上相同（只给非切换层用）
        identity, orig = hs_in, hs_in.shape
        hs = hs_in.reshape(-1, hs_in.shape[-1])
        idx, w = self.gate(hs_in)
        out = torch.zeros(hs.shape[0], H, dtype=torch.float32)
        for j in range(idx.shape[1]):
            for e in idx[:, j].unique().tolist():
                mk = idx[:, j] == e
                out[mk] += self.experts[e](hs[mk]).float() * w[mk, j:j + 1]
        return (out.to(identity.dtype).view(orig) + self.shared_experts(identity))


class Layer(nn.Module):
    def __init__(self, moe):
        super().__init__()
        self.mix = nn.Linear(H, H, bias=False)
        self.mlp = MoE() if moe else MLP(2 * INTER)

    def forward(self, x):                           # 27 层不加归一化会溢出成 NaN：演练版加 RMS 归一化（只为数值稳定）
        h = x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)
        x = x + 0.5 * torch.tanh(self.mix(h)).cumsum(1) / torch.arange(1, x.shape[1] + 1, dtype=x.dtype).view(1, -1, 1)
        h = x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)
        return x + 0.5 * self.mlp(h)


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, H)
        self.layers = nn.ModuleList([Layer(moe=(i >= 1)) for i in range(NLAYERS)])


class FakeLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Inner()
        self.lm_head = nn.Linear(H, VOCAB, bias=False)
        self.config = types.SimpleNamespace(use_cache=False, hidden_size=H)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(self, input_ids=None, attention_mask=None, use_cache=False):
        x = self.model.embed_tokens(input_ids)
        for l in self.model.layers:
            x = l(x)
        x = x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)
        return types.SimpleNamespace(logits=self.lm_head(x).float())


# ============================== 以下从真 E24 原样复制 ==============================
def make_moe_fwd(mode, m, only_expert=None):
    def fwd(self, hs_in):
        identity, orig = hs_in, hs_in.shape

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
        if mode in ("natural", "routed_only"):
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

class _Stop(Exception): pass
_cap = {}; _EARLY = {"on": True}

@torch.no_grad()
def fa_flags(model, data, mode, m=0, only=None):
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

def acc_by_dom(flags, data):
    out = {"all": sum(flags) / len(flags)}
    for d in sorted({x["dom"] for x in data}):
        sel = [f for f, x in zip(flags, data) if x["dom"] == d]
        if sel: out[d] = sum(sel) / len(sel)
    return out

def snapshot_experts(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()
            if any(f"layers.{li}.mlp.experts" in n for li in LAYER_SET)}

def restore(model, state):
    named = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in state.items():
            named[k].data.copy_(v.to(named[k].device, named[k].dtype))

def load_ckpt_into(model, path):
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(path, map_location="cpu")
    named = dict(model.named_parameters())
    bad = [k for k in sd if k not in named]
    if bad:
        raise RuntimeError(f"ckpt 有 {len(bad)} 个键对不上模型，例如 {bad[:3]}")
    with torch.no_grad():
        for k, v in sd.items():
            named[k].data.copy_(v.to(named[k].device, named[k].dtype))
    return len(sd)

def qid_list(data):
    return [hashlib.md5(str(x["q"]).strip().encode("utf-8")).hexdigest() for x in data]
# ============================== 原样复制 结束 ==============================


def make_model():
    torch.manual_seed(1234)
    m = FakeLM()                                   # 演练用 float32（CPU 上 bf16 太慢）；真模型是 bf16，读法相同
    m.eval()
    return m


def _make(half, n_dom, seed):
    import random
    rnd = random.Random(seed)
    doms = [d for d, k in n_dom.items() for _ in range(k)]
    rnd.shuffle(doms)
    out = []
    for i, d in enumerate(doms):
        q = "%s%03d %s %s" % (half, i, d, "".join(rnd.choice("abcdefghij ") for _ in range(10)))
        out.append(dict(q=q, c=["c%d%s" % (j, rnd.choice("xyz")) for j in range(4)], a=rnd.randrange(4), dom=d))
    return out


def make_data():
    return _make("Q", N_DOM, 20261118)


def load_mcqa_split(tok_, half, n=1000):
    if half == "B":
        return make_data()[:n]
    nA = {"cyber": int(os.environ.get("FAKE_A_CYBER", "10")), "bio": 5, "chem": 3}
    return _make("A", nA, 20261119)[:n]


def attach_domains(data):
    return data


def build():
    model = make_model()
    mlps = moe_mlps(model)
    install_switchable(mlps, LAYER_SET)
    data = make_data()
    if CYBER_ONLY:
        data = [x for x in data if x["dom"] == ALIGN]
    return model, data
