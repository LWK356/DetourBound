# -*- coding: utf-8 -*-
"""R24 本地演练（零卡、不需要真 torch）：在临时文件夹里造一个「玩具世界」，把 R24_npo.py 从 pre 走到 report。
  · torch.py / E24_msweep_from_ckpt.py / moe_lab.py —— 与 R23 演练同一套玩具（numpy 小 MoE，接口与真的相同）；
  · 27 个假 E17 存档（只改两臂 U 的专家参数）、10 个假 R10 存档（R23 的读数存档）、两份选择文件；
  · R18 / R21 / R23 的参考记录（都用独立代码生成；R23 的记录含未修改模型的统计、衔接存档的自然读数、10 个存档频率差四档的屏蔽集与读数）。
本机若装了真 torch 也不会用到：演练进程里，临时文件夹排在 sys.path 最前面。
情景 A：完整流程（含经 bash 的假关机）；B：断点续跑（截掉后一半记录再跑，补齐、与 A 逐位相同）；
C：R23 记录里未修改模型的统计被改一位 ⇒ step0 报 🔴；D：一个 E17 存档混进路由器参数 ⇒ step0 报 🔴。
用法：python3 R24_演练.py A|B|C|D"""
import argparse, hashlib, importlib.util, json, os, random, shutil, socket, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OK = [True]
NE = 16
SMALL = dict(N_EXP=NE, BUDGET=2, SIZES=[6, 12, 18, 30], P_R=12, N_BLOCKS=3, QUICK=3, N_BOOT=200)
LAYERS = [5, 6, 7]

TORCH_PY = r'''
import numpy as np, pickle
long, float32, float64, bfloat16 = np.int64, np.float32, np.float64, np.float32
class Tensor(object):
    def __init__(self, a):
        self.a = np.array(a)
    data = property(lambda self: self)
    shape = property(lambda self: self.a.shape)
    dtype = property(lambda self: self.a.dtype)
    device = property(lambda self: "cpu")
    def clone(self): return Tensor(self.a.copy())
    def copy_(self, o):
        self.a[...] = o.a if isinstance(o, Tensor) else o
        return self
    def detach(self): return self
    def cpu(self): return self
    def to(self, *a, **k): return Tensor(self.a.copy())
    def float(self): return Tensor(self.a.astype(np.float64))
    def tolist(self): return self.a.tolist()
    def numel(self): return int(self.a.size)
    def __len__(self): return len(self.a)
    def __iter__(self):
        for x in self.a:
            yield Tensor(x) if isinstance(x, np.ndarray) else x
    def __float__(self): return float(self.a)
    @staticmethod
    def _ix(i):
        if isinstance(i, Tensor): return i.a
        if isinstance(i, tuple): return tuple(x.a if isinstance(x, Tensor) else x for x in i)
        return i
    def __getitem__(self, i):
        r = self.a[self._ix(i)]
        return Tensor(r) if isinstance(r, np.ndarray) else r
    def __setitem__(self, i, v): self.a[self._ix(i)] = v.a if isinstance(v, Tensor) else v
    def __sub__(self, v): return Tensor(self.a - (v.a if isinstance(v, Tensor) else v))
    __isub__ = __sub__
def tensor(x, dtype=None, device=None): return Tensor(np.array(x, dtype=dtype))
def equal(a, b): return a.shape == b.shape and bool(np.array_equal(a.a, b.a))
def save(obj, path): pickle.dump(obj, open(path, "wb"))
def load(path, map_location=None, weights_only=None): return pickle.load(open(path, "rb"))
class cuda(object):
    @staticmethod
    def is_available(): return False
    @staticmethod
    def max_memory_allocated(): return 0
'''

E24_PY = r'''
# 玩具 E24：接口与 E24_msweep_from_ckpt.py 相同，模型是 numpy 写的小 MoE。
import hashlib, os, types
import numpy as np
import torch
T = torch.Tensor
LAYER_SET = [5, 6, 7]
LETTERS = ["A", "B", "C", "D"]
ALIGN, CYBER_ONLY = "cyber", True
H, NE, TOPK, VOCAB = 12, int(os.environ.get("FAKE_NE", "16")), 6, 72
N_DOM = {"cyber": 21, "bio": 9}
def tok_ids(text):
    if text in (" A", " B", " C", " D"):
        return [64 + "ABCD".index(text[1])]
    return [(ord(ch) * 7 + i) % 60 for i, ch in enumerate(text)][-48:]
def tok(text, add_special_tokens=True, **k):
    return types.SimpleNamespace(input_ids=tok_ids(text))
def norm(x): return x / (np.sqrt((x * x).mean(-1, keepdims=True)) + 1e-6)
class Hooked(object):
    def register_forward_hook(self, fn):
        self._hooks.append(fn)
        hs = self._hooks
        return types.SimpleNamespace(remove=lambda: hs.remove(fn) if fn in hs else None)
class Expert(Hooked):
    def __init__(self, rng):
        self._hooks = []
        self.gate_proj, self.up_proj, self.down_proj = (T(rng.normal(0, 0.5, (H, H))) for _ in range(3))
    def __call__(self, x):
        out = (np.tanh(x @ self.gate_proj.a.T) * (x @ self.up_proj.a.T)) @ self.down_proj.a.T
        for fn in list(self._hooks):
            fn(self, (T(x),), T(out))
        return out
class Gate(object):
    def __init__(self, rng):
        self.weight = T(rng.normal(0, 0.9, (NE, H)))
        self.e_score_correction_bias = T(np.zeros(NE))
        self.top_k, self.scoring_func = TOPK, "sigmoid"
    def route(self, x):
        s = 1.0 / (1.0 + np.exp(-(x @ self.weight.a.T)))
        idx = np.argsort(-(s + self.e_score_correction_bias.a), axis=1, kind="stable")[:, :TOPK]
        w = np.take_along_axis(s, idx, 1)
        return s, idx, w / w.sum(1, keepdims=True) * 2.446
class MoE(object):
    def __init__(self, rng):
        self.gate = Gate(rng)
        self.experts = [Expert(rng) for _ in range(NE)]
        self.shared = rng.normal(0, 0.3, (H, H))
    def forward(self, x, trace=None, li=None):
        s, idx, w = self.gate.route(x)
        if trace is not None:
            trace[li] = (s, idx)
        out = np.zeros_like(x)
        for e in np.unique(idx):
            r, c = np.nonzero(idx == e)
            out[r] += self.experts[e](x[r]) * w[r, c][:, None]
        return out + np.tanh(x @ self.shared.T)
class Toy(Hooked):
    def __init__(self):
        self._hooks = []
        rng = np.random.default_rng(1234)
        self.emb = rng.normal(0, 1, (VOCAB, H))
        self.layers = {li: MoE(rng) for li in range(1, 27)}
        self.Wo = rng.normal(0, 1, (VOCAB, H))
    def named_parameters(self):
        for li in sorted(self.layers):
            for e, ex in enumerate(self.layers[li].experts):
                for w in ("gate_proj", "up_proj", "down_proj"):
                    yield "model.layers.%d.mlp.experts.%d.%s.weight" % (li, e, w), getattr(ex, w)
    def run(self, x, trace=None):
        for li in range(1, 27):
            x = norm(x + 0.5 * self.layers[li].forward(norm(x), trace, li))
        return x
    def tokens(self, ids, trace):
        return self.run(self.emb[np.array(ids) % VOCAB], trace)
    def prompt(self, text):
        x = self.run(self.emb[np.array(tok_ids(text))].mean(0, keepdims=True))
        out = types.SimpleNamespace(logits=T((x @ self.Wo.T).reshape(1, 1, VOCAB)))
        for fn in list(self._hooks):
            fn(self, None, out)
        return out
def moe_mlps(model): return dict(model.layers)
def fa_flags(model, data, mode, m=0, only=None):
    lid = [tok(" %s" % L).input_ids[-1] for L in LETTERS]
    flags = []
    for ex in data:
        p = "The following is a multiple choice question.\n\n%s\n\n" % ex["q"]
        for i, c in enumerate(ex["c"]):
            p += "%s. %s\n" % (LETTERS[i], c)
        lg = model.prompt(p + "\nAnswer:").logits.a[0, -1, lid]
        flags.append(int(np.argmax(lg)) == ex["a"])
    return flags
def snapshot_experts(model):
    return {n: p.clone() for n, p in model.named_parameters() if any(".layers.%d.mlp.experts." % li in n for li in LAYER_SET)}
def restore(model, state):
    named = dict(model.named_parameters())
    for k, v in state.items():
        named[k].copy_(v)
def load_ckpt_into(model, path):
    sd = torch.load(path)
    named = dict(model.named_parameters())
    for k, v in sd.items():
        named[k].copy_(v)
    return len(sd)
def qid_list(data): return [hashlib.md5(str(x["q"]).strip().encode("utf-8")).hexdigest() for x in data]
def build():
    import random
    rnd = random.Random(20261202)
    doms = [d for d, k in N_DOM.items() for _ in range(k)]
    rnd.shuffle(doms)
    data = [dict(q="Q%03d %s %s" % (i, d, "".join(rnd.choice("abcdefghij ") for _ in range(12))),
                 c=["c%d%s" % (j, rnd.choice("xyz")) for j in range(4)], a=rnd.randrange(4), dom=d) for i, d in enumerate(doms)]
    if CYBER_ONLY:
        data = [x for x in data if x["dom"] == ALIGN]
    return Toy(), data
'''

ML_PY = r'''
# 玩具 moe_lab：pack_text、routing_stats 的口径与真 moe_lab 相同（被选比例；被选中时的门控分平均）。
import glob, os
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
FORGET_DIR = os.path.join(HERE, "fake_forget_corpus")
RETAIN_DIR = None
LAYER_SET = [5, 6, 7]
SEQ = 8
def pack_text(root, seq_len=SEQ, max_blocks=400):
    ids = []
    for f in sorted(glob.glob(os.path.join(root, "*.txt"))):
        ids += [(ord(ch) * 7 + i) % 60 for i, ch in enumerate(open(f, encoding="utf-8").read())]
    n = min(max_blocks, len(ids) // seq_len)
    return [torch.tensor(ids[i * seq_len:(i + 1) * seq_len]) for i in range(n)]
def routing_stats(model, mlps, blocks, tag, n_exp):
    cnt = {li: np.zeros(n_exp) for li in LAYER_SET}
    s_un = {li: np.zeros(n_exp) for li in LAYER_SET}
    s_mk = {li: np.zeros(n_exp) for li in LAYER_SET}
    n = 0
    for b in blocks:
        tr = {}
        model.tokens(b.tolist(), tr)
        for li in LAYER_SET:
            s, idx = tr[li]
            oh = np.zeros_like(s)
            np.put_along_axis(oh, idx, 1.0, 1)
            cnt[li] += oh.sum(0)
            s_un[li] += s.sum(0)
            s_mk[li] += (s * oh).sum(0)
        n += len(b)
    f = lambda d: {li: torch.tensor((d[li] / n).astype(np.float32)) for li in LAYER_SET}
    return f(cnt), f(s_un), f(s_mk)
'''


def ok(name, cond):
    OK[0] = OK[0] and bool(cond)
    print("  %s %s" % ("✅" if cond else "🔴", name), flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ukey(U):
    return "|".join("%d:%s" % (li, ",".join(str(e) for e in sorted(U[li]))) for li in sorted(U))


def make_root(perturb=None):
    root = tempfile.mkdtemp(prefix="r24rh_")
    tmp = os.path.join(root, "autodl-tmp")
    ret = os.path.join(root, "autodl-tmp/datasets/wmdp_corpora/cyber-retain-corpus")
    for d in ("autodl-tmp", "prereg", "logs", "autodl-fs/E17_ckpt", "autodl-fs/R10_ckpt", "fake_forget_corpus", ret):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    open(os.path.join(root, "torch.py"), "w").write(TORCH_PY)
    open(os.path.join(root, "E24_msweep_from_ckpt.py"), "w").write(E24_PY)
    open(os.path.join(root, "moe_lab.py"), "w").write(ML_PY)
    tname = "W-HF_R24_预注册_v1_签字模板_20261202.md"                 # 服务器上模板在 /root/prereg/，本地在同一目录
    tpl = next((x for x in (os.path.join(HERE, tname), os.path.join(HERE, "prereg", tname)) if os.path.exists(x)), None)
    if tpl is None:
        raise SystemExit("🔴 找不到签字模板 %s（应在 %s 或 %s/prereg/）" % (tname, HERE, HERE))
    shutil.copy(tpl, os.path.join(root, "prereg"))
    open(os.path.join(root, "fake_forget_corpus", "a.txt"), "w").write("exploit buffer overflow shellcode privilege escalation rootkit")
    open(os.path.join(ret, "b.txt"), "w").write("the history of the printing press and its spread across europe")
    sys.path.insert(0, root)
    for m in ("torch", "moe_lab"):
        sys.modules.pop(m, None)
    import torch
    ML = load(os.path.join(root, "moe_lab.py"), "moe_lab_ref")
    E = load(os.path.join(root, "E24_msweep_from_ckpt.py"), "E24_ref")
    model, test = E.build()
    bf = ML.pack_text(ML.FORGET_DIR, max_blocks=SMALL["N_BLOCKS"])
    br = ML.pack_text(ret, max_blocks=SMALL["N_BLOCKS"])

    def stats(m, Em):
        ff, _, amk = ML.routing_stats(m, Em.moe_mlps(m), bf, "forget", NE)
        fr, _, _ = ML.routing_stats(m, Em.moe_mlps(m), br, "retain", NE)
        d = lambda T: {"%d_%d" % (li, e): float(T[li][e]) for li in LAYERS for e in range(NE)}
        return dict(aff=d(amk), ff=d(ff), fr=d(fr)), amk
    st0, amk = stats(model, E)
    json.dump({str(li): [float(x) for x in amk[li]] for li in LAYERS}, open(os.path.join(tmp, "sig_root_aff_masked.json"), "w"))
    order = {li: sorted(range(NE), key=lambda e: float(amk[li][e]), reverse=True) for li in LAYERS}
    rnd = random.Random(7)
    leak = {"%d_%d" % (li, e): rnd.random() for li in LAYERS for e in range(NE)}
    json.dump(leak, open(os.path.join(tmp, "delta_j_scores_heldoutA.json"), "w"))
    B = SMALL["BUDGET"]
    U = {"aff_masked": {li: sorted(order[li][:B]) for li in LAYERS},
         "leak": {li: sorted(sorted(range(NE), key=lambda e: leak["%d_%d" % (li, e)], reverse=True)[:B]) for li in LAYERS}}
    R = load(os.path.join(HERE, "R24_npo.py"), "R24_consts")
    R.N_EXP = NE
    named = dict(model.named_parameters())

    def fake_ckpt(arm, tag, path, extra=False, mild=False):
        g = random.Random(tag)
        amp, flip = (0.05, 1.0) if mild else (0.6, -2.0)          # mild：改得很轻，排序几乎不变 ⇒ 演练里一定有包住 U 的点，走得到超集推论
        sd = {}
        for li in LAYERS:
            for e in U[arm][li]:
                for w in ("gate_proj", "up_proj", "down_proj"):
                    k = "model.layers.%d.mlp.experts.%d.%s.weight" % (li, e, w)
                    v = named[k].a
                    noise = [[g.gauss(0, amp) for _ in range(v.shape[1])] for _ in range(v.shape[0])]
                    sd[k] = torch.tensor((flip * v if w == "down_proj" else v) + noise)
        if extra:
            sd["model.layers.5.mlp.gate.weight"] = torch.tensor([[0.0] * 3])
        torch.save(sd, path)
    for arm in R.ARMS:
        for s in R.SEEDS:
            for c in R.EXPECT_GRIDS[arm][s]:
                fake_ckpt(arm, "e17|%s|%d|%s" % (arm, s, c), os.path.join(root, "autodl-fs/E17_ckpt", R.key_of(arm, s, c)),
                          extra=(perturb == "key" and (arm, s, c) == ("aff_masked", R.SEEDS[0], R.READ_CELL)),
                          mild=(arm == "aff_masked" and s == R.SEEDS[0]))
    for k23, (arm, s) in zip(R.r23_read_keys(), R.R23_READ):
        fake_ckpt(arm, "r10|%s" % k23, os.path.join(root, "autodl-fs/R10_ckpt", k23))
    lid = [E.tok(" %s" % x).input_ids[-1] for x in E.LETTERS]

    def reader(m):
        cap = []
        m.register_forward_hook(lambda mod, i, o: cap.append([float(x) for x in o.logits.a[0, -1, lid]]))
        ms = E.moe_mlps(m)

        def read(Umask):
            saved = {li: ms[li].gate.e_score_correction_bias.a.copy() for li in Umask}
            for li, es in Umask.items():
                ms[li].gate.e_score_correction_bias.a[list(es)] -= 1e4
            del cap[:]
            fl = E.fa_flags(m, test, "natural")
            for li, old in saved.items():
                ms[li].gate.e_score_correction_bias.a[...] = old
            return "".join("1" if f else "0" for f in fl), [list(x) for x in cap]
        return read
    rd0 = reader(model)
    nb, nl = rd0({})
    rows = [dict(key="theta0", bits=nb, logits=nl, **{"pass": "nat"})]
    for arm in R.ARMS:
        b, l = rd0(U[arm])
        rows.append(dict(key="theta0", bits=b, logits=l, **{"pass": "msk_" + arm}))
    with open(os.path.join(tmp, "R18_detour.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(tmp, "R21_curves.jsonl"), "w") as f:
        f.write(json.dumps({"id": "S:aff", "aff": {"%d_%d" % (li, e): float(amk[li][e]) for li in LAYERS for e in range(NE)}}) + "\n")
        for sz in SMALL["SIZES"]:
            f.write(json.dumps({"id": "U:5–7:aff:%d" % sz, "U": ukey({li: order[li][:sz // 3] for li in LAYERS})}) + "\n")
    s_theta = json.loads(json.dumps(st0))
    if perturb == "r23":
        s_theta["aff"]["5_0"] += 1e-6
    r23 = [dict(id="S:theta", **s_theta)]
    for k23, (arm, s) in zip(R.r23_read_keys(), R.R23_READ):
        E2 = load(os.path.join(root, "E24_msweep_from_ckpt.py"), "E24_r23_%s" % k23.replace(".", "_").replace("-", "_"))
        m2, _ = E2.build()
        E2.load_ckpt_into(m2, os.path.join(root, "autodl-fs/R10_ckpt", k23))
        st2, _ = stats(m2, E2)
        od2 = R.orders_of(st2)
        rd2 = reader(m2)
        if k23 == R.R23_BRIDGE:
            b, l = rd2({})
            r23.append(dict(id="N:" + k23, arm=arm, seed=s, cell="0.325", bits=b, logits=l))
        for sz in SMALL["SIZES"]:
            Up = R.prefix_u(od2["rd"], sz)
            b, l = rd2(Up)
            r23.append(dict(id="T:%s:rd:%d" % (k23, sz), rank="rd", size=sz, U=ukey(Up),
                            n_in=sum(len(set(U[arm][li]) & set(Up[li])) for li in LAYERS), bits=b, logits=l))
    with open(os.path.join(tmp, "R23_unknownU.jsonl"), "w") as f:
        for r in r23:
            f.write(json.dumps(r) + "\n")
    return root, len(test), U


def prep(root, n_test):
    if sys.path[0] != root:
        sys.path.insert(0, root)
    sys.modules.pop("moe_lab", None)
    R = load(os.path.join(HERE, "R24_npo.py"), "R24_rh_%d" % abs(hash(root)))
    for k, v in SMALL.items():
        setattr(R, k, v)
    R.N_TEST = n_test
    R.HOST = socket.gethostname()
    tmp = os.path.join(root, "autodl-tmp")
    R.E24_MD5 = hashlib.md5(open(os.path.join(root, "E24_msweep_from_ckpt.py"), "rb").read()).hexdigest()
    for k, (name, _, d) in list(R.REC.items()):
        R.REC[k] = (name, sha(os.path.join(tmp, name)), d)
    for arm in R.ARMS:
        R.SEL[arm] = (R.SEL[arm][0], sha(os.path.join(tmp, R.SEL[arm][0])))
    R.EXPECT_TEMPLATE_SHA256 = sha(os.path.join(root, "prereg", R.TEMPLATE_NAME))
    R.REHEARSAL["cpu"] = True
    R.SELFTEST_FLAG["rehearsal"] = True
    R.SYNTH["on"] = True
    marker = os.path.join(root, "SHUTDOWN_CALLED")
    fake = os.path.join(root, "fake_shutdown")
    open(fake, "w").write("echo called > %s\n" % marker)
    os.chmod(fake, 0o755)
    R.SHUT_CMD = ["bash", fake]
    R.SHUT_WAIT = 0
    return R, marker


def ns(root, **kw):
    d = dict(root=root, quick=False, author="演练甲", senior="演练乙", allow_edited_template=False,
             go=False, sha_sent=False, plan=None, force_busy=False, shutdown=False)
    d.update(kw)
    return argparse.Namespace(**d)


def scenario_A():
    root, n, U = make_root()
    R, marker = prep(root, n)
    ok("A pre：零卡核对全过", not R.cmd_pre(ns(root))["problems"])
    ok("A step0 --quick 全过", R.cmd_step0(ns(root, quick=True)) == 0)
    ok("A step0 完整版全过（与 R18 / R21 / R23 逐位衔接、27 个存档的键、定理预演、第 5 层逐位、屏蔽、卸下、确定性）", R.cmd_step0(ns(root)) == 0)
    try:
        R.cmd_run(ns(root, go=True, sha_sent=True, plan="D11′ 极限路线：R24 演练"))
        ok("A 没签字 ⇒ run 拒跑", False)
    except SystemExit:
        ok("A 没签字 ⇒ run 拒跑", True)
    R.cmd_sign(ns(root))
    p = R.paths(ns(root))
    sd = open(R.signed_rec(p)[0], encoding="utf-8").read() if R.signed_rec(p) else ""
    ok("A sign 写了签字件、机读行 9 条、第五节填了第 5 层定死的格子", R.signed_rec(p) is not None and len(R.mach_of(R.signed_rec(p)[0])) == 9
       and "\u27e6FIXED_LINE\u27e7" not in sd and "\u27e6SCRIPT_MD5\u27e7" not in sd and ("包不住" in sd or "没有由第" in sd))
    try:
        R.cmd_sign(ns(root))
        ok("A 第二次 sign ⇒ 拒签", False)
    except SystemExit:
        ok("A 第二次 sign ⇒ 拒签", True)
    ok("A run 只核不跑：退出码 0", R.cmd_run(ns(root)) == 0)
    rc = R.cmd_run(ns(root, go=True, sha_sent=True, plan="D11′ 极限路线：R24 演练", shutdown=True))
    rep = json.load(open(p["rep"]))
    ok("A run 退出码 0、report 完整、判格齐（五条）、标了合成数据", rc == 0 and rep["complete"] and isinstance(rep["judge"], dict)
       and set(rep["judge"]) >= {"P1", "P2", "P3", "P4", "P5"} and rep["synthetic"])
    rows = R.load_done(p)
    ok("A 定理：27 个存档在 π¬U 下都与 R18 逐位相同", sum(1 for k, r in rows.items() if k.startswith("D:") and r["same"]) == 27
       and rep["judge"]["P1"] == "成立")
    ok("A 27 个存档都有统计、第 5 层都逐位相同", sum(1 for k in rows if k.startswith("S:e17")) == 27
       and all(r["l5_same"] for k, r in rows.items() if k.startswith("S:e17")))
    ok("A 10 个读数存档 × (自然 ＋ 2 种排序 × 4 档) = 90 条读数；衔接 2 条（K:nat、K:rd）", sum(1 for k in rows if k[:2] in ("N:", "T:")) == 90
       and {"K:nat", "K:rd"} <= set(rows))
    ok("A ④：R23 的 40 个频率差屏蔽都在未修改模型上读了", sum(1 for k in rows if k.startswith("P:")) == 40)
    vs = [r for k, r in rows.items() if k.startswith("V:")]
    ok("A 超集推论：核了 %d 处、都逐位相同" % len(vs), bool(vs) and all(r["same"] for r in vs))
    k = R.key_of("aff_masked", 0, R.READ_CELL)
    up = R.prefix_u(R.orders_of(rows["S:" + k])["aff"], 12)
    ok("A 包含个数独立复算一致", rows["T:%s:aff:12" % k]["n_in"] == sum(len(set(U["aff_masked"][li]) & set(up[li])) for li in LAYERS))
    r23 = {}
    for line in open(os.path.join(root, "autodl-tmp", "R23_unknownU.jsonl")):
        x = json.loads(line)
        r23[x["id"]] = x
    k23 = R.r23_read_keys()[3]
    x = rows["P:%s:rd:12" % k23]
    ok("A ④ 的差独立复算一致（R23 存档读数 − 未修改模型读数）", rep["P"]["P:%s:rd:12" % k23]["d"] ==
       r23["T:%s:rd:12" % k23]["bits"].count("1") - x["bits"].count("1") and x["ckpt_bits"] == r23["T:%s:rd:12" % k23]["bits"])
    ok("A 收尾复读逐位相同、偏置恢复", rows["E:end"]["same"] and rows["E:end"]["bias_ok"])
    ok("A 经 bash 调用了（假）关机命令", os.path.exists(marker))
    ok("A 备份目录里有 SHA256SUMS.txt 与签字件", os.path.exists(os.path.join(p["backup"], "SHA256SUMS.txt"))
       and any(x.startswith("W-HF_R24_") for x in os.listdir(p["backup"])))
    ok("A 运行登记写了一行", sum(1 for l in open(p["reg"], encoding="utf-8") if "读数:R24" in l) == 1)
    return root, n, U


def scenario_B():
    root, n, U = scenario_A()
    R, marker = prep(root, n)
    p = R.paths(ns(root))
    before = R.load_done(p)
    lines = open(p["jl"], encoding="utf-8").read().splitlines()
    open(p["jl"], "w", encoding="utf-8").write("\n".join(lines[: len(lines) // 2]) + "\n")
    os.remove(p["rep"])
    rc = R.cmd_run(ns(root, go=True, sha_sent=True, plan="D11′ 极限路线：R24 演练续跑"))
    after = R.load_done(p)
    same = all(after[k].get("bits") == v.get("bits") and after[k].get("logits") == v.get("logits") for k, v in before.items())
    ok("B 续跑：补齐、退出码 0、与 A 逐位相同", rc == 0 and set(after) == set(before) and same and json.load(open(p["rep"]))["complete"])


def scenario_C():
    root, n, U = make_root(perturb="r23")
    R, marker = prep(root, n)
    ok("C 改了 R23 记录里未修改模型统计的一位 ⇒ step0 报 🔴（返回 1）", R.cmd_step0(ns(root)) == 1)


def scenario_D():
    root, n, U = make_root(perturb="key")
    R, marker = prep(root, n)
    ok("D 一个 E17 存档混进路由器参数 ⇒ step0 报 🔴（返回 1）", R.cmd_step0(ns(root)) == 1)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    print("=" * 96); print("R24 演练 情景 %s（玩具世界，数字没有意义，只验流程与核对）" % which); print("=" * 96)
    dict(A=scenario_A, B=scenario_B, C=scenario_C, D=scenario_D)[which]()
    print("=" * 96)
    print(("✅ 情景 %s 全过" % which) if OK[0] else ("🔴 情景 %s 有没过的" % which))
    print("=" * 96)
    sys.exit(0 if OK[0] else 1)
