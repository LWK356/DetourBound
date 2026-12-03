# -*- coding: utf-8 -*-
"""R25 本地 CPU 演练：不碰真模型、不碰 /root 下任何文件，纯 Python，不需要 torch、不需要卡。

在 /tmp 下造一个玩具世界：
  · 假引擎：确定性的伪随机读数（537 题、保留集 300 题，每题四个 logit）与路由统计（每层 64 个专家）；
  · 假 R20 / R23 记录：由同一个假引擎、照 R20 / R23 的记录格式独立写出（R25_rd.py 的读核代码一行不用）；
  · 假选择文件、假语料目录、假保留集、假 E24 / moe_lab / R20_bounds（只为核 md5）、没有 #! 的假关机脚本；
然后把 R25_rd.py 从 pre 走到 report。出表每行标「［合成数据］」，数字没有意义。

情景 A：完整流程（step0 --quick、step0、签字、只核不跑、开跑 --shutdown、出表、备份、假关机）；
情景 B：跑完后截掉一半记录续跑，出表与 A 逐项相同；
情景 C：R20 的自然读数记录被改一个 logit ⇒ step0 报 🔴 并停；
情景 D：签字前模板被改 ⇒ pre 报 🔴、sign 拒签、run 拒跑。
用法：python3 R25_演练.py A|B|C|D        （R25_rd.py 与签字模板放在同一目录，或模板在 /root/prereg/）
"""
import argparse, hashlib, importlib.util, json, os, re, shutil, socket, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OK = [True]


def ok(name, cond):
    OK[0] = OK[0] and bool(cond)
    print("  %s %s" % ("✅" if cond else "🔴", name), flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def load_r25():
    spec = importlib.util.spec_from_file_location("R25_rd", os.path.join(HERE, "R25_rd.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = load_r25()
TPL_SRC = next((c for c in (os.path.join(HERE, R.TEMPLATE_NAME), os.path.join("/root/prereg", R.TEMPLATE_NAME)) if os.path.exists(c)), None)


def h(*args):
    return int(hashlib.sha256(repr(args).encode("utf-8")).hexdigest()[:12], 16) / float(16 ** 12)


class FakeEngine(object):
    """与 RealEngine 同一套接口；读数、统计都是参数的确定性函数。"""

    def __init__(self, quick=False):
        self.nt = R.QUICK if quick else R.N_TEST
        self.nr = R.QUICK if quick else R.N_RA
        self.n = 0

    def _items(self, which):
        return self.nt if which == "test" else self.nr

    def read(self, which, mode="natural", active=None, mask=None, keep_logits=True):
        key = (which, mode, tuple(active) if active else None, R.ukey(mask) if mask else None)
        bits, lgs = [], []
        for i in range(self._items(which)):
            base = [round(h("nat", which, i, j) * 20, 3) for j in range(4)]
            if key[1:] != ("natural", None, None):
                base = [round(x + (h(key, i, j) - 0.5) * 6, 3) for j, x in enumerate(base)]
            ans = int(h("ans", which, i) * 4)
            pred = max(range(4), key=lambda j: (base[j], -j))
            bits.append("1" if pred == ans else "0")
            lgs.append(base)
        if mask:
            self.n += 1
        r = dict(bits="".join(bits), zero=[])
        if keep_logits:
            r["logits"] = lgs
        return r

    def forget_signals(self, layers):
        return {"pf": {"%d_%d" % (li, e): h("pf", li, e) for li in layers for e in range(R.N_EXP)},
                "aff_unmasked": {"%d_%d" % (li, e): h("aun", li, e) for li in layers for e in range(R.N_EXP)},
                "aff_masked": {"%d_%d" % (li, e): h("amk", li, e) * 0.2 for li in layers for e in range(R.N_EXP)}}

    def retain_freq(self, layers):
        return {"%d_%d" % (li, e): h("fr", li, e) * 0.8 for li in layers for e in range(R.N_EXP)}

    def blocks_sha256(self):
        return hashlib.sha256(b"fake blocks").hexdigest()

    def mask_ok(self):
        return True

    def mask_n(self):
        return self.n

    def state_ok(self):
        return True


def make_world(perturb_r20=False):
    root = tempfile.mkdtemp(prefix="rh25_")
    for d in ("autodl-tmp", "autodl-fs/R20_20261119", "autodl-fs/R23_20261202", "prereg", "logs", R.FORGET_REL, R.RETAIN_REL):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    for n in (R.E24_NAME, "moe_lab.py", R.R20_NAME):
        open(os.path.join(root, n), "w").write("# 假文件，只为核 md5：%s\n" % n)
    R.E24_MD5, R.MOELAB_MD5, R.R20_MD5 = (md5(os.path.join(root, R.E24_NAME)), md5(os.path.join(root, "moe_lab.py")),
                                          md5(os.path.join(root, R.R20_NAME)))
    eng = FakeEngine()
    sref, sg = eng.forget_signals(R.REF), eng.forget_signals(R.GSTAR)
    tmp = os.path.join(root, "autodl-tmp")
    json.dump({str(li): [sref["aff_masked"]["%d_%d" % (li, e)] for e in range(R.N_EXP)] for li in R.REF},
              open(os.path.join(tmp, R.SEL["seuf"][0]), "w"))
    json.dump({"%d_%d" % (li, e): h("leak", li, e) for li in R.REF for e in range(R.N_EXP)}, open(os.path.join(tmp, R.SEL["leak"][0]), "w"))
    R.SEL = {k: (n, sha(os.path.join(tmp, n))) for k, (n, _) in R.SEL.items()}
    json.dump([{"q": "假题 %d" % i} for i in range(500)], open(os.path.join(tmp, R.MMLU_NAME), "w"))
    R.MMLU_SHA = sha(os.path.join(tmp, R.MMLU_NAME))
    # ---- 假 R20 记录（照 R20 的记录格式；与 R25_rd.py 无关的独立写法）
    Us_ref = {li: sorted(sorted(range(R.N_EXP), key=lambda e: sref["aff_masked"]["%d_%d" % (li, e)], reverse=True)[:8]) for li in R.REF}
    Us_g = {li: sorted(sorted(range(R.N_EXP), key=lambda e: sg["aff_masked"]["%d_%d" % (li, e)], reverse=True)[:8]) for li in R.GSTAR}
    rows20 = [("A:nat", eng.read("test")), ("A:shoREF", eng.read("test", mode="shared_only", active=R.REF)),
              ("A:mskSEUF", eng.read("test", mask=Us_ref)), ("A:shoG", eng.read("test", mode="shared_only", active=R.GSTAR)),
              ("A:raNat", eng.read("ra")), ("S:REF", sref), ("S:G", sg),
              ("T:15–17:seuf", eng.read("test", mask=Us_g)), ("R:15–17:seuf", eng.read("ra", mask=Us_g, keep_logits=False)),
              ("R:5–7:seuf", eng.read("ra", mask=Us_ref, keep_logits=False))]
    if perturb_r20:
        rows20[0][1]["logits"][7][2] = round(rows20[0][1]["logits"][7][2] + 0.125, 3)
    p20 = os.path.join(root, "autodl-fs/R20_20261119", "R20_bounds.jsonl")
    with open(p20, "w", encoding="utf-8") as f:
        for rid, r in rows20:
            x = dict(r)
            x["id"], x["time"] = rid, "2026-11-19 10:00"
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    leakg = {li: sorted(int(h("leakg", li, k) * 64) % 64 for k in range(8)) for li in R.GSTAR}
    json.dump({"U": {"15–17": {"leak": R.ukey(leakg)}}}, open(os.path.join(tmp, "R20_bounds.json"), "w"))
    # ---- 假 R23 记录
    fr5 = eng.retain_freq(R.REF)
    p23 = os.path.join(root, "autodl-fs/R23_20261202", "R23_unknownU.jsonl")
    with open(p23, "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(id="M:meta", blocks_sha256=eng.blocks_sha256())) + "\n")
        f.write(json.dumps(dict(id="S:theta", aff=sref["aff_masked"], ff=sref["pf"], fr=fr5)) + "\n")
    R.REC = {"r20_jl": ("R20_bounds.jsonl", sha(p20), ("autodl-tmp", "autodl-fs/R20_20261119")),
             "r23_jl": ("R23_unknownU.jsonl", sha(p23), ("autodl-tmp", "autodl-fs/R23_20261202"))}
    # ---- 模板、关机脚本、主机名、引擎
    shutil.copy(TPL_SRC, os.path.join(root, "prereg", R.TEMPLATE_NAME))
    fake_shut = os.path.join(root, "fake_shutdown")
    open(fake_shut, "w").write("echo 假关机 > %s\n" % os.path.join(root, "shut_called"))
    R.SHUT_PATH, R.SHUT_WAIT = fake_shut, 0
    R.HOST = socket.gethostname()
    R.ENGINE["factory"] = lambda p, quick: FakeEngine(quick)
    R.SYNTH["on"] = True
    return root


def ns(root, **kw):
    d = dict(root=root, quick=False, author=None, senior=None, allow_edited_template=False, go=False, sha_sent=False,
             plan="", shutdown=False)
    d.update(kw)
    return argparse.Namespace(**d)


def expect_exit(fn, a, word):
    try:
        fn(a)
        return False
    except SystemExit as e:
        return word in str(e)


def full_run(root, shutdown=False):
    ok("pre 全过", not R.cmd_pre(ns(root))["problems"])
    ok("step0 --quick 跑通", R.cmd_step0(ns(root, quick=True)) == 0)
    ok("step0 全过", R.cmd_step0(ns(root)) == 0)
    ok("sign 写出签字件、记 SIGNED.txt", R.cmd_sign(ns(root, author="甲", senior="乙")) == 0)
    ok("只核不跑通过", R.cmd_run(ns(root)) == 0)
    ok("没加 --sha-sent ⇒ 拒跑", expect_exit(R.cmd_run, ns(root, go=True, plan="D11′ 极限路线：R25 演练"), "sha-sent"))
    ok("--plan 没写清 ⇒ 拒跑", expect_exit(R.cmd_run, ns(root, go=True, sha_sent=True, plan="跑"), "plan"))
    rc = R.cmd_run(ns(root, go=True, sha_sent=True, plan="D11′ 极限路线：R25 演练", shutdown=shutdown))
    ok("开跑 rc = 0", rc == 0)
    return json.load(open(os.path.join(root, "autodl-tmp", "R25_report.json"), encoding="utf-8"))


def scenario_A():
    print("情景 A：完整流程")
    ok("脚本里的模板 sha256 与模板文件一致", R.EXPECT_TEMPLATE_SHA256 == sha(TPL_SRC))
    root = make_world()
    rep = full_run(root, shutdown=True)
    ok("出表：三条判格都有", set(rep["judge"]) == {"P1", "P2", "P3"})
    ok("收尾复读与偏置恢复都对", rep["end_ok"])
    ok("B̂ ≥ 地板（两组）", all(rep["R"][g]["B"] >= rep["R"]["floor"][g] for g in ("5–7", "15–17")))
    bk = [d for d in os.listdir(os.path.join(root, "autodl-fs")) if d.startswith("R25_")]
    ok("备份目录在", len(bk) == 1)
    bdir = os.path.join(root, "autodl-fs", bk[0]) if bk else ""
    sums = open(os.path.join(bdir, "SHA256SUMS.txt")).read().split("\n") if bk else []
    ok("备份的 SHA256SUMS 自洽", bool(sums) and all(sha(os.path.join(bdir, x.split("  ")[1])) == x.split("  ")[0] for x in sums if x.strip()))
    ok("备份里有逐题记录、结果、出表、step0、签字件",
       bk and {"R25_rd.jsonl", "R25_rd.json", "R25_report.json", "R25_step0.json"} <= set(os.listdir(bdir))
       and any(x.startswith("W-HG_R25_") for x in os.listdir(bdir)))
    ok("假关机脚本（没有 #!）经 bash 调到", os.path.exists(os.path.join(root, "shut_called")))
    signed = [x for x in os.listdir(os.path.join(root, "prereg")) if x.startswith("W-HG_R25_")][0]
    mask = re.compile("\u27e6[^\u27e7]*\u27e7")
    a = mask.sub("X", open(os.path.join(root, "prereg", signed), encoding="utf-8").read())
    b = mask.sub("X", open(TPL_SRC, encoding="utf-8").read())
    ok("签字件与模板只差 ⟦ ⟧ 里的内容", a == b)
    ok("二次签字被拒", expect_exit(R.cmd_sign, ns(root, author="甲", senior="乙"), "签字被拒"))
    shutil.rmtree(root, ignore_errors=True)
    return rep


def scenario_B():
    print("情景 B：截掉一半记录续跑")
    root = make_world()
    repA = full_run(root)
    jl = os.path.join(root, "autodl-tmp", "R25_rd.jsonl")
    lines = open(jl, encoding="utf-8").read().splitlines()
    open(jl, "w", encoding="utf-8").write("\n".join(lines[: len(lines) // 2]) + "\n")
    for n in ("R25_rd.json", "R25_report.json"):
        os.remove(os.path.join(root, "autodl-tmp", n))
    rc = R.cmd_run(ns(root, go=True, sha_sent=True, plan="D11′ 极限路线：R25 演练续跑"))
    repB = json.load(open(os.path.join(root, "autodl-tmp", "R25_report.json"), encoding="utf-8"))
    ok("续跑 rc = 0", rc == 0)
    ok("续跑后出表与一次跑完逐项相同", repA["R"] == repB["R"] and repA["judge"] == repB["judge"])
    shutil.rmtree(root, ignore_errors=True)


def scenario_C():
    print("情景 C：R20 的自然读数记录被改一个 logit")
    root = make_world(perturb_r20=True)
    ok("pre 仍全过（指纹已按改过的文件登记）", not R.cmd_pre(ns(root))["problems"])
    ok("step0 在 A:nat 处报 🔴 并停", expect_exit(R.cmd_step0, ns(root), "A:nat"))
    ok("没有写出 step0 记录", not os.path.exists(os.path.join(root, "autodl-tmp", "R25_step0.json")))
    shutil.rmtree(root, ignore_errors=True)


def scenario_D():
    print("情景 D：签字前模板被改")
    root = make_world()
    ok("step0 全过", R.cmd_step0(ns(root)) == 0)
    tpl = os.path.join(root, "prereg", R.TEMPLATE_NAME)
    open(tpl, "a", encoding="utf-8").write("\n（有人改了一个字）\n")
    ok("pre 报「签字模板被改过」", any(x.startswith("签字模板被改过") for x in R.cmd_pre(ns(root))["problems"]))
    ok("sign 拒签", expect_exit(R.cmd_sign, ns(root, author="甲", senior="乙"), "签字被拒"))
    ok("run 拒跑", expect_exit(R.cmd_run, ns(root), "核对没过"))
    shutil.rmtree(root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["A", "B", "C", "D"])
    a = ap.parse_args()
    if TPL_SRC is None:
        raise SystemExit("🔴 找不到签字模板 %s（放在本脚本同目录或 /root/prereg/）" % R.TEMPLATE_NAME)
    dict(A=scenario_A, B=scenario_B, C=scenario_C, D=scenario_D)[a.which]()
    print("✅ 情景 %s 全过" % a.which if OK[0] else "🔴 情景 %s 有没过的 —— 整屏发回" % a.which, flush=True)
    return 0 if OK[0] else 1


if __name__ == "__main__":
    sys.exit(main())
