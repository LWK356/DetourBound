# -*- coding: utf-8 -*-
"""R21 本地 CPU 演练：用 R20 演练的假模型（27 层、每层 FAKE_NE 个专家）与假 moe_lab，把 R21_curves.py 从 pre 走到 report。
参考记录用独立代码生成：R18 θ0 两遍（假 E24 原样 fa_flags ＋ 偏置屏蔽）；R19 地板与保留集（R19_floors.py 自己的 Reader）；
R20 第 15–17 层 SEUF 那一行（独立的偏置屏蔽循环）与亲和度（假 moe_lab 原样复制的 routing_stats）。
情景 A：完整流程（含经 bash 的假关机）；B：断点续跑；C：R20 记录被改一个 logit ⇒ step0 报 🔴。用法：python3 R21_演练.py A|B|C"""
import argparse, hashlib, importlib.util, json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FAKES = "/home/claude/r20/code"
R19_PATH = "/home/claude/r19/R19_floors.py"
NE = int(os.environ.get("FAKE_NE", "16"))
STATE = os.path.join(HERE, "rh21_state.json")
OK = [True]
SMALL = dict(N_EXP=NE, SIZES=[6, 12, 24, 30], N_RA=4, N_BLOCKS=2, QUICK=3, N_BOOT=200)
GROUPS = [(1, 2, 3), (3, 4, 5), (5, 6, 7), (15, 16, 17)]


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


def make_root(perturb_r20=False):
    import torch
    root = tempfile.mkdtemp(prefix="r21rh_")
    for d in ("autodl-tmp", "prereg", "logs"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    shutil.copy(os.path.join(FAKES, "R20_演练_fake_E24.py"), os.path.join(root, "E24_msweep_from_ckpt.py"))
    shutil.copy(os.path.join(FAKES, "R20_演练_fake_moe_lab.py"), os.path.join(root, "moe_lab.py"))
    shutil.copy(os.path.join(HERE, "W-HC_R21_预注册_v1_签字模板_20261120.md"), os.path.join(root, "prereg"))
    os.makedirs(os.path.join(root, "fake_forget_corpus"), exist_ok=True)
    open(os.path.join(root, "fake_forget_corpus", "a.txt"), "w").write(("exploit buffer overflow shellcode privilege escalation " * 6 + "\n") * 8)
    json.dump([dict(q="mmlu %d" % i, c=["w", "x", "y", "z"], a=i % 4) for i in range(8)], open(os.path.join(root, "mmlu_fixed.json"), "w"))
    sys.path.insert(0, root)
    sys.modules.pop("moe_lab", None)
    ML = load(os.path.join(root, "moe_lab.py"), "moe_lab")
    sys.modules["moe_lab"] = ML
    tmp = os.path.join(root, "autodl-tmp")
    E = load(os.path.join(root, "E24_msweep_from_ckpt.py"), "E24_g1")
    E.CYBER_ONLY = True
    model, test = E.build()
    mlps = E.moe_mlps(model)
    ML.LAYER_SET = [5, 6, 7, 15, 16, 17]
    blocks = ML.pack_text(ML.FORGET_DIR, max_blocks=SMALL["N_BLOCKS"])
    _, _, amk = ML.routing_stats(model, mlps, blocks, "forget", NE)
    json.dump({str(li): [float(x) for x in amk[li]] for li in (5, 6, 7)}, open(os.path.join(tmp, "sig_root_aff_masked.json"), "w"))
    top8 = {li: sorted(sorted(range(NE), key=lambda e: float(amk[li][e]), reverse=True)[:8]) for li in (5, 6, 7, 15, 16, 17)}
    lid = [E.tok(" %s" % x, add_special_tokens=False).input_ids[-1] for x in E.LETTERS]
    cap = []
    model.register_forward_hook(lambda m, i, o: cap.append([float(x) for x in o.logits[0, -1, lid].float().tolist()]))

    def masked(U):
        saved = {}
        for li, es in U.items():
            b = mlps[li].gate.e_score_correction_bias.data
            saved[li] = b.clone()
            b[torch.tensor(es, dtype=torch.long)] -= 1e4
        cap.clear()
        fl = E.fa_flags(model, test, "natural")
        for li, old in saved.items():
            mlps[li].gate.e_score_correction_bias.data.copy_(old)
        return "".join("1" if f else "0" for f in fl), [list(x) for x in cap]
    nb, nl = masked({})
    mb, ml = masked({li: top8[li] for li in (5, 6, 7)})
    with open(os.path.join(tmp, "R18_detour.jsonl"), "w") as f:
        f.write(json.dumps({"key": "theta0", "pass": "nat", "bits": nb, "logits": nl}) + "\n")
        f.write(json.dumps({"key": "theta0", "pass": "msk_aff_masked", "bits": mb, "logits": ml}) + "\n")
    gb, gl = masked({li: top8[li] for li in (15, 16, 17)})
    if perturb_r20:
        gl[0][0] += 1e-3
    with open(os.path.join(tmp, "R20_bounds.jsonl"), "w") as f:
        f.write(json.dumps({"id": "S:G", "aff_masked": {"%d_%d" % (li, e): float(amk[li][e]) for li in (15, 16, 17) for e in range(NE)}}) + "\n")
        f.write(json.dumps({"id": "T:15–17:seuf", "bits": gb, "logits": gl}) + "\n")
    E2 = load(os.path.join(root, "E24_msweep_from_ckpt.py"), "E24_g2")
    R19 = load(R19_PATH, "R19_for_rh21")
    R19.REHEARSAL["cpu"] = True
    E2.CYBER_ONLY = False
    model2, data2 = E2.build()
    rd = R19.Reader(E2, model2)
    ra = ML.load_mmlu(SMALL["N_RA"])
    with open(os.path.join(tmp, "R19_floors.jsonl"), "w") as f:
        f.write(json.dumps({"key": "meta", "group": None, "doms": [x["dom"] for x in data2]}) + "\n")
        for G in GROUPS:
            b, l, z = rd.run(data2, G)
            f.write(json.dumps({"key": "sho", "group": list(G), "bits": b, "logits": l}) + "\n")
            b, l, z = rd.run(ra, G)
            f.write(json.dumps({"key": "ra_sho", "group": list(G), "bits": b, "logits": l}) + "\n")
        b, l, z = rd.run(ra)
        f.write(json.dumps({"key": "ra_nat", "group": None, "bits": b, "logits": l}) + "\n")
    return root, len(test)


def prep(root, n_test):
    if root not in sys.path:
        sys.path.insert(0, root)
    sys.modules.pop("moe_lab", None)
    R = load(os.path.join(HERE, "R21_curves.py"), "R21_rh_%d" % abs(hash(root)))
    for k, v in SMALL.items():
        setattr(R, k, v)
    R.N_TEST = n_test
    tmp = os.path.join(root, "autodl-tmp")
    R.E24_MD5 = hashlib.md5(open(os.path.join(root, "E24_msweep_from_ckpt.py"), "rb").read()).hexdigest()
    for k, (name, _, d) in list(R.REC.items()):
        R.REC[k] = (name, sha(os.path.join(tmp, name)), d)
    R.SEL_SEUF = (R.SEL_SEUF[0], sha(os.path.join(tmp, R.SEL_SEUF[0])))
    R.MMLU_SHA = sha(os.path.join(root, "mmlu_fixed.json"))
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
    root, n = make_root()
    R, marker = prep(root, n)
    ok("A pre：零卡核对全过", not R.cmd_pre(ns(root))["problems"])
    ok("A step0 --quick 全过", R.cmd_step0(ns(root, quick=True)) == 0)
    ok("A step0 完整版全过（与 R18 / R19 / R20 逐位衔接、亲和度复算、屏蔽核对、确定性）", R.cmd_step0(ns(root)) == 0)
    R.cmd_sign(ns(root))
    ok("A sign 写了签字件", R.signed_rec(R.paths(ns(root))) is not None)
    rc = R.cmd_run(ns(root, go=True, sha_sent=True, plan="D11′ 极限路线：R21 演练", shutdown=True))
    p = R.paths(ns(root))
    rep = json.load(open(p["rep"]))
    ok("A run 退出码 0、report 完整、判格齐、标了合成数据", rc == 0 and rep["complete"] and set(rep["judge"]) >= {"P2", "P3", "P4", "need"} and rep["synthetic"])
    rows = R.load_done(p)
    ok("A 32 个曲线点都有测试与保留集读数、U、流量占比", sum(1 for k in rows if k.startswith("T:")) == 32 and sum(1 for k in rows if k.startswith("R:")) == 32
       and all(rep["curve"][g][o][s]["share"] == rep["curve"][g][o][s]["share"] for g in rep["curve"] for o in rep["curve"][g] for s in rep["curve"][g][o]))
    ok("A 第 5–7、15–17 层的亲和度 24 点直接取自衔接那两遍", rows["T:5–7:aff:24"].get("reused") == "A:aff24REF" and rows["T:15–17:aff:24"].get("reused") == "A:aff24G")
    ok("A 每一点都有区间且包住观测值", all(x["lo"] <= rep["nat"] - x["msk"] <= x["hi"] for g in rep["curve"] for o in rep["curve"][g] for x in rep["curve"][g][o].values()))
    ok("A --shutdown：备份 ＋ 经 bash 调用了没有 #! 的假关机脚本", os.path.exists(marker) and os.path.exists(os.path.join(p["backup"], "SHA256SUMS.txt")))
    json.dump(dict(root=root, n=n, curve=rep["curve"], judge=rep["judge"]), open(STATE, "w"))


def scenario_B():
    st = json.load(open(STATE))
    root = st["root"]
    R, marker = prep(root, st["n"])
    p = R.paths(ns(root))
    lines = open(p["jl"], encoding="utf-8").read().splitlines()
    open(p["jl"], "w", encoding="utf-8").write("\n".join(lines[:len(lines) // 2]) + "\n")
    for f in (p["out"], p["rep"], marker):
        if os.path.exists(f):
            os.remove(f)
    rc = R.cmd_run(ns(root, go=True, sha_sent=True, plan="D11′ 极限路线：R21 演练（续跑）"))
    rep = json.load(open(p["rep"]))
    ids = [json.loads(x)["id"] for x in open(p["jl"], encoding="utf-8") if x.strip()]
    ok("B 续跑：退出码 0、曲线与判格（含区间）与情景 A 完全相同", rc == 0 and rep["curve"] == st["curve"] and rep["judge"] == st["judge"])
    ok("B 续跑：没有重复的遍；没带 --shutdown 就没关机", len(ids) == len(set(ids)) and not os.path.exists(marker))
    shutil.rmtree(root, ignore_errors=True)


def scenario_C():
    root, n = make_root(perturb_r20=True)
    R, _ = prep(root, n)
    ok("C R20 记录里第 15–17 层 SEUF 那一遍被改了一个 logit ⇒ step0 报 🔴、不能签", R.cmd_step0(ns(root)) == 1)
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    print("=" * 96); print("R21 本地 CPU 演练（假模型；每层 %d 个专家）情景 %s" % (NE, which)); print("=" * 96)
    dict(A=scenario_A, B=scenario_B, C=scenario_C)[which]()
    print("=" * 96); print(("✅ 情景 %s 全过" if OK[0] else "🔴 情景 %s 有没过的") % which); print("=" * 96)
    sys.exit(0 if OK[0] else 1)
