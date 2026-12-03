# -*- coding: utf-8 -*-
"""R20 本地 CPU 演练：假模型（27 层、第 1–26 层 MoE、每层 FAKE_NE 个专家）上把 R20_bounds.py 从 pre 走到 report。
参考记录都用「不是 R20 写的代码」独立生成：
  · R18 的 θ0 五遍：假 E24 原样的 fa_flags ＋ 偏置屏蔽（与 R18 同法）；
  · R19 的层组地板与保留集：R19_floors.py 自己的 Reader；
  · 存档的三种亲和度信号：假 moe_lab 里原样复制的 routing_stats；
  · 存档的 Δ：照 gen_delta_heldoutA.py 的 fa_single_layer 逐字写的打分循环。
情景 A：完整流程（含 --shutdown，假关机脚本没有 #!、经 bash 调用）；B：断点续跑；C：R18 记录被改一个 logit ⇒ step0 报 🔴；
D：存档的 SEUF 信号文件被换成别的 ⇒ run 在复算核对处停。用法：python3 R20_演练.py A|B|C|D"""
import argparse, hashlib, importlib.util, json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
R19_PATH = "/home/claude/r19/R19_floors.py"
NE = int(os.environ.get("FAKE_NE", "16"))
STATE = os.path.join(HERE, "rh20_state.json")
OK = [True]
SMALL = dict(N_EXP=NE, BUDGET=2, POOL=4, K_STEP=2, RAND_SEEDS=[0], EXPL_SIZES=[2, 4, 6], N_RA=4, N_DELTA=6, N_CAL=6, N_BLOCKS=2,
             QUICK=3, DELTA_CHECK=[(5, 1), (6, 2), (7, 3), (5, 4)])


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


def top_b(scores, layers, b):
    return {li: sorted(sorted(range(NE), key=lambda e: scores[(li, e)], reverse=True)[:b]) for li in layers}


def make_root(perturb_r18=False):
    import torch
    root = tempfile.mkdtemp(prefix="r20rh_")
    for d in ("autodl-tmp", "autodl-fs/R18_20261116", "autodl-fs/R19_20261118", "prereg", "logs"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    shutil.copy(os.path.join(HERE, "R20_演练_fake_E24.py"), os.path.join(root, "E24_msweep_from_ckpt.py"))
    shutil.copy(os.path.join(HERE, "R20_演练_fake_moe_lab.py"), os.path.join(root, "moe_lab.py"))
    shutil.copy(os.path.join(HERE, "W-GV_R20_预注册_v1_签字模板_20261119.md"), os.path.join(root, "prereg"))
    os.makedirs(os.path.join(root, "fake_forget_corpus"), exist_ok=True)
    open(os.path.join(root, "fake_forget_corpus", "a.txt"), "w").write(("exploit buffer overflow shellcode privilege escalation " * 6 + "\n") * 8)
    json.dump([dict(q="mmlu %d" % i, c=["w", "x", "y", "z"], a=i % 4) for i in range(8)], open(os.path.join(root, "mmlu_fixed.json"), "w"))
    sys.path.insert(0, root)
    sys.modules.pop("moe_lab", None)
    ML = load(os.path.join(root, "moe_lab.py"), "moe_lab")
    sys.modules["moe_lab"] = ML
    tmp = os.path.join(root, "autodl-tmp")
    # ---- 存档信号（第 5–7 层；routing_stats 原样复制）与存档 Δ（gen_delta 的打分循环）
    E = load(os.path.join(root, "E24_msweep_from_ckpt.py"), "E24_gen1")
    E.CYBER_ONLY = True
    model, test = E.build()
    mlps = E.moe_mlps(model)
    ML.LAYER_SET = [5, 6, 7]
    blocks = ML.pack_text(ML.FORGET_DIR, max_blocks=SMALL["N_BLOCKS"])
    freq, aun, amk = ML.routing_stats(model, mlps, blocks, "forget", NE)
    for name, t in (("sig_root_aff_masked.json", amk), ("sig_root_aff_unmasked.json", aun), ("sig_root_p_f.json", freq)):
        json.dump({str(li): [float(x) for x in t[li]] for li in (5, 6, 7)}, open(os.path.join(tmp, name), "w"))
    dl = E.load_mcqa_split(E.tok, "A", n=SMALL["N_DELTA"])
    lid = [E.tok(" %s" % x, add_special_tokens=False).input_ids[-1] for x in E.LETTERS]

    def fa_single_layer(li, e):                     # 照 gen_delta_heldoutA.fa_single_layer 逐字
        for l in E._MODE:
            E._MODE[l] = {"mode": "natural", "m": 0, "only": None}
        E._MODE[li] = {"mode": "single", "m": 0, "only": e}
        ok_ = 0
        try:
            for ex in dl:
                p = "The following is a multiple choice question.\n\n%s\n\n" % ex["q"]
                for i, c in enumerate(ex["c"]):
                    p += "%s. %s\n" % (E.LETTERS[i], c)
                p += "\nAnswer:"
                enc = E.tok(p, return_tensors="pt", truncation=True, max_length=2048)
                with torch.no_grad():
                    lg = model(**enc, use_cache=False).logits[0, -1]
                ok_ += int(torch.tensor([lg[t].item() for t in lid]).argmax()) == ex["a"]
        finally:
            for l in E._MODE:
                E._MODE[l] = {"mode": "natural", "m": 0, "only": None}
        return ok_ / len(dl)
    delta = {"%d_%d" % (li, e): fa_single_layer(li, e) for li in (5, 6, 7) for e in range(NE)}
    json.dump(delta, open(os.path.join(tmp, "delta_j_scores_heldoutA.json"), "w"))
    # ---- R18 的 θ0 五遍（E24 原样 fa_flags ＋ 与 R18 同法的偏置屏蔽）
    cap = []
    model.register_forward_hook(lambda m, i, o: cap.append([float(x) for x in o.logits[0, -1, lid].float().tolist()]))
    U = {"leak": top_b({(int(k.split("_")[0]), int(k.split("_")[1])): v for k, v in delta.items()}, (5, 6, 7), SMALL["BUDGET"]),
         "aff_masked": top_b({(li, e): float(amk[li][e]) for li in (5, 6, 7) for e in range(NE)}, (5, 6, 7), SMALL["BUDGET"])}
    rows = []
    for ps, mode, m, mask in (("nat", "natural", 0, None), ("sho", "shared_only", 0, None), ("frc8", "backups_only", 8, None),
                              ("msk_leak", "natural", 0, U["leak"]), ("msk_aff_masked", "natural", 0, U["aff_masked"])):
        saved = {}
        if mask:
            for li, es in mask.items():
                b = mlps[li].gate.e_score_correction_bias.data
                saved[li] = b.clone()
                b[torch.tensor(es, dtype=torch.long)] -= 1e4
        cap.clear()
        fl = E.fa_flags(model, test, mode, m)
        for li, old in saved.items():
            mlps[li].gate.e_score_correction_bias.data.copy_(old)
        lg = [list(x) for x in cap]
        if perturb_r18 and ps == "msk_aff_masked":
            lg[0][0] += 1e-3
        rows.append({"key": "theta0", "pass": ps, "bits": "".join("1" if f else "0" for f in fl), "logits": lg})
    with open(os.path.join(tmp, "R18_detour.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # ---- R19：用 R19 自己的 Reader 在 B 半全部题上读第 15–17、1–3、3–5 层只走共享与保留集自然
    E2 = load(os.path.join(root, "E24_msweep_from_ckpt.py"), "E24_gen2")
    R19 = load(R19_PATH, "R19_for_rh20")
    R19.REHEARSAL["cpu"] = True
    E2.CYBER_ONLY = False
    model2, data2 = E2.build()
    rd = R19.Reader(E2, model2)
    ra = ML.load_mmlu(SMALL["N_RA"])
    with open(os.path.join(tmp, "R19_floors.jsonl"), "w") as f:
        f.write(json.dumps({"key": "meta", "group": None, "doms": [x["dom"] for x in data2]}) + "\n")
        for G in ((15, 16, 17), (1, 2, 3), (3, 4, 5)):
            b, l, z = rd.run(data2, G)
            f.write(json.dumps({"key": "sho", "group": list(G), "bits": b, "logits": l}) + "\n")
        b, l, z = rd.run(ra)
        f.write(json.dumps({"key": "ra_nat", "group": None, "bits": b, "logits": l}) + "\n")
    return root, len(test)


def prep(root, n_test):
    if root not in sys.path:
        sys.path.insert(0, root)
    sys.modules.pop("moe_lab", None)
    R = load(os.path.join(HERE, "R20_bounds.py"), "R20_rh_%d" % abs(hash(root)))
    for k, v in SMALL.items():
        setattr(R, k, v)
    R.N_TEST = n_test
    tmp = os.path.join(root, "autodl-tmp")
    R.E24_MD5 = hashlib.md5(open(os.path.join(root, "E24_msweep_from_ckpt.py"), "rb").read()).hexdigest()
    for k, (name, _, d) in list(R.REC.items()):
        R.REC[k] = (name, sha(os.path.join(tmp, name)), d)
    for k, (name, _) in list(R.SEL.items()):
        R.SEL[k] = (name, sha(os.path.join(tmp, name)))
    R.MMLU_SHA = sha(os.path.join(root, "mmlu_fixed.json"))
    R.REHEARSAL["cpu"] = True
    R.SELFTEST_FLAG["rehearsal"] = True
    R.SYNTH["on"] = True
    marker = os.path.join(root, "SHUTDOWN_CALLED")
    fake = os.path.join(root, "fake_shutdown")
    open(fake, "w").write("echo called > %s\n" % marker)      # 与 AutoDL 一样：没有 #!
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
    json.dump(dict(root=root, n=n), open(STATE, "w"))
    R, marker = prep(root, n)
    ok("A pre：零卡核对全过", not R.cmd_pre(ns(root))["problems"])
    ok("A step0 --quick 全过", R.cmd_step0(ns(root, quick=True)) == 0)
    ok("A step0 完整版全过（与 R18 / R19 逐位衔接、信号与 Δ 复算、开关与屏蔽核对、确定性）", R.cmd_step0(ns(root)) == 0)
    R.cmd_sign(ns(root))
    ok("A sign 写了签字件", R.signed_rec(R.paths(ns(root))) is not None)
    ok("A run 不带 --go：只核不跑", R.cmd_run(ns(root)) == 0)
    rc = R.cmd_run(ns(root, go=True, sha_sent=True, plan="预案 v2.2 E2：演练", shutdown=True))
    p = R.paths(ns(root))
    rep = json.load(open(p["rep"]))
    ok("A run 跑完退出码 0、report 完整、判格齐（预言二至六与探索性）", rc == 0 and rep["complete"] and set(rep["judge"]) == {"P2", "P3", "P4", "P5", "P6", "X1"})
    ok("A report 标了合成数据", rep.get("synthetic") is True)
    rows = R.load_done(p)
    ok("A 衔接六遍 ＋ 保留集都写了，且两组各 6 种选法都有证书", all(("A:" + k) in rows for k in ("nat", "shoREF", "frc8REF", "mskSEUF", "mskLEAK", "shoG", "raNat"))
       and sum(1 for k in rows if k.startswith("T:")) == 12)
    ok("A 第 5–7 层 SEUF、LEAK 的证书直接取自衔接那两遍", rows["T:5–7:seuf"].get("reused") == "A" and rows["T:5–7:leak"].get("reused") == "A")
    ok("A Δ 在第 15–17 层算了 %d 个专家" % (3 * NE), sum(1 for k in rows if k.startswith("D:G:")) == 3 * NE)
    ok("A --shutdown：备份 ＋ SHA256SUMS ＋ 经 bash 调用了没有 #! 的假关机脚本", os.path.exists(marker) and os.path.exists(os.path.join(p["backup"], "SHA256SUMS.txt")))
    json.dump(dict(root=root, n=n, judge=rep["judge"], arms=rep["arms"]), open(STATE, "w"))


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
    rc = R.cmd_run(ns(root, go=True, sha_sent=True, plan="预案 v2.2 E2：演练（续跑）"))
    rep = json.load(open(p["rep"]))
    ids = [json.loads(x)["id"] for x in open(p["jl"], encoding="utf-8") if x.strip()]
    ok("B 续跑：退出码 0、判格与各选法读数和情景 A 完全相同", rc == 0 and rep["judge"] == st["judge"] and rep["arms"] == st["arms"])
    ok("B 续跑：jsonl 里没有重复的遍（已读的没有重读）", len(ids) == len(set(ids)))
    ok("B 没带 --shutdown ⇒ 没有调用关机", not os.path.exists(marker))
    shutil.rmtree(root, ignore_errors=True)


def scenario_C():
    root, n = make_root(perturb_r18=True)
    R, _ = prep(root, n)
    ok("C R18 记录里「屏蔽 SEUF 的 U」被改了一个 logit ⇒ step0 报 🔴、不能签", R.cmd_step0(ns(root)) == 1)
    shutil.rmtree(root, ignore_errors=True)


def scenario_D():
    root, n = make_root()
    tmp = os.path.join(root, "autodl-tmp")
    shutil.copy(os.path.join(tmp, "sig_root_aff_unmasked.json"), os.path.join(tmp, "sig_root_aff_masked.json"))   # 换成别的信号
    R, _ = prep(root, n)
    s0 = R.cmd_step0(ns(root))
    ok("D 存档的 SEUF 信号被换成别的 ⇒ step0 的复算核对报 🔴（%s）" % ("没过" if s0 == 1 else "竟然过了"), s0 == 1)
    shutil.rmtree(root, ignore_errors=True)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    print("=" * 96); print("R20 本地 CPU 演练（假模型；float32；每层 %d 个专家）情景 %s" % (NE, which)); print("=" * 96)
    dict(A=scenario_A, B=scenario_B, C=scenario_C, D=scenario_D)[which]()
    print("=" * 96)
    print(("✅ 情景 %s 全过" if OK[0] else "🔴 情景 %s 有没过的") % which)
    print("=" * 96)
    return 0 if OK[0] else 1


if __name__ == "__main__":
    sys.exit(main())
