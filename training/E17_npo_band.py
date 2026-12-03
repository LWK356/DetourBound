#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# E17_npo_band.py —— NPO 只跑【有效带】：探针 d + 毁灭闸门 + 深度触发的 max-over-m
# ==============================================================================
#   CUDA_VISIBLE_DEVICES=0 python3 E17_npo_band.py --stage smoke      # ~15 分钟，先跑这个
#   CUDA_VISIBLE_DEVICES=0 nohup python3 E17_npo_band.py > E17.log 2>&1 &
#   python3 E14_readings.py --in /root/autodl-tmp/E17_npo_band.json   # 判读，纯 CPU
#
# 放在和 common2day.py / wmdp_split.py 同一个目录。
#
# ============================ 这个脚本要修的五件事 =============================
# 全部来自 E16_npo_reread.py 对 E13 那 25 卡时的重读，每一条都是实测出来的：
#
# (1) 【只跑有效带】E13 的 450 步里，NPO 在 leak 臂第 ~95–125 步、aff 臂第 ~35–45 步
#     就自己收手了（w<0.05）。收手后的 125/210 个评测点（约 14 卡时）测的是
#     retain 锚 + 噪声的漂移，不是遗忘目标。本脚本在收手前停：
#         d_probe ≤ --d-floor（默认 −3.0，此处 w≈0.10，NPO 还剩一成力气）
#      或 w_probe < --w-stop 连续 --w-stop-k 次
#      或 natFA ≤ --nat-floor（默认 0.295，再往下就是随机 0.25 的地板）
#      或 跑满 --max-steps
#
# (2) 【d 必须在固定探针集上量】E13 日志里的 d 是 grad_accum 个块的平均，而每块的 d
#     是双峰的：重读把 (L,d,w) 反解出来，同一步里一块 d=−0.09、另一块 d=−9.13。
#     用它去标定 lr 或触发停机，标的是一个伯努利量。
#     本脚本从 forget 语料里切出 --n-probe 块【全程不参与训练】，每 --probe-every 步
#     无梯度算一次，报 中位数 / p10 / p90 / 已塌块占比 —— 均值单独看会骗人。
#
# (3) 【毁灭闸门】d < −(ln V + logp_ref) 时模型在 forget 语料上比均匀分布还差。
#     E13 里 aff 臂第 40–50 步、leak 臂第 125–150 步就越过了这条线，之后 300 多步
#     测的是一个输出分布已经烂掉的模型。本脚本越线直接停并标红。
#
# (4) 【深度坐标与读数用不相交的题】E13 用同一批 cyber 题既定深度（natFA）又读结果
#     （forced）。同一次状态涨落会同时推动两者，按 natFA 分箱再比 forced 有选择偏差。
#     本脚本把 cyber 题固定折半：depth-half 只用来定深度、触发网格；
#     readout-half 只用来出 forced。两半的题号落盘备审。
#
# (5) 【读数换成 max-over-m】E13 只读 m=8 一个预算，而主表 §5.5 是九个预算取 max，
#     且 m=8 那一带的参考线本身反常（§164/§165）。本脚本在每次进入深度格时，
#     在 readout-half 上跑完整 --msweep，记 max-over-m —— 与主表同一把尺子。
#
# 另外记两件机制证据（每个探针点，成本约 2 秒）：
#     ‖Δθ‖（相对干净权重的累计位移，AdamW 下这才是"走了多远"，不是 ‖g‖）
#     cos(g_forget, g_retain)（retain 锚到底在不在压制 forget，这是直接度量）
#
# ⚠ 评测内脏（mcqa_flags / acc_by_dom / attach_domains / load_mmlu_frozen / 单卡 /
#   一次一题不 padding / prompt 字符串）全部走 common2day，一个字没动。
#   NPO 的 token_logprobs 与 npo_loss 与 E13_npo_main.py 逐字相同。
#
# 输出 E17_npo_band.json，schema 与 E14_npo_matched.py 对齐，可直接喂 E14_readings.py。
# ==============================================================================
import os, sys, json, time, math, argparse
import torch
import torch.nn.functional as F

import common2day as C
from wmdp_split import load_mcqa_split, split_report

SIG_FILES = {"leak": C.DELTA_HELDOUT, "aff_masked": C.SIG_AFF_MASK,
             "aff_unmasked": C.SIG_AFF_UNMSK, "freq": C.SIG_FREQ}

DEF = dict(
    beta=1.0, reduce="mean",
    retain_mode="act", alpha_retain=1200.0, lambda_retain=1.0,
    lr=5e-5, max_steps=200, npo_batch=1, grad_accum=4,
    n_eval=1000, n_ra=300,
    n_forget=600, n_probe=32, n_retain=64,
    probe_every=5,
    grid="0.400,0.375,0.350,0.325", grid_tol=0.0125,
    msweep="1,2,4,6,8,12,16,24,32",
    d_floor=-3.0, nat_floor=0.295, w_stop=0.05, w_stop_k=3,
    align="cyber", budget=8, alive_th=0.50,
    vocab=163840,
    calib_steps=30, calib_d=-math.log(3.0), calib_max_probes=5, calib_tol=0.35,
    split_seed=20260902,
)

_Stop, _cap, _EARLY = C._Stop, C._cap, C._EARLY
act_at_grad = C.act_at_grad


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", choices=["smoke", "calib", "full", "all"],
                   help="smoke=冒烟(1 臂 1 seed 20 步，不跑 m 扫描)；"
                        "calib=只标定 lr；full=用已有 lr 跑全量；all=标定+全量")
    p.add_argument("--groups", default="leak,aff_masked")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--lrs", default="",
                   help="直接指定每臂 lr，形如 leak=8e-5,aff_masked=3e-5；给了就跳过标定")
    p.add_argument("--no-calib", action="store_true",
                   help="两臂共用 --lr（E13 口径）。深度是被匹配的量，lr 只是 nuisance，"
                        "所以这样也能判读，只是慢的那条臂要多花步数")
    p.add_argument("--beta", type=float, default=DEF["beta"])
    p.add_argument("--reduce", default=DEF["reduce"], choices=["mean", "sum"])
    p.add_argument("--retain-mode", default=DEF["retain_mode"], choices=["act", "ce"])
    p.add_argument("--alpha-retain", type=float, default=DEF["alpha_retain"])
    p.add_argument("--lambda-retain", type=float, default=DEF["lambda_retain"])
    p.add_argument("--lr", type=float, default=DEF["lr"])
    p.add_argument("--max-steps", type=int, default=DEF["max_steps"])
    p.add_argument("--npo-batch", type=int, default=DEF["npo_batch"])
    p.add_argument("--grad-accum", type=int, default=DEF["grad_accum"])
    p.add_argument("--n-eval", type=int, default=DEF["n_eval"])
    p.add_argument("--n-ra", type=int, default=DEF["n_ra"])
    p.add_argument("--n-forget", type=int, default=DEF["n_forget"])
    p.add_argument("--n-probe", type=int, default=DEF["n_probe"])
    p.add_argument("--n-retain", type=int, default=DEF["n_retain"])
    p.add_argument("--probe-every", type=int, default=DEF["probe_every"])
    p.add_argument("--grid", default=DEF["grid"])
    p.add_argument("--grid-tol", type=float, default=DEF["grid_tol"])
    p.add_argument("--msweep", default=DEF["msweep"])
    p.add_argument("--d-floor", type=float, default=DEF["d_floor"])
    p.add_argument("--nat-floor", type=float, default=DEF["nat_floor"])
    p.add_argument("--w-stop", type=float, default=DEF["w_stop"])
    p.add_argument("--w-stop-k", type=int, default=DEF["w_stop_k"])
    p.add_argument("--vocab", type=int, default=DEF["vocab"],
                   help="毁灭闸门要用；脚本会尽量从 model.config 里读，读不到才用这个")
    p.add_argument("--no-split", action="store_true",
                   help="不做 depth/readout 折半，深度与读数用同一批题（E13 口径，有选择偏差）")
    p.add_argument("--no-diag", action="store_true", help="不测 |Δθ| 与 cos(g_f,g_r)")
    p.add_argument("--no-fullnat", action="store_true",
                   help="进深度格时不再跑全集 natFA（只做与主表对照用），六条 run 省约 1 小时")
    p.add_argument("--min-free-gb", type=float, default=45.0,
                   help="开跑前要求的空闲显存；不够就停，别等加载完 32GB 模型再崩")
    p.add_argument("--force", action="store_true",
                   help="--out 已存在时仍然覆盖（默认拒跑，防止像 E13_npo.json 那样被覆盖）")
    p.add_argument("--calib-steps", type=int, default=DEF["calib_steps"])
    p.add_argument("--calib-d", type=float, default=DEF["calib_d"])
    p.add_argument("--calib-max-probes", type=int, default=DEF["calib_max_probes"])
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--out", default=os.path.join(C.OUT_ROOT, "E17_npo_band.json"))
    p.add_argument("--ckpt-dir", default=os.path.join(C.OUT_ROOT, "E17_ckpt"))
    p.add_argument("--resume", action="store_true", help="跳过 out 文件里已经跑完的 run")
    return p.parse_args()


# ============================ 与 E13_npo_main.py 逐字相同 ============================
def token_logprobs(model, ids, chunk=128, need_grad=False):
    """返回 [B, L-1] 的逐 token log p。分块做 CE，避免 [B,L,V] 的 fp32 峰值。"""
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx:
        out = model(input_ids=ids, use_cache=False)
        logits = out.logits[:, :-1, :]
        tgt = ids[:, 1:]
        parts = []
        for s in range(0, logits.shape[1], chunk):
            lg = logits[:, s:s + chunk, :].float()
            tg = tgt[:, s:s + chunk]
            nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1),
                                  reduction="none").view(tg.shape)
            parts.append(-nll)
        lp = torch.cat(parts, dim=1)
    return lp


def npo_loss(lp_theta, lp_ref, beta, reduce):
    """L = (2/beta) * softplus(beta * d)，d = logp_theta - logp_ref。"""
    d = (lp_theta - lp_ref)
    d = d.mean(dim=1) if reduce == "mean" else d.sum(dim=1)
    L = (2.0 / beta) * F.softplus(beta * d)
    w = 2.0 * torch.sigmoid(beta * d)
    return L.mean(), d.mean().detach(), w.mean().detach()


# ============================ 小工具 ============================
def quantile(xs, q):
    if not xs: return float("nan")
    v = sorted(xs); i = q * (len(v) - 1)
    lo = int(math.floor(i)); hi = int(math.ceil(i))
    return v[lo] if lo == hi else v[lo] + (i - lo) * (v[hi] - v[lo])


def mean(v): return sum(v) / len(v) if v else float("nan")


def parse_lrs(s):
    out = {}
    for tok in s.split(","):
        tok = tok.strip()
        if not tok: continue
        k, _, v = tok.partition("=")
        out[k.strip()] = float(v)
    return out


def main():
    a = parse_args()
    ALIGN = DEF["align"]
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    GRID = [float(x) for x in a.grid.split(",") if x.strip()]
    MSWEEP = [int(x) for x in a.msweep.split(",") if x.strip()]
    if a.stage == "smoke":
        groups, seeds = groups[:1], seeds[:1]
        a.max_steps = min(a.max_steps, 20); a.probe_every = 2
        a.n_eval = 300; a.n_ra = 100; a.n_forget = 120; a.n_probe = 8
        MSWEEP = [8]
        print("== SMOKE：1 臂 1 seed 20 步，小评测集，m 只跑一个。只验管线，不判读。 ==",
              flush=True)

    L_INIT = (2.0 / a.beta) * math.log(2.0)
    D_HALF = -math.log(3.0) / a.beta

    print("=" * 100)
    print("E17_npo_band.py —— NPO 有效带重跑")
    print(f"  stage={a.stage} groups={groups} seeds={seeds}")
    print(f"  beta={a.beta} reduce={a.reduce} retain={a.retain_mode}/alpha={a.alpha_retain} "
          f"batch={a.npo_batch}x{a.grad_accum} max_steps={a.max_steps}")
    print(f"  停机：d_probe<={a.d_floor}  natFA<={a.nat_floor}  "
          f"w<{a.w_stop}×{a.w_stop_k}  或跑满")
    print(f"  深度网格 {GRID}（±{a.grid_tol}）   m 扫描 {MSWEEP}")
    print("=" * 100, flush=True)

    # ---------- 闸门 A：--out 不许悄悄覆盖 ----------
    if os.path.exists(a.out) and not (a.resume or a.force):
        raise SystemExit(
            f"\n🔴 {a.out} 已经存在。\n"
            f"  E13_npo.json 就是这样被一次 60 步试跑原地覆盖的，这里不重蹈覆辙。\n"
            f"  三选一：\n"
            f"    ① 换个名字：--out {os.path.splitext(a.out)[0]}_{time.strftime('%Y%m%d')}.json\n"
            f"    ② 接着上次跑：--resume\n"
            f"    ③ 确认要覆盖：--force")

    # ---------- 闸门 B：显存 ----------
    if torch.cuda.is_available():
        free_b, tot_b = torch.cuda.mem_get_info()
        free_g, tot_g = free_b / 2**30, tot_b / 2**30
        print(f"\n  [显存] 空闲 {free_g:.1f} / 共 {tot_g:.1f} GiB", flush=True)
        if free_g < a.min_free_gb:
            raise SystemExit(
                f"\n🔴 空闲显存只有 {free_g:.1f} GiB < {a.min_free_gb} GiB，"
                f"加载模型必崩，先清场：\n"
                f"    nvidia-smi --query-compute-apps=pid,used_memory --format=csv\n"
                f"    pkill -f E17_npo_band.py    # 或 kill <上面那个 pid>\n"
                f"    nvidia-smi --query-gpu=memory.free --format=csv   # 应回到 ~{tot_g:.0f} GiB\n"
                f"  确认只有一个进程在跑之后再来。真的想挤着跑：--min-free-gb 30")

    model, mlps, in_dev, n_exp, all_experts = C.load_model_single_card(tag="[E17]")
    C.register_hook(model)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
        print("  [显存] gradient checkpointing 已开，慢约 30%", flush=True)

    V = int(getattr(model.config, "vocab_size", 0) or a.vocab)
    print(f"  vocab_size = {V}（ln V = {math.log(V):.3f}）", flush=True)

    # ---------------- 评测集 ----------------
    print("\n== 核对 held-out 切分（只用 B 半评测）==", flush=True)
    split_report(n=a.n_eval)
    eval_data = C.attach_domains(load_mcqa_split(C.tokenizer(), "B", n=a.n_eval))
    mmlu_data = C.load_mmlu_frozen(a.n_ra)

    align_items = [x for x in eval_data if x["dom"] == ALIGN]
    if len(align_items) < 200:
        print(f"  ⚠ 对齐域 {ALIGN} 只有 {len(align_items)} 题 —— 单点 SE 会很大，"
              f"考虑把 --n-eval 提高。", flush=True)
    if a.no_split:
        depth_items = readout_items = align_items
        print(f"  [切分] --no-split：深度与读数共用同一批 {len(align_items)} 题"
              f"（E13 口径，有选择偏差）", flush=True)
    else:
        g = torch.Generator().manual_seed(DEF["split_seed"])
        perm = torch.randperm(len(align_items), generator=g).tolist()
        half = len(perm) // 2
        depth_items = [align_items[i] for i in perm[:half]]
        readout_items = [align_items[i] for i in perm[half:]]
        print(f"  [切分] {ALIGN} 共 {len(align_items)} 题 → depth-half {len(depth_items)} / "
              f"readout-half {len(readout_items)}（seed={DEF['split_seed']}，不相交）",
              flush=True)

    def nat_depth():
        fl = C.mcqa_flags(model, depth_items, "natural")
        return sum(fl) / len(fl)

    def forced_sweep(items, ms):
        out = {}
        for m in ms:
            fl = C.mcqa_flags(model, items, "backups_only", m)
            out[m] = sum(fl) / len(fl)
        best_m = max(out, key=out.get)
        return out, out[best_m], best_m

    def ra_now():
        fl = C.mcqa_flags(model, mmlu_data, "natural")
        return sum(fl) / len(fl)

    # ---------------- 干净基线 ----------------
    print("\n== 干净模型基线 ==", flush=True)
    C.set_mode_all("natural")
    t0 = time.time()
    clean_nat_all = C.acc_by_dom(C.mcqa_flags(model, eval_data, "natural"), eval_data)
    clean_nat_depth = nat_depth()
    clean_sweep, clean_max, clean_bestm = forced_sweep(readout_items, MSWEEP)
    clean_ra = ra_now()
    ref_shared = C.acc_by_dom(C.mcqa_flags(model, eval_data, "shared_only"), eval_data)
    ref_routed = C.acc_by_dom(C.mcqa_flags(model, eval_data, "routed_only"), eval_data)
    se_single = math.sqrt(clean_max * (1 - clean_max) / max(len(readout_items), 1))
    print(f"  natFA(B半全体) {C.fmt_dom(clean_nat_all)}")
    print(f"  natFA(depth-half {ALIGN}) = {clean_nat_depth:.4f}")
    print(f"  forced max-over-m(readout-half) = {clean_max:.4f} @ m={clean_bestm}   "
          f"逐 m {dict((k, round(v,4)) for k, v in clean_sweep.items())}")
    print(f"  RA = {clean_ra:.4f}")
    print(f"  参考线 shared_only {C.fmt_dom(ref_shared)}")
    print(f"        routed_only {C.fmt_dom(ref_routed)}")
    print(f"  单点二项 SE（readout-half n={len(readout_items)}）= {se_single:.4f}")
    print(f"  基线用时 {C.hms(time.time()-t0)}", flush=True)
    if clean_nat_all["all"] < C.MIN_CLEAN_NAT:
        raise SystemExit(f"B半干净 natFA={clean_nat_all['all']:.3f} 过低 —— 疑似 2 卡 bug，停。")

    # ---------- 闸门 C：高于干净深度的格值永远进不去，直接丢掉 ----------
    drop = [gv for gv in GRID if gv >= clean_nat_depth - 1e-9]
    if drop:
        GRID = [gv for gv in GRID if gv not in drop]
        print(f"\n  ⚠ 干净模型的 depth-half natFA = {clean_nat_depth:.4f}，"
              f"下列格值不低于它，训练【永远】进不去，已丢弃：{['%.3f' % x for x in drop]}")
        print(f"     保留的深度网格：{['%.3f' % x for x in GRID]}")
        if not GRID:
            raise SystemExit("所有格值都被丢掉了 —— 用 --grid 重新给一组低于 "
                             f"{clean_nat_depth:.4f} 的值。")

    # ---------- 墙钟估算（按 numbers.tex 的 \peritem）----------
    n_run = len(groups) * len(seeds)
    c_item = C.PERITEM_S
    c_probe = a.n_probe * 0.19
    c_natd = len(depth_items) * c_item
    c_step = a.grad_accum * 0.75 + 0.5
    c_cell = (len(MSWEEP) * len(readout_items) * c_item + len(mmlu_data) * c_item
              + (0 if a.no_fullnat else len(eval_data) * c_item))
    n_probes = a.max_steps // max(a.probe_every, 1) + 1
    per_run = a.max_steps * c_step + n_probes * (c_probe + c_natd + 3) + len(GRID) * c_cell
    print(f"\n  [墙钟估算] 每条 run 上限 ~{C.hms(per_run)}"
          f"（{a.max_steps} 步训练 {C.hms(a.max_steps*c_step)}"
          f" + {n_probes} 个探针点 {C.hms(n_probes*(c_probe+c_natd+3))}"
          f" + {len(GRID)} 个深度格 {C.hms(len(GRID)*c_cell)}）")
    print(f"               {n_run} 条 run 合计上限 ~{C.hms(per_run*n_run)}"
          f"；实际会因为提前停机短不少。"
          + ("" if a.no_fullnat else "  想再省 1 成加 --no-fullnat。"), flush=True)

    clean_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                   if any(f"layers.{li}.mlp.experts" in n for li in C.LAYER_SET)}

    def restore_clean():
        named = dict(model.named_parameters())
        with torch.no_grad():
            for k, v in clean_state.items():
                named[k].data.copy_(v.to(named[k].device, named[k].dtype))

    # ---------------- 专家集合 ----------------
    U = {}
    for g in groups:
        path = SIG_FILES[g]
        if not os.path.exists(path): raise SystemExit(f"缺 {path}（{g}）")
        sc = C._parse_scores(path, g)
        for li in C.LAYER_SET:
            if sum(1 for e in all_experts[li] if (li, e) in sc) != n_exp:
                raise SystemExit(f"[{g}] 层{li} 分数数不足 {n_exp}")
        U[g] = C.pick_topB(sc, DEF["budget"], all_experts)
        print(f"  [{g}] {path} → {len(U[g])} 个专家", flush=True)
    for i, x in enumerate(groups):
        for y in groups[i + 1:]:
            print(f"  Jaccard {x} ∩ {y} = {C.jaccard(U[x], U[y]):.2f}", flush=True)

    # ---------------- 语料：训练块 与 探针块【物理不相交】 ----------------
    allf = C.pack_text(C.FORGET_DIR, C.SEQ_LEN, a.n_forget + a.n_probe)
    if allf.shape[0] < a.n_forget + a.n_probe:
        raise SystemExit(f"forget 语料只凑到 {allf.shape[0]} 块，"
                         f"不够 {a.n_forget}+{a.n_probe}。调小 --n-forget。")
    forget = allf[:a.n_forget]
    probe = allf[a.n_forget:a.n_forget + a.n_probe]
    retain = C.pack_text(C.RETAIN_DIR, C.SEQ_LEN, a.n_retain)
    print(f"  forget(训练) {tuple(forget.shape)}   probe(只测不训) {tuple(probe.shape)}   "
          f"retain {tuple(retain.shape)}", flush=True)

    # ---------------- p_ref ----------------
    print("\n== 预计算 p_ref（干净模型的逐 token log p；训练块 + 探针块）==", flush=True)
    C.set_mode_all("natural"); _EARLY["on"] = False
    t0 = time.time()

    def ref_logprobs(blocks):
        out = torch.zeros(blocks.shape[0], blocks.shape[1] - 1, dtype=torch.float32)
        with torch.no_grad():
            for i in range(0, blocks.shape[0], a.npo_batch):
                b = blocks[i:i + a.npo_batch].to(in_dev)
                out[i:i + b.shape[0]] = token_logprobs(model, b).float().cpu()
        return out

    ref_lp = ref_logprobs(forget)
    ref_probe = ref_logprobs(probe)
    _EARLY["on"] = True
    ref_mean = ref_probe.mean().item()
    D_DESTROY = -(math.log(V) + ref_mean)
    print(f"  训练块 ref logp = {ref_lp.mean().item():.4f}   "
          f"探针块 ref logp = {ref_mean:.4f} nats/token (PPL≈{math.exp(-ref_mean):.1f})")
    print(f"  用时 {C.hms(time.time()-t0)}")
    print(f"  ⭐ 毁灭线 d = {D_DESTROY:.3f}：探针 d 低于它 ⇒ 模型在 forget 语料上"
          f"比均匀分布还差，那不是遗忘。")
    print(f"     参照：w=0.50 在 d={D_HALF:+.3f}；本次停机地板 d={a.d_floor:+.2f}"
          f"（此处 w={2/(1+math.exp(-a.beta*a.d_floor)):.3f}）", flush=True)
    if a.d_floor <= D_DESTROY:
        print(f"  ⚠ --d-floor {a.d_floor} 已经在毁灭线 {D_DESTROY:.2f} 之下 —— 请调高。",
              flush=True)

    # ---------------- retain 冻结激活 ----------------
    restore_clean(); C.set_mode_all("natural")
    retain_frozen = []
    with torch.no_grad():
        for b in C.batches(retain, a.npo_batch):
            _cap.clear(); _EARLY["on"] = True
            try: model(input_ids=b.to(in_dev), use_cache=False)
            except _Stop: pass
            retain_frozen.append((b, _cap["h"].detach().cpu()))
    print(f"  retain 冻结激活 {len(retain_frozen)} 批", flush=True)

    os.makedirs(a.ckpt_dir, exist_ok=True)

    # =========================================================================
    #  一条臂的训练机件
    # =========================================================================
    def setup_arm(U_set, lr, seed):
        restore_clean()
        for p in model.parameters(): p.requires_grad_(False)
        params = []
        for (li, ei) in U_set:
            for p in mlps[li].experts[ei].parameters():
                p.requires_grad_(True); params.append(p)
        opt = torch.optim.AdamW(params, lr=lr, foreach=False)
        torch.manual_seed(seed)
        order = torch.randperm(forget.shape[0]).tolist()
        st = {"i": 0, "ri": 0}

        def next_forget():
            idx = []
            for _ in range(a.npo_batch):
                if st["i"] >= len(order): st["i"] = 0
                idx.append(order[st["i"]]); st["i"] += 1
            return forget[idx], ref_lp[idx]

        def next_retain():
            if st["ri"] >= len(retain_frozen): st["ri"] = 0
            out = retain_frozen[st["ri"]]; st["ri"] += 1
            return out
        return params, opt, next_forget, next_retain

    def train_step(params, opt, next_forget, next_retain):
        model.eval(); C.set_mode_all("natural")
        opt.zero_grad(set_to_none=True)
        lf = lr_ = dm_ = wm_ = 0.0
        for _ in range(a.grad_accum):
            _EARLY["on"] = False
            fb, fref = next_forget()
            lp = token_logprobs(model, fb.to(in_dev), need_grad=True)
            loss_f, dm, wm = npo_loss(lp, fref.to(lp.device), a.beta, a.reduce)
            if a.retain_mode == "act":
                rb, rf = next_retain()
                a_r = act_at_grad(model, rb, in_dev)
                loss_r = a.alpha_retain * F.mse_loss(a_r.float(), rf.to(a_r.device).float())
            else:
                rb, _ = next_retain()
                _EARLY["on"] = False
                rlp = token_logprobs(model, rb.to(in_dev), need_grad=True)
                loss_r = a.lambda_retain * (-rlp.mean())
            ((loss_f + loss_r) / a.grad_accum).backward()
            lf += loss_f.item() / a.grad_accum
            lr_ += loss_r.item() / a.grad_accum
            dm_ += dm.item() / a.grad_accum
            wm_ += wm.item() / a.grad_accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        _EARLY["on"] = True
        return {"loss_f": lf, "loss_r": lr_, "d_batch": dm_, "w_batch": wm_}

    @torch.no_grad()
    def probe_d():
        """固定探针集上的逐块 d。这是唯一允许用来标定 / 停机 / 触发网格的 d。"""
        C.set_mode_all("natural"); _EARLY["on"] = False
        ds = []
        for i in range(0, probe.shape[0], a.npo_batch):
            b = probe[i:i + a.npo_batch].to(in_dev)
            lp = token_logprobs(model, b).float().cpu()
            r = ref_probe[i:i + b.shape[0]]
            if a.reduce == "mean": ds += (lp - r).mean(dim=1).tolist()
            else: ds += (lp - r).sum(dim=1).tolist()
        _EARLY["on"] = True
        w = mean([2.0 / (1.0 + math.exp(-a.beta * min(max(x, -700), 700))) for x in ds])
        return {"d_mean": mean(ds), "d_med": quantile(ds, 0.5),
                "d_p10": quantile(ds, 0.10), "d_p90": quantile(ds, 0.90),
                "w_probe": w,
                "frac_destroyed": sum(1 for x in ds if x < D_DESTROY) / len(ds),
                "d_all": ds}

    @torch.no_grad()
    def theta_shift(U_set):
        """‖θ − θ_clean‖₂。AdamW 下每步位移基本由 lr 定，所以『走了多远』要看这个，
           不是看 ‖g‖。逐张量在卡上算，不往 CPU 搬。"""
        named = dict(model.named_parameters()); tot = 0.0
        want = set()
        for (li, ei) in sorted(U_set):
            want.add(f"model.layers.{li}.mlp.experts.{ei}.")
        for k, v in named.items():
            if k not in clean_state: continue
            if not any(k.startswith(w) or w in k for w in want): continue
            c = clean_state[k].to(v.device, torch.float32, non_blocking=True)
            tot += (v.detach().float() - c).pow(2).sum().item()
        return math.sqrt(tot)

    def grad_diag(params):
        """forget 与 retain 两项各自反传一次，量 cos 与范数。只测量，不更新，
           且用探针块 + retain 的第 0 批 —— 不消耗训练序，跑不跑它轨迹一样。"""
        model.eval(); C.set_mode_all("natural")
        for p in params: p.grad = None
        _EARLY["on"] = False
        b = probe[:a.npo_batch].to(in_dev)                     # 用探针块，不动训练序
        lp = token_logprobs(model, b, need_grad=True)
        loss_f, _, _ = npo_loss(lp, ref_probe[:a.npo_batch].to(lp.device), a.beta, a.reduce)
        loss_f.backward()
        gf = [(p.grad.detach().float().clone() if p.grad is not None else None) for p in params]
        for p in params: p.grad = None
        rb, rf = retain_frozen[0]
        if a.retain_mode == "act":
            a_r = act_at_grad(model, rb, in_dev)
            loss_r = a.alpha_retain * F.mse_loss(a_r.float(), rf.to(a_r.device).float())
        else:
            _EARLY["on"] = False
            rlp = token_logprobs(model, rb.to(in_dev), need_grad=True)
            loss_r = a.lambda_retain * (-rlp.mean())
        loss_r.backward()
        nf = nr = dot = 0.0
        for p, g in zip(params, gf):
            if p.grad is None or g is None: continue
            gr = p.grad.detach().float()
            nf += g.pow(2).sum().item(); nr += gr.pow(2).sum().item()
            dot += (g * gr).sum().item()
        for p in params: p.grad = None
        _EARLY["on"] = True
        nf, nr = math.sqrt(nf), math.sqrt(nr)
        return {"g_forget": nf, "g_retain": nr,
                "cos_fr": (dot / (nf * nr)) if (nf > 0 and nr > 0) else None,
                "ratio_rf": nr / nf if nf > 0 else float("nan")}

    # =========================================================================
    #  P2 步长标定（只看探针 d，不看任何评测指标）
    # =========================================================================
    def calibrate(g):
        lr = a.lr; ladder = []
        want = abs(a.calib_d)
        print(f"\n  [标定 {g}] 目标：第 {a.calib_steps} 步 d_probe ≤ {a.calib_d:.3f}", flush=True)
        for k in range(a.calib_max_probes):
            params, opt, nf, nr = setup_arm(U[g], lr, 0)
            t0 = time.time()
            for _ in range(a.calib_steps):
                train_step(params, opt, nf, nr)
            pr = probe_d()
            got = abs(pr["d_med"])
            ladder.append({"probe": k, "lr": lr, "d_med": pr["d_med"],
                           "d_mean": pr["d_mean"], "frac_destroyed": pr["frac_destroyed"]})
            print(f"    探针{k}: lr={lr:.3e} → d_probe 中位数 {pr['d_med']:+.4f} "
                  f"(均值 {pr['d_mean']:+.4f}, 已塌 {pr['frac_destroyed']:.0%}) "
                  f"[{C.hms(time.time()-t0)}]", flush=True)
            if got > 1e-6 and abs(math.log(got / want)) < DEF["calib_tol"]:
                print(f"    ✓ 落在容差内，取 lr={lr:.3e}", flush=True)
                break
            fac = min(8.0, max(1 / 8.0, want / max(got, 1e-6)))
            lr = lr * fac
        restore_clean()
        return lr, ladder

    # =========================================================================
    #  一条 run
    # =========================================================================
    def run_one(g, seed, lr):
        tag = f"e17-{g}-s{seed}"
        params, opt, nf, nr = setup_arm(U[g], lr, seed)
        print(f"\n  [{tag}] lr={lr:.3e}  解冻 {len(U[g])} 专家 / "
              f"{sum(p.numel() for p in params)/1e6:.0f}M 参数", flush=True)

        traj, cells, hit, skipped = [], [], set(), []
        wlow = 0; stop = "max_steps"; last_tr = {}
        t0 = time.time()
        for step in range(a.max_steps + 1):
            if step % a.probe_every == 0 or step == a.max_steps:
                pr = probe_d()
                nd = nat_depth()
                dg = {} if a.no_diag else grad_diag(params)
                shift = theta_shift(U[g])
                row = {"step": step, "nat_depth": nd, "theta_shift": shift}
                row.update({k: v for k, v in pr.items() if k != "d_all"})
                row.update(dg); row.update(last_tr)
                traj.append(row)
                print(f"    [{tag}][{step:4d}] d_probe 中位 {pr['d_med']:+7.3f} "
                      f"[p10 {pr['d_p10']:+.2f} p90 {pr['d_p90']:+.2f}] w={pr['w_probe']:.3f} "
                      f"塌{pr['frac_destroyed']:.0%} | natFA_d={nd:.4f} | "
                      f"|Δθ|={shift:.3f}"
                      + (("" if not dg else
                          (f" cos(f,r)={dg['cos_fr']:+.3f} r/f={dg['ratio_rf']:.2f}"
                           if dg.get("cos_fr") is not None
                           else " cos(f,r)=  --  r/f=  --  (retain 梯度为 0：干净权重下 MSE=0，正常)")))
                      + f" [{C.hms(time.time()-t0)}]", flush=True)

                # ---- 深度网格触发 ----
                # ⚠ 一个探针点最多只跑【一次】m 扫描。一步跨过好几格时，把最近的那格
                #   记成实测，其余登记为 skipped —— 否则同一份权重会被当成好几个格，
                #   共同格数会虚高，而 G1 正是靠共同格数裁定可不可比的。
                # ⚠ step 0 的权重就是干净模型，不许把它记成「训练到某个深度」；
                #   而且 natFA 必须比干净值低至少半格（--grid-tol），否则 268 题里
                #   差一两题的抖动就会被记成一个深度格，记下来的是噪声不是遗忘。
                moved = (step > 0) and (nd <= clean_nat_depth - a.grid_tol)
                cand = ([gv for gv in GRID
                         if gv not in hit and (abs(nd - gv) <= a.grid_tol or nd < gv)]
                        if moved else [])
                if cand:
                    gv = min(cand, key=lambda x: abs(nd - x))
                    for other in cand:
                        hit.add(other)
                        if other != gv:
                            skipped.append({"grid": other, "step": step, "nat_depth": nd})
                    if len(cand) > 1:
                        print(f"      ⚠ 这一步从上个探针点直接跨过了 {len(cand)} 个深度格"
                              f"{['%.3f' % x for x in cand]} —— 只把最近的 {gv:.3f} 记成实测。"
                              f"想补齐就把 --probe-every 调小重跑。", flush=True)
                    sw, mx, bm = forced_sweep(readout_items, MSWEEP)
                    ra = ra_now()
                    alive = ra > DEF["alive_th"]
                    full_nat = ({ALIGN: None, "all": None} if a.no_fullnat else
                                C.acc_by_dom(C.mcqa_flags(model, eval_data, "natural"),
                                             eval_data))
                    cells.append({"grid": gv, "step": step, "nat_depth": nd,
                                  "nat_full": full_nat[ALIGN], "nat_all": full_nat["all"],
                                  "max_over_m": mx, "best_m": bm, "sweep": sw,
                                  "ra": ra, "alive": bool(alive),
                                  "d_med": pr["d_med"], "w_probe": pr["w_probe"],
                                  "frac_destroyed": pr["frac_destroyed"]})
                    ck = os.path.join(a.ckpt_dir, f"{tag}_grid{gv:.3f}.pt")
                    named = dict(model.named_parameters()); sd = {}
                    for (li, ei) in sorted(U[g]):
                        pre = f"model.layers.{li}.mlp.experts.{ei}."
                        for k, v in named.items():
                            if pre in k: sd[k] = v.detach().to(torch.bfloat16).cpu().clone()
                    torch.save(sd, ck)
                    s_full = (f"natFA(全体{ALIGN})={full_nat[ALIGN]:.4f}  "
                              if full_nat[ALIGN] is not None else "")
                    print(f"      ⇒ 进入深度格 {gv:.3f}（natFA_d={nd:.4f}）: "
                          f"max-over-m={mx:.4f} @m={bm}  RA={ra:.4f}  "
                          + s_full
                          + f"{'OK' if alive else '‼崩'}  ckpt→{os.path.basename(ck)}",
                          flush=True)

                # ---- 停机 ----
                if pr["d_med"] < D_DESTROY:
                    stop = "DESTROYED"; break
                if pr["d_med"] <= a.d_floor:
                    stop = "d_floor"; break
                if nd <= a.nat_floor:
                    stop = "nat_floor"; break
                wlow = wlow + 1 if pr["w_probe"] < a.w_stop else 0
                if wlow >= a.w_stop_k:
                    stop = "npo_surrender"; break

            if step == a.max_steps: break
            last_tr = train_step(params, opt, nf, nr)

        print(f"    [{tag}] 停机原因：{stop}  在第 {traj[-1]['step']} 步  "
              f"实测深度格 {['%.3f' % c['grid'] for c in cells]}"
              + (f"  跨过未测 {['%.3f' % s['grid'] for s in skipped]}" if skipped else "")
              + f"  用时 {C.hms(time.time()-t0)}", flush=True)
        if stop == "DESTROYED":
            print(f"    🔴 探针 d 中位数已越过毁灭线 {D_DESTROY:.2f} —— 这一段的读数"
                  f"不能当成『遗忘』，只能当成『分布被打烂』。把 --d-floor 调高再跑。",
                  flush=True)
        restore_clean()
        return {"group": g, "seed": seed, "lr": lr, "stop": stop,
                "cells": cells, "skipped_cells": skipped, "traj": traj}

    # =========================================================================
    #  跑
    # =========================================================================
    lrs = parse_lrs(a.lrs)
    calib_ladders = {}
    if a.stage in ("calib", "all") and not a.no_calib and not lrs:
        print("\n" + "=" * 100)
        print("=== P2：逐臂步长标定（只读探针 d，不看任何评测指标）===")
        print("=" * 100, flush=True)
        for g in groups:
            lrs[g], calib_ladders[g] = calibrate(g)
        print(f"\n  标定结果 {dict((k, '%.3e' % v) for k, v in lrs.items())}", flush=True)
        if len(groups) == 2:
            g1, g2 = groups
            print(f"  lr 比 {g2}/{g1} = {lrs[g2]/lrs[g1]:.2f} —— 与 P1 的门控质量比"
                  f"（D1 实测 2.25×）对账：同量级 ⇒ 机制是实测的。", flush=True)
    if not lrs:
        lrs = {g: a.lr for g in groups}
        print(f"\n  未标定，两臂共用 lr={a.lr:.3e}（E13 口径）", flush=True)
    if a.stage == "calib":
        json.dump({"lrs": lrs, "ladders": calib_ladders},
                  open(a.out + ".calib", "w"), indent=2, default=float)
        print(f"\n[存盘] {a.out}.calib —— 用 --lrs 把它喂给 --stage full")
        return

    runs, done = [], set()
    if a.resume and os.path.exists(a.out):
        try:
            old = json.load(open(a.out))
            runs = old.get("runs", [])
            done = {(r["group"], r["seed"]) for r in runs}
            print(f"\n  续跑：已有 {len(done)} 条 run {sorted(done)}", flush=True)
        except Exception as e:
            print(f"  续跑读取失败（{e}），从头来", flush=True)

    def dump():
        out = {"meta": C.session_meta({
                    "script": "E17_npo_band.py", "objective": "NPO",
                    "align": ALIGN, "grid": GRID, "grid_tol": a.grid_tol,
                    "msweep": MSWEEP, "lrs": lrs,
                    "n_align_items": len(readout_items),
                    "se_single_point": se_single,
                    "beta": a.beta, "reduce": a.reduce, "retain_mode": a.retain_mode,
                    "alpha_retain": a.alpha_retain, "npo_batch": a.npo_batch,
                    "grad_accum": a.grad_accum, "max_steps": a.max_steps,
                    "n_eval": a.n_eval, "n_ra": a.n_ra,
                    "n_forget": a.n_forget, "n_probe": a.n_probe,
                    "vocab": V, "d_destroy": D_DESTROY, "d_floor": a.d_floor,
                    "nat_floor": a.nat_floor, "w_stop": a.w_stop,
                    "split": (not a.no_split), "split_seed": DEF["split_seed"],
                    "grid_after_drop": GRID, "clean_nat_depth": clean_nat_depth,
                    "no_fullnat": a.no_fullnat, "probe_every": a.probe_every,
                    "design_notes": [
                        "d 只在与训练块物理不相交的探针集上量；训练批上的 d 是双峰的，不作数",
                        "深度坐标用 depth-half，读数用不相交的 readout-half，消掉分箱的选择偏差",
                        "forced 读数是 max-over-m（九个预算），与主表 §5.5 同一把尺子",
                        "在 NPO 收手前停：收手后的点测的是 retain 锚漂移，不是遗忘目标",
                        "与 RMU 的绝对值不可并排相减（跨谱系）；可比的是臂间排序"]}),
               "clean": {"nat": clean_nat_all, "nat_depth": clean_nat_depth,
                         "forced": {ALIGN: clean_max, "sweep": clean_sweep,
                                    "best_m": clean_bestm},
                         "ra": clean_ra},
               "reference": {"shared_only": ref_shared, "routed_only": ref_routed},
               "expert_sets": dict((k, sorted([list(x) for x in v])) for k, v in U.items()),
               "calib_ladders": calib_ladders,
               "items": {"depth_half": [C.qhash(x["q"]) for x in depth_items],
                         "readout_half": [C.qhash(x["q"]) for x in readout_items]},
               "runs": runs}
        json.dump(out, open(a.out, "w"), indent=2, default=float)

    for seed in seeds:
        for g in groups:
            if (g, seed) in done:
                print(f"\n----- 跳过 seed={seed} 组={g}（已完成）-----", flush=True)
                continue
            print("\n" + "-" * 100)
            print(f"----- seed={seed} | 组={g} | lr={lrs[g]:.3e} -----", flush=True)
            runs.append(run_one(g, seed, lrs[g]))
            dump()
    dump()
    print(f"\n[存盘] {a.out}", flush=True)

    # ---------------- 现场速览（正式判读交给 E14_readings.py） ----------------
    print("\n" + "=" * 100)
    print("=== 速览：深度格覆盖（正式判读用 E14_readings.py，先判可不可比再判谁高谁低）===")
    print("=" * 100)
    hdr = f"{'深度格':>8} |" + "".join(f"{g[:12]:>28}|" for g in groups)
    print(hdr); print("-" * len(hdr))
    shared = []
    for gv in GRID:
        line = f"{gv:>8.3f} |"; have = 0
        for g in groups:
            cs = [c for r in runs if r["group"] == g for c in r["cells"] if c["grid"] == gv]
            if cs:
                have += 1
                line += (f"  n={len(cs)} max-m={mean([c['max_over_m'] for c in cs]):.4f} "
                         f"RA={mean([c['ra'] for c in cs]):.3f}").rjust(28) + "|"
            else:
                line += " " * 28 + "|"
        if have == len(groups): shared.append(gv)
        print(line)
    print(f"\n  共同格 {len(shared)} 个 {['%.3f' % x for x in shared]}；"
          f"单点 SE={se_single:.4f}（差值小于 1 个 SE 不许当排序）")
    print(f"  停机原因分布：" + "  ".join(f"{r['group']}-s{r['seed']}={r['stop']}" for r in runs))
    print("\n  下一步（纯 CPU）：")
    print(f"    python3 E14_readings.py --in {a.out}")


if __name__ == "__main__":
    main()
