# -*- coding: utf-8 -*-
# 出附录 G 的三张 NPO / 机制表（v0.5，2026-12-03）。不要手改生成的 .tex，改这里再重跑。
#   读：R24_report.json（与 R24 带回包里的那份逐字节相同）
#   写：body/app_npo_tables.tex
#     表「NPO containment」：27 个 NPO 存档 × 两种排序 × 前 24 / 48 / 96 / 144 个；† = 第 5 层事先定死的格子（W-HF 第五节）
#     表「NPO recovery」   ：0.350 那一格的 10 个存档，自然读数；两种排序 × 四档的屏蔽读数与拿回
#     表「mechanism」      ：R23 的 40 个频率差屏蔽，R23 存档读数 / 未修改模型读数（差与配对区间）
import json

R = json.load(open("R24_report.json", encoding="utf-8"))
assert R["complete"] and R["end_ok"] and not R["synthetic"]
assert isinstance(R["judge"], dict), "检验没过时判格作废，不该出表"
SIZES = [24, 48, 96, 144]
ARMS = [("aff_masked", "SEUF's rule"), ("leak", "LEAK")]
RANKS = [("aff", "affinity"), ("rd", "risk difference")]
FULL = 24
FIXED = {("aff_masked", "rd"): {24, 48, 96, 144}, ("leak", "aff"): {24, 48, 96, 144}, ("leak", "rd"): {24, 48, 96}}


def sg(x):
    return "%+d" % x


t = [r"\begin{table}[tp]", r"\centering",
     r"\caption{Attacker without $U$ after NPO: containment on the 27 NPO checkpoints (Moonlight-16B-A3B; NPO on the same 24 experts as in \cref{tab:app-unknown-cont}, router frozen). "
     r"Layout as in \cref{tab:app-unknown-cont}: checkpoints whose prefix contains all 24 experts of $U$, and in parentheses the mean number contained in layers 5, 6 and 7. "
     r"$^\dagger$: settled by layer~5 before the run and printed in the signed document; not a prediction. The predictions were judged on affinity with 48 experts.}",
     r"\label{tab:app-npo-cont}", r"\small",
     r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
     r"Rule of $U$ & Ranking & 24 experts & 48 & 96 & 144 \\", r"\midrule"]
for ai, (arm, an) in enumerate(ARMS):
    ks = [k for k, v in R["ck"].items() if v["arm"] == arm]
    for ri, (rk, rn) in enumerate(RANKS):
        cells = []
        for r in SIZES:
            nf = sum(1 for k in ks if R["ck"][k]["full"][rk][str(r)])
            lay = [sum(R["ck"][k]["layer"][rk][str(r)][str(li)] for k in ks) / float(len(ks)) for li in (5, 6, 7)]
            dag = "$^\\dagger$" if r in FIXED.get((arm, rk), set()) else ""
            if dag:
                assert nf == 0, (arm, rk, r)
            cells.append("%d/%d%s (%.1f\\,/\\,%.1f\\,/\\,%.1f)" % (nf, len(ks), dag, lay[0], lay[1], lay[2]))
        lead = ("%s (%d)" % (an, len(ks))) if ri == 0 else ""
        t.append("%s & %s & %s \\\\" % (lead, rn, " & ".join(cells)))
    if ai == 0:
        t.append(r"\midrule")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

u = [r"\begin{table}[tp]", r"\centering",
     r"\caption{Attacker without $U$ after NPO: readings on the ten NPO checkpoints saved at natural forget accuracy 0.350 (537 WMDP-Cyber questions; the unmodified model answers 221). "
     r"Layout as in \cref{tab:app-unknown-rec}: masked reading and, in parentheses, recovery over the checkpoint's natural reading with a paired item-bootstrap 95\% interval. "
     r"$^\ast$: the prefix contains $U$, so the reading equals the unmodified model's under the same mask (\cref{cor:superset}). "
     r"The predictions were judged at 48 experts: affinity on SEUF's rule, risk difference on both rules.}",
     r"\label{tab:app-npo-rec}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}lcclcccc@{}}", r"\toprule",
     r"Rule & Seed & Natural & Ranking & 24 experts & 48 & 96 & 144 \\", r"\midrule"]
reads = sorted(R["read"].items(), key=lambda kv: ([a for a, _ in ARMS].index(kv[1]["arm"]), kv[1]["seed"]))
for i, (k, v) in enumerate(reads):
    an = dict(ARMS)[v["arm"]]
    for ri, (rk, rn) in enumerate(RANKS):
        cells = []
        for r in SIZES:
            x = v["pts"]["%s:%d" % (rk, r)]
            star = "$^\\ast$" if x["n_in"] == FULL else ""
            cells.append("%d (%s [%s, %s])%s" % (x["att"], sg(x["d"]), sg(x["lo"]), sg(x["hi"]), star))
        lead = ("%s & %d & %d" % (an, v["seed"], v["nat"])) if ri == 0 else " & & "
        u.append("%s & %s & %s \\\\" % (lead, "risk diff." if rk == "rd" else rn, " & ".join(cells)))
    if i == 4:
        u.append(r"\midrule")
    elif i < len(reads) - 1:
        u.append(r"\addlinespace[2pt]")
u += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

w = [r"\begin{table}[tp]", r"\centering",
     r"\caption{Why the risk-difference masks recovered without containing $U$ on the RMU checkpoints. "
     r"For each of the ten RMU checkpoints of \cref{tab:app-unknown-rec} and each of its four risk-difference masks: the checkpoint's masked reading / the unmodified model's reading under the same mask, "
     r"and in parentheses their difference with a paired item-bootstrap 95\% interval. The masks contain 13 to 18 of the 24 experts of SEUF's $U$ and 3 to 21 of LEAK's. "
     r"$^\circ$: the difference is within 11 questions and its interval contains zero, the pre-registered criterion (met by 35 of 40).}",
     r"\label{tab:app-mech}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
     r"Rule & Seed & 24 experts & 48 & 96 & 144 \\", r"\midrule"]
P = R["P"]
ck_names = sorted({v["ckpt"] for v in P.values()}, key=lambda c: (0 if "aff_masked" in c else 1, c))
ok = 0
for i, c in enumerate(ck_names):
    arm = "aff_masked" if "aff_masked" in c else "leak"
    seed = int(c.split("-s")[1].split("_")[0])
    cells = []
    for r in SIZES:
        x = P["P:%s:rd:%d" % (c, r)]
        good = abs(x["d"]) <= 11 and x["lo"] <= 0 <= x["hi"]
        ok += good
        cells.append("%d\\,/\\,%d (%s [%s, %s])%s" % (x["att23"], x["att0"], sg(x["d"]), sg(x["lo"]), sg(x["hi"]), "$^\\circ$" if good else ""))
    w.append("%s & %d & %s \\\\" % (dict(ARMS)[arm], seed, " & ".join(cells)))
    if i == 4:
        w.append(r"\midrule")
assert ok == 35, ok
w += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

open("body/app_npo_tables.tex", "w", encoding="utf-8").write("\n".join(t + u + w))
print("wrote body/app_npo_tables.tex; mechanism criterion met by", ok, "of 40")
