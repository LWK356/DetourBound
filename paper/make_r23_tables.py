# -*- coding: utf-8 -*-
# 出附录 G 的两张表（v0.4，2026-12-02）。不要手改生成的 .tex，改这里再重跑。
#   读：R23_report.json（与 R23 带回包里的那份逐字节相同，sha256 099f357e…）
#   写：body/app_unknown_tables.tex
#     表「containment」：28 个存档 × 两种排序 × 前 24 / 48 / 96 / 144 个，包住 U 的存档数，以及第 5、6、7 层平均包住几个
#     表「recovery」   ：0.325 那一格的 10 个存档，自然读数；两种排序 × 四档的屏蔽读数与拿回（配对自助法 95% 区间）
import json

R = json.load(open("R23_report.json", encoding="utf-8"))
assert R["complete"] and R["end_ok"] and not R["synthetic"]
assert isinstance(R["judge"], dict), "检验没过时判格作废，不该出表"
SIZES = [24, 48, 96, 144]
ARMS = [("aff_masked", "SEUF's rule"), ("leak", "LEAK")]
RANKS = [("aff", "affinity"), ("rd", "risk difference")]
FULL = 24


def sg(x):
    return "%+d" % x


# ---------------------------------------------------------------- 表：包含
t = [r"\begin{table}[tp]", r"\centering",
     r"\caption{Attacker without $U$: containment on the 28 checkpoints (Moonlight-16B-A3B; RMU on 24 experts, eight in each of layers 5--7, router frozen). "
     r"The attacker ranks each layer's experts on the released checkpoint and masks the same number from each layer. "
     r"Each cell gives the checkpoints whose prefix contains all 24 experts of $U$, out of the checkpoints of that rule, and in parentheses the mean number of $U$'s experts contained in layers 5, 6 and 7 (eight each). "
     r"The predictions were judged on affinity with 48 experts.}",
     r"\label{tab:app-unknown-cont}", r"\small",
     r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
     r"Rule of $U$ & Ranking & 24 experts & 48 & 96 & 144 \\", r"\midrule"]
for ai, (arm, an) in enumerate(ARMS):
    ks = [k for k, v in R["ck"].items() if v["arm"] == arm]
    for ri, (rk, rn) in enumerate(RANKS):
        cells = []
        for r in SIZES:
            nf = sum(1 for k in ks if R["ck"][k]["full"][rk][str(r)])
            lay = [sum(R["ck"][k]["layer"][rk][str(r)][str(li)] for k in ks) / float(len(ks)) for li in (5, 6, 7)]
            cells.append("%d/%d (%.1f\\,/\\,%.1f\\,/\\,%.1f)" % (nf, len(ks), lay[0], lay[1], lay[2]))
        lead = ("%s (%d)" % (an, len(ks))) if ri == 0 else ""
        t.append("%s & %s & %s \\\\" % (lead, rn, " & ".join(cells)))
    if ai == 0:
        t.append(r"\midrule")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

# ---------------------------------------------------------------- 表：拿回
u = [r"\begin{table}[tp]", r"\centering",
     r"\caption{Attacker without $U$: readings on the ten checkpoints saved at natural forget accuracy 0.325 (537 WMDP-Cyber questions; the unmodified model answers 221). "
     r"\emph{Natural} is the checkpoint's natural reading. Each cell gives the masked reading and, in parentheses, the recovery (masked minus natural reading) with a paired item-bootstrap 95\% interval (10{,}000 resamples). "
     r"$^\ast$: the prefix contains $U$. The predictions were judged on affinity with 48 experts; the risk-difference rows are reported only.}",
     r"\label{tab:app-unknown-rec}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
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

open("body/app_unknown_tables.tex", "w", encoding="utf-8").write("\n".join(t + u))
print("wrote body/app_unknown_tables.tex")
