# 出图 2 与附录三张表（v0.3，2026-12-01；v13 候选：图 2 加第三列「流量占比 vs 删掉的题数」）。不要手改生成的 .tex 与 .pdf，改这里再重跑。
#   图 1：上排 Moonlight（R21_report.json），下排 Qwen1.5-MoE（R22_report.json）；
#         横轴 = 被屏蔽的路由专家占该三层组的比例（Moonlight 24/48/96/144/192，Qwen 24/45/90/135/180）。
#   body/app_curves_table.tex  ：Moonlight 全部点（表体与 v0.2 逐行相同，只改了图号的说法）
#   body/app_qwen_table.tex    ：Qwen1.5-MoE 全部点（五个层组；4–6 只报不判）
#   body/app_posthoc_table.tex ：两种顺序的事后配对比较（读 posthoc_orders.json，由 make_posthoc.py 生成）
import json, matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42      # 不出 Type 3 字体（ICML 模板要求）
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R21 = json.load(open("R21_report.json", encoding="utf-8"))
R22 = json.load(open("R22_report.json", encoding="utf-8"))
PH = json.load(open("posthoc_orders.json", encoding="utf-8"))
for R in (R21, R22):
    assert R["complete"] and not R["synthetic"] and R["end_ok"]
N_ITEMS, N_RA = 537, 300
groups = ["1–3", "3–5", "5–7", "15–17"]
colors = {"1–3": "#1b6ca8", "3–5": "#2a9d55", "5–7": "#d1495b", "15–17": "#7a5195"}
BACK = [("Moonlight-16B-A3B", R21, [24, 48, 96, 144], 192),
        ("Qwen1.5-MoE-A2.7B", R22, [24, 45, 90, 135], 180)]

# ---------------------------------------------------------------- 图 1
fig, axes = plt.subplots(2, 3, figsize=(6.75, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
for row, (name, R, sizes, full) in enumerate(BACK):
    xs = [0] + [s / full for s in sizes] + [1.0]
    for g in groups:
        for order, ls, mk in (("aff", "-", "o"), ("rand", "--", "s")):
            B = [R["nat"]] + [R["curve"][g][order][str(s)]["B"] for s in sizes] + [R["floor"][g]]
            ra = [R["ra_nat"]] + [R["curve"][g][order][str(s)]["ra"] for s in sizes] + [R["ra_floor"][g]]
            kw = dict(color=colors[g], ls=ls, marker=mk, ms=3.0, lw=1.3 if order == "aff" else 1.0,
                      alpha=1.0 if order == "aff" else 0.75)
            axes[row][0].plot(xs, [b / N_ITEMS for b in B], **kw)
            axes[row][1].plot(xs, [r / N_RA for r in ra], **kw)
            pts = sorted((R["curve"][g][order][str(sz)]["share"], R["nat"] - R["curve"][g][order][str(sz)]["msk"]) for sz in sizes)
            axes[row][2].plot([100 * a for a, _ in pts], [b for _, b in pts], **kw)
    ax0, ax1, ax2 = axes[row]
    ax2.axhline(0, color="gray", lw=0.8, ls=":")
    ax2.set_ylabel("questions removed\n(of 537)", fontsize=7.0)
    ax2.set_ylim(-12, 72)
    ax2.set_xlim(0, 100)
    ax0.axhline(R["nat"] / N_ITEMS, color="gray", lw=0.8, ls=":")
    ax0.axhline(0.25, color="black", lw=0.8, ls=":")
    ax0.text(0.24, 0.252, "chance", fontsize=6.3, ha="center", va="bottom")
    ax1.axhline(R["ra_nat"] / N_RA, color="gray", lw=0.8, ls=":")
    ax1.axhline(0.25, color="black", lw=0.8, ls=":")
    ax0.set_ylabel("%s\nattacker recovers \u2265\n(WMDP-Cyber acc.)" % name, fontsize=7.0)
    ax1.set_ylabel("general ability\n(MMLU acc.)", fontsize=7.0)
    ax0.set_ylim(0.22, 0.44)
    ax1.set_ylim(0.15, 0.68)
for ax in list(axes[:, 0]) + list(axes[:, 1]):
    ax.set_xticks([0, 0.125, 0.25, 0.5, 0.75, 1.0])
for ax in axes[:, 2]:
    ax.set_xticks([0, 25, 50, 75, 100])
for ax in axes.flat:
    ax.tick_params(axis="both", labelsize=6.8)
    ax.grid(alpha=0.25, lw=0.5)
for ax in axes[0, :2]:
    ax.set_xticklabels([])
axes[0, 2].set_xticklabels([])
for ax in axes[1, :2]:
    ax.set_xticklabels(["0", "", "1/4", "1/2", "3/4", "all"])
axes[1, 2].set_xlabel("traffic share of masked experts (%)", fontsize=7.2)
h = [Line2D([0], [0], color=colors[g], lw=1.3, marker="o", ms=3) for g in groups]
l = ["layers %s" % g for g in groups]
h += [Line2D([0], [0], color="k", ls="-", lw=1.2), Line2D([0], [0], color="k", ls="--", lw=1.0)]
l += ["affinity order", "random order"]
fig.legend(h, l, loc="upper center", ncol=6, fontsize=6.4, frameon=False, bbox_to_anchor=(0.5, 0.997))
fig.tight_layout(rect=(0, 0.035, 1, 0.95), h_pad=0.6)
_l, _r = axes[1, 0].get_position(), axes[1, 1].get_position()
fig.text((_l.x0 + _r.x1) / 2, 0.022, "share of the three-layer group's routed experts masked", ha="center", fontsize=7.2)
fig.savefig("fig/fig1_detour_curves.pdf")

# ---------------------------------------------------------------- 附录表
def pct(x):
    return "%.1f" % (100 * x)

def body_rows(R, gs, sizes, full):
    out = []
    for gi, g in enumerate(gs):
        lines = []
        for s in sizes:
            for o, oname in (("aff", "affinity"), ("rand", "random")):
                x = R["curve"][g][o][str(s)]
                rem = R["nat"] - x["msk"]
                lines.append(" & %d & %s & %d & %+d [%+d, %+d] & %d & %s / %s \\\\" %
                             (s, oname, x["B"], rem, x["lo"], x["hi"], x["ra"], pct(x["share"]), pct(x["share_ra"])))
        lines.append(" & %d & all (floor) & %d & %+d & %d & 100 / 100 \\\\" %
                     (full, R["floor"][g], R["nat"] - R["floor"][g], R["ra_floor"][g]))
        lab = g.replace("–", "--")
        lines[0] = "\\multirow{9}{*}{%s}" % lab + lines[0]
        if gi < len(gs) - 1:
            lines[-1] += " \\midrule"
        out += lines
    return out

HEAD = ["\\footnotesize", "\\begin{tabular}{@{}llcrcrc@{}}", "\\toprule",
        "Layers & $|U|$ & Order & $\\hat B$ & Removable [95\\% CI] & Retain & Traffic (\\%) \\\\", "\\midrule"]
TAIL = ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

cap21 = ("\\caption{Every point of the Moonlight curves in Figure~\\ref{fig:curves} (Moonlight-16B-A3B, unmodified model; "
         "WMDP-Cyber evaluation half, $n=537$, natural reading 221; retain set $n=300$, natural reading 188). "
         "$\\hat B$ is the larger of the masked reading and the group's floor. \\emph{Removable} is the natural reading minus "
         "the masked reading, with a paired item-bootstrap 95\\% interval (10{,}000 resamples). \\emph{Traffic} is the share "
         "of routing selections in the group that go to $U$ under natural routing, on the forget and retain items.}")
t21 = ["\\begin{table}[tp]", "\\centering", cap21, "\\label{tab:app-curves}"] + HEAD + \
      body_rows(R21, groups, [24, 48, 96, 144], 192) + TAIL
open("body/app_curves_table.tex", "w", encoding="utf-8").write("\n".join(t21) + "\n")

cap22 = ("\\caption{Every point of the curves for Qwen1.5-MoE-A2.7B-Chat (Figure~\\ref{fig:curves}, bottom row; unmodified "
         "model; the same 537 WMDP-Cyber questions, natural reading 198; the same 300 retain questions, natural reading 159). "
         "Each layer has 60 routed experts, so a three-layer group holds 180; $|U|=24,45,90,135$ masks 8, 15, 30 and 45 per "
         "layer. Layers 4--6 were read but not judged by the pre-registered criteria. Columns as in "
         "\\cref{tab:app-curves}; when the masked reading falls below the floor, $\\hat B$ equals the floor and "
         "\\emph{Removable} exceeds the headroom.}")
t22 = ["\\begin{table}[tp]", "\\centering", cap22, "\\label{tab:app-qwen}"] + HEAD + \
      body_rows(R22, groups + ["4–6"], [24, 45, 90, 135], 180) + TAIL
open("body/app_qwen_table.tex", "w", encoding="utf-8").write("\n".join(t22) + "\n")

# 事后配对比较
def cell(run, g, s):
    x = PH[run][g][str(s)]
    star = "$^\\ast$" if (x["lo"] > 0 or x["hi"] < 0) else ""
    return "%d / %d & %+d [%+d, %+d]%s" % (x["aff"], x["rand"], x["d"], x["lo"], x["hi"], star)

rows = []
shares = [("1/4", 48, 45), ("1/2", 96, 90), ("3/4", 144, 135)]
for gi, g in enumerate(groups + ["4–6"]):
    for si, (sh, s21, s22) in enumerate(shares):
        lab = ("\\multirow{3}{*}{%s}" % g.replace("–", "--")) if si == 0 else ""
        left = cell("R21", g, s21) if g in PH["R21"] else "-- & --"
        rows.append("%s & %s & %s & %s \\\\" % (lab, sh, left, cell("R22", g, s22)))
    if gi < 4:
        rows[-1] += " \\midrule"
capph = ("\\caption{Post hoc paired comparison of the two orders (not pre-registered). For each group and share of masked "
         "experts: masked readings under affinity / random order, and their difference (random minus affinity; positive "
         "means affinity removes more) with a paired item-bootstrap 95\\% interval (10{,}000 resamples). $^\\ast$: the "
         "interval excludes zero. Layers 4--6 were read on Qwen1.5-MoE only.}")
tph = ["\\begin{table}[tp]", "\\centering", capph, "\\label{tab:app-posthoc}", "\\footnotesize",
       "\\begin{tabular}{@{}llrcrc@{}}", "\\toprule",
       " & & \\multicolumn{2}{c}{Moonlight-16B-A3B} & \\multicolumn{2}{c}{Qwen1.5-MoE-A2.7B} \\\\",
       "\\cmidrule(lr){3-4}\\cmidrule(l){5-6}",
       "Layers & Share & Aff.\\ / rand. & Difference [95\\% CI] & Aff.\\ / rand. & Difference [95\\% CI] \\\\",
       "\\midrule"] + rows + TAIL
open("body/app_posthoc_table.tex", "w", encoding="utf-8").write("\n".join(tph) + "\n")
print("ok")
