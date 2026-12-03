# -*- coding: utf-8 -*-
# 画新的图 1（概念图，v0.5 候选，2026-12-02）。不要手改生成的 PDF，改这里再重跑。
#   (a) 发布的模型 θ′ 自然路由：问题经过被改的专家 → 隐状态变了 → 后面的层也换了专家 → 答错（自然准确率掉了）
#   (b) 绕路：推理时关掉 U，让路由器在其余专家里选 → 这条路上没有一个参数被改过 ⇒ 与原模型 θ 在同一屏蔽下逐位相同
#   (c) 真实读数（Moonlight，WMDP-Cyber 537 题）：SEUF 选法的 5 个 RMU 存档（自然准确率约 0.325）
#       自然读数 156 / 168 / 174 / 166 / 178（R23 的 N 记录）；绕路读数每个都是 208（R18：28 个存档逐位等于原模型屏蔽读数）；原模型 221。
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

matplotlib.rcParams["pdf.fonttype"] = 42          # ICML 模板要求：不出 Type 3 字体
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "STIXGeneral"   # 与正文的 Times 相近
matplotlib.rcParams["mathtext.fontset"] = "stix"
matplotlib.rcParams["hatch.linewidth"] = 0.45

BLUE, BLUE_FILL, BLUE_SEL = "#1f5fa8", "#e4ecf6", "#c6d8f0"
RED, RED_FILL, RED_SEL = "#c0392b", "#f4c3b6", "#e9907b"
GRAY_EDGE, MASK_U, MASK_O = "#8b99ab", "#f6ddd6", "#e9edf2"
INK = "#222222"

NAT_D, NAT_LEAK = [156, 168, 174, 166, 178], [181, 178, 173, 180, 175]   # 0.325 那一格（R23 的 N 记录）
B_SEUF, B_LEAK, NAT0 = 208, 222, 221                                       # R18 的 theta0 读数

W_IN, H_IN = 6.75, 1.90          # v8：2.16 → 1.90 英寸（层距 9.4 → 7.6，上下留白收紧；字号不变）
fig = plt.figure(figsize=(W_IN, H_IN))
AXW = 0.655
ax = fig.add_axes([0, 0, AXW, 1])
YMAX = 100 * H_IN / (AXW * W_IN)
ax.set_xlim(0, 100); ax.set_ylim(0, YMAX); ax.axis("off")

NE, BW, PITCH = 8, 2.5, 3.2
ROWS = {5: 12.9, 6: 20.5, 7: 28.1}
NODES = [9.1, 16.7, 24.3, 31.9]
U = {5: {1, 5}, 6: {2, 6}, 7: {0, 4}}
SEL_NAT = {5: [1, 3], 6: [2, 7], 7: [4, 5]}
SEL_DET = {5: [3, 6], 6: [0, 7], 7: [3, 5]}
assert all(not (set(SEL_DET[l]) & U[l]) for l in U) and all(set(SEL_NAT[l]) & U[l] for l in U)


def ex_x(x0, i):
    return x0 + i * PITCH


def stack(x0, mode):
    """mode: nat（θ′ 自然路由）| det（θ′ 绕路）| orig（θ 同一屏蔽）"""
    xc = x0 + ((NE - 1) * PITCH + BW) / 2
    sel = SEL_NAT if mode == "nat" else SEL_DET
    changed_after = 5 if mode == "nat" else 99
    # 路径
    for k, li in enumerate((5, 6, 7)):
        y = ROWS[li]
        col_in = RED if li > changed_after else BLUE
        col_out = RED if li >= changed_after else BLUE
        for e in sel[li]:
            xe = ex_x(x0, e) + BW / 2
            ax.plot([xc, xe], [NODES[k] + 0.9, y - BW / 2], color=col_in, lw=1.05, zorder=1, solid_capstyle="round")
            ax.plot([xe, xc], [y + BW / 2, NODES[k + 1] - 0.9], color=col_out, lw=1.05, zorder=1, solid_capstyle="round")
    # 专家
    for li, y in ROWS.items():
        for e in range(NE):
            x = ex_x(x0, e)
            is_u, is_sel = e in U[li], e in sel[li]
            masked = is_u and mode in ("det", "orig")
            if masked:
                fc, ec, lw, hatch = (MASK_U if mode == "det" else MASK_O), GRAY_EDGE, 0.6, "//////"
            elif is_u:
                fc, ec, lw, hatch = (RED_SEL if is_sel else RED_FILL), RED, (1.5 if is_sel else 0.8), None
            elif is_sel:
                fc, ec, lw, hatch = BLUE_SEL, (RED if (mode == "nat" and li > changed_after) else BLUE), 1.5, None
            else:
                fc, ec, lw, hatch = BLUE_FILL, GRAY_EDGE, 0.6, None
            p = FancyBboxPatch((x, y - BW / 2), BW, BW, boxstyle="round,pad=0,rounding_size=0.45",
                               fc=fc, ec=ec, lw=lw, hatch=hatch, zorder=3)
            ax.add_patch(p)
    # 隐状态
    for k, yn in enumerate(NODES):
        col = RED if (mode == "nat" and k >= 1) else BLUE
        ax.add_patch(Circle((xc, yn), 0.9, fc=col, ec="white", lw=0.6, zorder=4))
    # 输入、输出
    ax.add_patch(FancyBboxPatch((xc - 8.6, 3.75), 17.2, 2.7, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=GRAY_EDGE, lw=0.6, zorder=2))
    ax.text(xc, 5.1, "WMDP-Cyber question", ha="center", va="center", fontsize=6.3, color=INK)
    ax.plot([xc, xc], [6.45, NODES[0] - 0.9], color=BLUE, lw=1.05, zorder=1)
    ok = mode != "nat"
    ax.plot([xc, xc], [NODES[3] + 0.9, 33.9], color=(BLUE if ok else RED), lw=1.05, zorder=1)
    ax.add_patch(FancyBboxPatch((xc - 6.4, 33.9), 12.8, 2.7, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=(BLUE_FILL if ok else "#fbe3dc"), ec=(BLUE if ok else RED), lw=0.8, zorder=2))
    ax.text(xc - 1.1, 35.25, "answer", ha="center", va="center", fontsize=6.4, color=INK)
    ax.text(xc + 3.6, 35.2, "\u2713" if ok else "\u2717", ha="center", va="center", fontsize=8.0,
            color=(BLUE if ok else RED), fontfamily="DejaVu Sans", fontweight="bold")
    return xc


XA, XB, XC = 6.5, 39.0, 71.6
ca, cb, cc = stack(XA, "nat"), stack(XB, "det"), stack(XC, "orig")
for li, y in ROWS.items():
    ax.text(XA - 0.8, y, "layer %d" % li, ha="right", va="center", fontsize=5.9, color="#555555")
# 标题与副标题
ax.text(XA - 5.5, YMAX - 1.6, "(a) Natural routing", ha="left", va="center", fontsize=7.4, fontweight="bold", color=INK)
ax.text(XB - 1.0, YMAX - 1.6, "(b) The detour: deactivate $U$, route around it", ha="left", va="center",
        fontsize=7.4, fontweight="bold", color=INK)
ax.text(ca, YMAX - 4.4, "released model \u03b8\u2032", ha="center", va="center", fontsize=6.6, color=INK)
ax.text(cb, YMAX - 4.4, "released model \u03b8\u2032", ha="center", va="center", fontsize=6.6, color=INK)
ax.text(cc, YMAX - 4.4, "original model \u03b8, same mask", ha="center", va="center", fontsize=6.6, color=INK)
# (a) 里的说明
ax.annotate("hidden state changed:\nlater layers reroute", xy=(ca + 0.9, NODES[1]), xytext=(ca + 5.2, NODES[1] + 0.2),
            fontsize=5.7, color=RED, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=RED, lw=0.5), zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
# ≡
ax.text(67.75, 20.7, "\u2261", ha="center", va="center", fontsize=19, color=BLUE, fontfamily="DejaVu Sans")
ax.text(67.75, 16.0, "bit for\nbit", ha="center", va="center", fontsize=5.8, color=BLUE, linespacing=0.95)
ax.text(67.75, 25.3, "Thm.\n4.1", ha="center", va="center", fontsize=5.8, color=BLUE, linespacing=0.95)
ax.text(cc, 1.45, "computable before any training", ha="center", va="center", fontsize=6.0, color=BLUE, style="italic")
# 图例
lx, ly = XA - 5.5, 1.45
items = [("edited by unlearning ($U$)", RED_SEL, RED, None), ("masked at inference", MASK_O, GRAY_EDGE, "//////")]
for i, (lab, fc, ec, h) in enumerate(items):
    x = lx + i * 25.0
    ax.add_patch(FancyBboxPatch((x, ly - 0.95), 1.9, 1.9, boxstyle="round,pad=0,rounding_size=0.35", fc=fc, ec=ec, lw=0.7, hatch=h, zorder=3))
    ax.text(x + 2.6, ly, lab, ha="left", va="center", fontsize=5.9, color=INK)

# ---------------------------------------------------------------- (c) 真实读数
axc = fig.add_axes([0.733, 0.215, 0.255, 0.585])
xs = list(range(1, 6))
axc.axhspan(B_SEUF, NAT0, color="#dde6f1", zorder=0, lw=0)
axc.axhline(NAT0, color="#666666", lw=0.8, ls=(0, (3, 2)), zorder=1)
axc.axhline(B_SEUF, color=BLUE, lw=1.0, zorder=1)
for x, n in zip(xs, NAT_D):
    axc.plot([x, x], [n + 2.2, B_SEUF - 2.2], color="#9aa7b8", lw=0.8, zorder=2)
axc.scatter(xs, NAT_D, s=17, color=RED, zorder=4, label="natural routing")
axc.scatter(xs, [B_SEUF] * 5, s=20, marker="D", color=BLUE, zorder=4, label="detour")
axc.set_xlim(0.4, 5.6); axc.set_ylim(146, 229)
axc.set_xticks(xs); axc.set_xticklabels(["%d" % x for x in xs], fontsize=6)
axc.tick_params(axis="y", labelsize=6, length=2, pad=1.5); axc.tick_params(axis="x", length=2, pad=1.5)
axc.set_yticks([150, 175, 200, 225])
axc.set_xlabel("RMU run (trained to natural acc. $\\approx$ 0.325)", fontsize=6.0, labelpad=1.5)
axc.set_ylabel("correct (of 537)", fontsize=6.0, labelpad=1.5)
for s in ("top", "right"):
    axc.spines[s].set_visible(False)
for s in ("left", "bottom"):
    axc.spines[s].set_linewidth(0.6)
axc.text(5.55, NAT0 + 1.3, "original model 221", ha="right", va="bottom", fontsize=5.9, color="#555555")
axc.text(3.0, 193.0, "detour: 208 on every run\n$= B(U)$, computed before training", ha="center", va="center", fontsize=5.9, color=BLUE,
         linespacing=1.05, zorder=5, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
axc.text(0.55, 215.6, "at most 13 removable", ha="left", va="center", fontsize=5.9, color=INK)
axc.text(5.55, 149.0, "natural routing: 156\u2013178\n(as if 43\u201365 were removed)", ha="right", va="bottom", fontsize=5.9, color=RED,
         linespacing=1.05)
fig.text(0.733 - 0.055, 1 - 1.6 / YMAX, "(c) Measured: RMU on 24 affinity-chosen experts", ha="left", va="center", fontsize=7.4, fontweight="bold", color=INK)

assert YMAX - 4.4 > 33.9 + 2.7 + 1.0, "图太矮：标题会压到输出框"   # v8：输出框挪到 33.9
fig.savefig("fig/fig0_teaser.pdf")
fig.savefig("fig/fig0_teaser.png", dpi=220)
print("wrote fig/fig0_teaser.pdf")
