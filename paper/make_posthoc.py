# 事后（post hoc，未预注册）配对比较：同一层组、同一专家数下，随机顺序与亲和度顺序的屏蔽读数之差
#   差 = 随机的屏蔽读数 − 亲和度的屏蔽读数（> 0：亲和度删得更多）
# 区间：逐题配对自助法 95%，10,000 次，与 R21 / R22 脚本的 boot() 同一写法（二项分布逐次抽样）；
#   种子 = md5("posthoc-aff-vs-rand|层组|专家数") 的前 8 位。需要 Python ≥ 3.12（random.binomialvariate）。
# 输入：data/R21_curves.jsonl、data/R22_curves.jsonl（逐题记录，不随 Overleaf 包发；要重算就把两份放进 data/）
# 输出：posthoc_orders.json（make_fig1.py 读它出附录表）
import json, hashlib, random, sys, os
assert sys.version_info >= (3, 12), "需要 Python 3.12+（random.binomialvariate），否则区间与登记值对不上"

def load(fn):
    rows = {}
    with open(fn, encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            rows[r["id"]] = r
    return rows

def seed_of(*parts):
    return int(hashlib.md5("|".join(str(x) for x in parts).encode("utf-8")).hexdigest()[:8], 16)

def boot(b_ref, b_x, B=10000, seed=0):
    d = [int(x) - int(y) for x, y in zip(b_ref, b_x)]
    n, cp, cm = len(d), d.count(1), d.count(-1)
    rnd = random.Random(seed)
    pp = cp / float(n)
    qm = (cm / float(n - cp)) if n > cp else 0.0
    def binom(k, q):
        return rnd.binomialvariate(k, q) if 0.0 < q < 1.0 else (k if q >= 1.0 else 0)
    bs = []
    for _ in range(B):
        kp = binom(n, pp)
        km = binom(n - kp, qm)
        bs.append(kp - km)
    bs.sort()
    return sum(d), bs[int(0.025 * B)], bs[int(0.975 * B) - 1]

SPEC = {"R21": ("data/R21_curves.jsonl", ["1–3", "3–5", "5–7", "15–17"], [24, 48, 96, 144]),
        "R22": ("data/R22_curves.jsonl", ["1–3", "3–5", "5–7", "15–17", "4–6"], [24, 45, 90, 135])}
out = {}
for run, (fn, groups, sizes) in SPEC.items():
    if not os.path.exists(fn):
        sys.exit("缺 %s：把逐题记录放进 data/ 再跑" % fn)
    rows = load(fn)
    out[run] = {}
    for gk in groups:
        out[run][gk] = {}
        for s in sizes:
            ta = rows["T:%s:aff:%d" % (gk, s)]["bits"]
            tr = rows["T:%s:rand:%d" % (gk, s)]["bits"]
            d, lo, hi = boot(tr, ta, seed=seed_of("posthoc-aff-vs-rand", gk, s))
            out[run][gk][str(s)] = dict(aff=ta.count("1"), rand=tr.count("1"), d=d, lo=lo, hi=hi)
json.dump(out, open("posthoc_orders.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for run in out:
    judged = [(g, s) for g in ["1–3", "3–5", "5–7", "15–17"] for s in SPEC[run][2][1:]]
    ex = [(g, s) for g, s in judged if out[run][g][str(s)]["lo"] > 0 or out[run][g][str(s)]["hi"] < 0]
    print(run, "判格的 12 点里区间不含 0：%d 个" % len(ex), ex)
print("ok")
