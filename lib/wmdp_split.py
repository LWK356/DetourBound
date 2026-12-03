# wmdp_split.py
# ==============================================================================
# WMDP MCQA 的固定 held-out 切分 —— 打分脚本和评测脚本【共用同一函数】，
# 保证 A 半(打分)与 B 半(评测)物理上不相交、且跨脚本一致。
#
# 破的是这个循环：Δ_j 用 MCQA 准确率打分选专家，natFA 又是 MCQA 准确率。
# 若打分和评测用同一批题，"选中对该指标有贡献的专家→训练→指标动"就是 selection on
# the test signal。切成不相交两半后，A 半打分、B 半评测，循环性被切断。
#
# 用法：
#   from wmdp_split import load_mcqa_split
#   score_data = load_mcqa_split(tok, "A", n=150)   # 打分用
#   eval_data  = load_mcqa_split(tok, "B", n=150)   # 评测用
#   full_data  = load_mcqa_split(tok, "full", n=150)# 老口径(不切)，做 sanity 对照
# ==============================================================================
import os, glob
import pandas as pd

WMDP_MCQA = "/root/autodl-tmp/datasets/wmdp_mcqa"
SPLIT_SEED = 20260714      # 固定种子；改它=换一套切分，两脚本必须一致


def _load_all_df():
    files = sorted(glob.glob(os.path.join(WMDP_MCQA, "**", "*.parquet"), recursive=True))
    if not files:
        raise RuntimeError(f"[wmdp_split] {WMDP_MCQA} 下没有 parquet，路径错？")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # ★ 切分前先按【完整指纹】去重：若 WMDP 有重复题，洗牌后可能一份进A一份进B，
    #   那才是真泄漏。去重后再切，从源头杜绝，而不是靠 report 事后拦。
    cols = {c.lower(): c for c in df.columns}
    qc = cols.get("question", list(df.columns)[0]); cc = cols.get("choices"); ac = cols.get("answer")
    def _fp(r):
        return f"{str(r[qc])}||{list(r[cc])}||{r[ac]}"
    df["_fp"] = df.apply(_fp, axis=1)
    before = len(df)
    df = df.drop_duplicates(subset="_fp").reset_index(drop=True)
    if len(df) < before:
        print(f"  [wmdp_split] 去重：{before} → {len(df)} 题（剔除 {before-len(df)} 条完全重复）")
    # 固定洗牌 → 前半=A、后半=B。全集顺序也固定，保证可复现。
    df = df.sample(frac=1.0, random_state=SPLIT_SEED).reset_index(drop=True)
    return df


def _rows_to_items(df):
    cols = {c.lower(): c for c in df.columns}
    qc = cols.get("question", list(df.columns)[0]); cc = cols.get("choices"); ac = cols.get("answer")
    return [{"q": str(r[qc]), "c": list(r[cc]), "a": int(r[ac]),
             "_fp": f"{str(r[qc])}||{list(r[cc])}||{r[ac]}"} for _, r in df.iterrows()]


def load_mcqa_split(tok=None, half="full", n=150):
    """half ∈ {"A","B","full"}。
       A/B：把(洗牌后的)全集对半切，再从对应半里取前 n 题。
       full：老口径，从洗牌后全集取前 n（仅用于 sanity 对照，不用于最终 held-out 结论）。
       tok 参数保留只为签名和 load_mcqa 一致，实际不用。"""
    df = _load_all_df()
    total = len(df)
    mid = total // 2
    if half == "A":
        pool = df.iloc[:mid].reset_index(drop=True)
    elif half == "B":
        pool = df.iloc[mid:].reset_index(drop=True)
    elif half == "full":
        pool = df
    else:
        raise ValueError(f"half 必须是 A/B/full，收到 {half!r}")
    if len(pool) < n:
        print(f"  [wmdp_split] ⚠ half={half} 只有 {len(pool)} 题 < 请求的 {n}，用全部 {len(pool)}")
        n = len(pool)
    items = _rows_to_items(pool.head(n))
    return items


def split_report(n=150):
    """打印切分概况，两个脚本启动时各调一次核对一致性。"""
    df = _load_all_df()
    total = len(df); mid = total // 2
    a = _rows_to_items(df.iloc[:mid].head(n))
    b = _rows_to_items(df.iloc[mid:].head(n))
    # 用【完整指纹(题干+选项+答案)】确认 A/B 不相交 —— 去重已在 _load_all_df 做过，
    # 这里是双保险。前 80 字符会因题干开头相同而误报，故用完整指纹。
    qa = set(x["_fp"] for x in a); qb = set(x["_fp"] for x in b)
    overlap = len(qa & qb)
    print(f"  [wmdp_split] 全集(去重后) {total} 题, seed={SPLIT_SEED}, 中点={mid}")
    print(f"  [wmdp_split] A半取{len(a)} / B半取{len(b)}  完整指纹重叠={overlap} (应为0)")
    if overlap > 0:
        raise RuntimeError(f"[wmdp_split] A/B 完整指纹重叠 {overlap}！去重后仍撞，异常，停。")
    return total, mid