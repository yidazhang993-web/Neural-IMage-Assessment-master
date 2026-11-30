"""
AVA 测试集效果分析（02 版，新权重）：类别偏好 + 异常案例。
输入：ava_test_predictions.csv       模型预测（根目录，新权重 epoch-75 输出）
      data/test_labels.csv           人工评分分布（无表头，11 列）
      data/AVA_Files/AVA.txt         原始标注（含每图唯一 tag_id）
      data/AVA_Files/tags.txt        tag_id -> 标签名
输出：analysis_by_category02.csv    各类别统计（根目录）
      analysis_anomalies02.csv      预测偏差最大的案例（根目录）
      anomaly_review02/             偏差最大的 30 张原图，按高估/低估分文件夹
运行：python analyze_ava.py
"""

import os
import shutil

import numpy as np
import pandas as pd

SCORES = np.arange(1, 11)


def emd_distance(p, q):
    """单张图的 EMD（Earth Mover's Distance），与 model.py 的 single_emd_loss 一致，r=2。"""
    cdf_diff = np.cumsum(p) - np.cumsum(q)
    return float((np.mean(np.abs(cdf_diff) ** 2)) ** 0.5)


def pearson(x, y):
    """皮尔逊相关系数。"""
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    """斯皮尔曼秩相关：并列值取平均秩（人工均分大量并列，必须如此处理）。"""
    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    return pearson(rx, ry)


def load_data():
    pred = pd.read_csv(os.path.join("csvs", "ava_test_predictions.csv"))
    labels = pd.read_csv("data/test_labels.csv", header=None)
    labels.columns = ["image_num"] + [f"gt_vote_{i}" for i in range(1, 11)]
    labels["image_num"] = labels["image_num"].astype(int)

    # AVA.txt: 序号 图片ID 10列票数 tag_id challenge_id
    ava = pd.read_csv(
        "data/AVA_Files/AVA.txt", sep=r"\s+", header=None,
        usecols=[1, 12, 13], names=["image_num", "tag_id", "challenge_id"],
    )

    # tags.txt: "1 Abstract" 这种格式，标签名里可能带空格
    tag_names = {}
    with open("data/AVA_Files/tags.txt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tid, name = line.split(" ", 1)
            tag_names[int(tid)] = name.strip()

    df = pred.merge(labels, on="image_num", how="inner").merge(ava, on="image_num", how="left")
    df["tag"] = df["tag_id"].map(tag_names)

    gt_probs = df[[f"gt_vote_{i}" for i in range(1, 11)]].to_numpy(dtype=float)
    pred_probs = df[[f"pred_vote_{i}" for i in range(1, 11)]].to_numpy(dtype=float)
    df["gt_mean"] = gt_probs @ SCORES
    df["pred_mean"] = pred_probs @ SCORES
    df["diff"] = df["pred_mean"] - df["gt_mean"]
    return df, gt_probs, pred_probs


def category_table(df, min_n=100):
    rows = []
    for tag, g in df.groupby("tag"):
        if len(g) < min_n:
            continue
        rows.append({
            "tag": tag,
            "n": len(g),
            "pred_mean": g["pred_mean"].mean(),
            "gt_mean": g["gt_mean"].mean(),
            "diff": (g["pred_mean"] - g["gt_mean"]).mean(),
            "pred_std": g["pred_mean"].std(),
            "gt_std": g["gt_mean"].std(),
            "srcc": spearman(g["pred_mean"], g["gt_mean"]),
        })
    return pd.DataFrame(rows).sort_values("pred_mean", ascending=False).reset_index(drop=True)


def main():
    df, gt_probs, pred_probs = load_data()
    print(f"对齐样本: {len(df)}，有类别标签: {df['tag'].notna().sum()}")

    print("\n========== 整体指标 ==========")
    print(f"SRCC={spearman(df['pred_mean'], df['gt_mean']):.4f}  "
          f"PLCC={pearson(df['pred_mean'], df['gt_mean']):.4f}  "
          f"EMD={np.mean([emd_distance(p, q) for p, q in zip(pred_probs, gt_probs)]):.4f}")

    # ---------- 类别偏好 ----------
    cat = category_table(df)
    cat.to_csv(os.path.join("csvs", "analysis_by_category02.csv"), index=False, encoding="utf-8-sig")

    print(f"\n========== 类别偏好（n>=100，共 {len(cat)} 类，按模型打分降序）==========")
    print(f"{'类别':<32}{'n':>6}{'模型分':>9}{'人工分':>9}{'偏差':>8}{'类内SRCC':>10}")
    for _, r in cat.head(15).iterrows():
        print(f"{r['tag']:<32}{int(r['n']):>6}{r['pred_mean']:>9.3f}{r['gt_mean']:>9.3f}"
              f"{r['diff']:>+8.2f}{r['srcc']:>10.3f}")
    print("  ... 尾部 5 类 ...")
    for _, r in cat.tail(5).iterrows():
        print(f"{r['tag']:<32}{int(r['n']):>6}{r['pred_mean']:>9.3f}{r['gt_mean']:>9.3f}"
              f"{r['diff']:>+8.2f}{r['srcc']:>10.3f}")

    print(f"\n类别层面（模型分 vs 人工分）的秩相关: {spearman(cat['pred_mean'], cat['gt_mean']):.4f}")
    print(f"类别打分极差: 模型 {cat['pred_mean'].max() - cat['pred_mean'].min():.3f}  "
          f"人工 {cat['gt_mean'].max() - cat['gt_mean'].min():.3f}")

    # ---------- 黑白 vs 彩色 ----------
    bw = df[df["tag_id"] == 21]
    color = df[df["tag_id"] != 21]
    print("\n========== 黑白 vs 彩色 ==========")
    print(f"黑白 (Black and White): n={len(bw):<6} 模型={bw['pred_mean'].mean():.3f}  "
          f"人工={bw['gt_mean'].mean():.3f}  偏差={bw['diff'].mean():+.3f}")
    print(f"其余彩色类            : n={len(color):<6} 模型={color['pred_mean'].mean():.3f}  "
          f"人工={color['gt_mean'].mean():.3f}  偏差={color['diff'].mean():+.3f}")

    # ---------- 异常案例 ----------
    df["abs_diff"] = df["diff"].abs()
    cols = ["image_num", "tag", "gt_mean", "pred_mean", "diff", "pred_std", "abs_diff"]
    anomalies = df.sort_values("abs_diff", ascending=False)[cols].head(30).copy()
    anomalies["path"] = anomalies["image_num"].apply(
        lambda x: os.path.join("data", "images", f"{x}.jpg"))
    anomalies.to_csv(os.path.join("csvs", "analysis_anomalies02.csv"), index=False, encoding="utf-8-sig")

    # ---------- 复制异常图片到 anomaly_review02/（沿用 01 版命名规则）----------
    over_dir = os.path.join("anomaly_review02", "1_模型高估_人工低模型高")
    under_dir = os.path.join("anomaly_review02", "2_模型低估_人工高模型低")
    os.makedirs(over_dir, exist_ok=True)
    os.makedirs(under_dir, exist_ok=True)
    counter = [0, 0]  # [高估计数, 低估计数]

    for _, r in anomalies.iterrows():
        src = os.path.join("data", "images", f"{int(r['image_num'])}.jpg")
        if not os.path.isfile(src):
            continue
        name = (f"_id{int(r['image_num'])}_{r['tag']}_gt{r['gt_mean']:.2f}"
                f"_pred{r['pred_mean']:.2f}_diff{r['diff']:+.2f}.jpg")
        if r["diff"] > 0:
            counter[0] += 1
            dst = os.path.join(over_dir, f"{counter[0]:02d}{name}")
        else:
            counter[1] += 1
            dst = os.path.join(under_dir, f"{counter[1]:02d}{name}")
        shutil.copy2(src, dst)

    print("\n========== 偏差最大的 12 张 ==========")
    print(f"{'图片ID':<10}{'类别':<28}{'人工分':>8}{'模型分':>8}{'偏差':>8}")
    for _, r in anomalies.head(12).iterrows():
        print(f"{r['image_num']:<10}{str(r['tag']):<28}{r['gt_mean']:>8.2f}"
              f"{r['pred_mean']:>8.2f}{r['diff']:>+8.2f}")

    hi_gt_low_pred = df.nsmallest(5, "diff")
    lo_gt_high_pred = df.nlargest(5, "diff")
    print("\n人工评高、模型评低（模型低估）:")
    for _, r in hi_gt_low_pred.iterrows():
        print(f"  {r['image_num']}  {str(r['tag'])[:26]:<28} 人工={r['gt_mean']:.2f} 模型={r['pred_mean']:.2f}")
    print("人工评低、模型评高（模型高估）:")
    for _, r in lo_gt_high_pred.iterrows():
        print(f"  {r['image_num']}  {str(r['tag'])[:26]:<28} 人工={r['gt_mean']:.2f} 模型={r['pred_mean']:.2f}")

    print("\n已保存: analysis_by_category02.csv, analysis_anomalies02.csv（根目录），异常图片在 anomaly_review02/")


if __name__ == "__main__":
    main()
