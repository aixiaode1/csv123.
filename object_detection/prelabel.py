# -*- coding: utf-8 -*-
"""规则预标注 + 标注子集导出

不吃点云，只处理 cluster_features.py 产出的特征表（8 MB，秒级）。

三个输出：
  1. <out>_auto.csv    全量特征 + auto_label / auto_reason
  2. <out>_review.csv  分层抽样的标注子集（label 列留空待填）
  3. 终端打印类别分布与各类样例簇号

类别约定：
  0 未标   1 水面   2 岸壁   3 桥
  4 泊位构筑物   5 植被   6 动态漂浮物

用法：
    python object_detection/prelabel.py -i object_detection/data/6666_features.csv -o object_detection/data/6666
    → 6666_auto.csv, 6666_review.csv

输入：
  · INPUT_FEATURES —— cluster_features.py 的产出（object_detection/data/6666_features.csv），
    一行一个簇、31 列（位置 / 形状 / PCA / 反射率）。本脚本只读其中的
    dz、z_max、z_min、n_points、diag、linearity、nz、scattering、planarity 等几何列，
    不读点云、不需要 instance 列

输出（前缀由 -o 指定，默认 object_detection/data/6666）：
  · <前缀>_auto.csv —— 全量特征 + auto_label / auto_reason / auto_conf 三列，
    是「每个簇的规则初判」，供后续人工参考；UTF-8 with BOM，float 保留 4 位
  · <前缀>_review.csv —— 分层抽样（距离带 × 点数带）后的待标子集，
    label 列一律写 0，等人工用 Excel 填成 1-6
  · 终端 —— 类别分布、置信度分布、规则覆盖率、抽样代表性

在标注闭环里的位置（半自动标注的「预标注」一步）：
  cluster_features.py（每簇特征）→ **本脚本**（规则初判 + 选样）
  → 人工：Excel 直接改 review.csv 的 label，或在 xany_export.py 的 BEV 图上改
  → cluster_features.py --merge（label 回写点云）
  注意：本脚本是**纯几何规则**，不是模型推理——覆盖率约 81%、高置信只占 0.9%，
  所以它只能当弱先验，必须人工复核。

与 X-AnyLabeling JSON 的关系（坐标口径）：
  本脚本不读写任何 JSON，所以不涉及「绝对像素 vs 归一化 0~1」的问题——
  那两种口径只在 labeling/xany_export.py（写，绝对像素）与
  labeling/xany_import.py（读，同样按绝对像素）里处理。
  它只保证 label 的**取值**与 JSON 里的 label id 对齐（0 未标 … 6 动态漂浮物），
  这样 Excel 直填和 X-AnyLabeling 画图两条人工通道能回写到同一套标签上。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _path(p):
    """把项目内的相对路径解析成绝对路径。

    参数：
        p (str)：相对项目根的路径，或已经是绝对路径。
    返回：
        str：绝对路径；入参本身是绝对路径时原样返回。
    关键点：
        所有默认路径都过这里，脚本在 PyCharm / 命令行 / 任意 cwd 下跑结果一致。
    """
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(_ROOT, p))

# ================= 输入 / 输出（改这里） =================
INPUT_FEATURES = _path("object_detection/data/6666_features.csv")   # cluster_features.py 的输出；典型 5 万簇 × 31 列、约 8 MB
OUT_PREFIX = _path("object_detection/data/6666")                    # 产出 <前缀>_auto.csv / <前缀>_review.csv；典型 .../6666，换段只改前缀

# ================= 可调节参数 =================
REVIEW_N = 2000         # 标注子集大小；典型 2000 簇（人工一天能过完的量）
REVIEW_BIG_N = 120      # 额外强制保留的大簇个数；典型 120
BIG_CLUSTER_PTS = 1000  # 多少点算"大簇"；典型 1000 点
BANDS_R = [0, 10, 20, 40, 70]      # 距离分层边界（米）；末带实际到 70 m（标签仍写 40-60），首带含 <5 m 的点
BANDS_S = [0, 60, 300, 10 ** 9]    # 点数分层边界；小 ≤60、中 ≤300、大 >300 点

# ---- 规则阈值（全部来自 6666 实测分位数，改前先跑一遍统计） ----
T_FLAT_DZ      = 0.30   # 水面：厚度上限（米），典型 0.30
T_FLAT_ZMAX    = 0.80   # 水面：最高点上限（米），典型 0.80
T_SMALL_PTS    = 60     # 小目标：点数上限，典型 60 点
T_SMALL_DZ     = 0.60   # 小目标：厚度上限（米），典型 0.60
T_SMALL_ZMIN   = 0.60   # 小目标：贴水高度上限（米），典型 0.60
T_SMALL_DIAG   = 2.0    # 小目标：对角线上限（米），典型 2.0
T_SHORT_DIAG   = 3.0    # 泊位：对角线上限（米），典型 3.0
T_SHORT_DZ     = 1.2    # 泊位：厚度上限（米），典型 1.2
T_SHORT_ZMIN   = 0.80   # 泊位：贴水高度上限（米），典型 0.80
T_COLUMN_DZ    = 1.5    # 桥：最小高度（米），典型 1.5
T_COLUMN_DIAG  = 2.5    # 桥：对角线上限（米），典型 2.5
T_COLUMN_LIN   = 0.70   # 桥：线性度下限（0~1），典型 0.70
T_PLANE_NZ     = 0.60   # 水平面片：法向 |nz| 下限，典型 0.60
T_PLANE_DZ     = 1.5    # 水平面片：厚度上限（米），典型 1.5
T_ROUGH_DZ     = 2.5    # 植被：最小高度（米），典型 2.5
T_ROUGH_SCAT   = 0.08   # 植被：散度下限，典型 0.08
T_WALL_PLAN    = 0.30   # 岸壁：平面度下限（0~1），典型 0.30
T_WALL_DZ      = 1.5    # 岸壁：最小高度（米），典型 1.5
T_TALL_DZ      = 3.0    # 高大线状：最小高度（米），典型 3.0
T_TALL_LIN     = 0.80   # 高大线状：线性度下限，典型 0.80

CLASSES = {0: "未标", 1: "水面", 2: "岸壁", 3: "桥",
           4: "泊位构筑物", 5: "植被", 6: "动态漂浮物"}   # 类别号 → 中文名，取值与 X-AnyLabeling 的 label id 对齐

# 哪条规则可信：几何上能定死的给"高"，兜底规则一律"低"。
# 「高大线状」占了近半，它只是"又高又细"，岸壁/栏杆/树都可能，不能当真。
CONF = {
    "扁平静止贴水": "高",
    "矮胖近水": "高",
    "细长直立": "高",
    "水平面片": "中",
    "高散乱厚体": "中",
    "小目标贴水面": "中",
    "大面积竖直面": "低",
    "高大线状": "低",
    "规则未覆盖": "无",
}   # reason → 置信度；prelabel() 用它写 auto_conf 列，统计时按 高/中/低/无 聚合


def rule_label(d):
    """按几何特征给一个初判。返回 (label, reason)。

    阈值见文件顶部 T_* 常量，来自 6666 实测分位数：dz 中位 6.4 m、
    z_min 中位 0.5 m、linearity 中位 0.83、|nz|<0.3 占 90%，
    所以"垂直线状"是常态，规则主要靠 dz / diag / z_min / 法向区分。

    参数：
        d：特征表的一行（itertuples 的 namedtuple，属性访问），用到
           dz / z_max / z_min / n_points / diag / linearity / nz /
           scattering / planarity 九个字段。
    返回：
        (int, str)：类别号 0~6，以及规则名（同时用于查 CONF、写 auto_reason）。
    关键点：
        · 判断顺序即优先级，先命中先返回，后面的规则不会覆盖前面的；
          顺序大致是「水面 → 小目标 → 泊位 → 桥 → 水平面片 → 植被 → 岸壁 → 兜底」；
        · 同一条规则可能投出与直觉不同的类别（例如「水平面片」给 2 岸壁），
          这是阈值实测出来的结果，不是笔误；
        · 最后两条（大面积竖直面 / 高大线状）是兜底，CONF 里标「低」；
        · 没命中任何规则返回 0「规则未覆盖」，交给人工。
    """
    if d.dz < T_FLAT_DZ and d.z_max < T_FLAT_ZMAX:
        return 1, "扁平静止贴水"
    if (d.n_points < T_SMALL_PTS and d.dz < T_SMALL_DZ
            and d.z_min < T_SMALL_ZMIN and d.diag < T_SMALL_DIAG):
        return 6, "小目标贴水面"
    if d.diag < T_SHORT_DIAG and d.dz < T_SHORT_DZ and d.z_min < T_SHORT_ZMIN:
        return 4, "矮胖近水"
    if d.dz > T_COLUMN_DZ and d.diag < T_COLUMN_DIAG and d.linearity > T_COLUMN_LIN:
        return 3, "细长直立"
    if abs(d.nz) > T_PLANE_NZ and d.dz < T_PLANE_DZ:
        return 2, "水平面片"
    if d.dz > T_ROUGH_DZ and d.scattering > T_ROUGH_SCAT:
        return 5, "高散乱厚体"
    if d.planarity > T_WALL_PLAN and d.dz > T_WALL_DZ:
        return 2, "大面积竖直面"
    if d.dz > T_TALL_DZ and d.linearity > T_TALL_LIN:
        return 5, "高大线状"
    return 0, "规则未覆盖"


def prelabel(in_csv=INPUT_FEATURES, out_prefix=OUT_PREFIX,
             review_n=REVIEW_N, verbose=True):
    """跑全量规则预标注，并导出分层抽样的标注子集。

    参数：
        in_csv：cluster_features.py 的产出（每簇一行 31 列）。
        out_prefix：输出前缀，实际写 <前缀>_auto.csv 与 <前缀>_review.csv。
        review_n：标注子集大小（review.csv 的行数上限）。
        verbose：是否打印类别 / 置信度 / 抽样统计。
    返回：
        int：0（main 直接拿它当退出码）。
    关键点：
        · auto.csv = 全量特征 + auto_label / auto_reason / auto_conf 三列；
        · 抽样是「距离带 × 点数带」的分层抽样，再加一轮大簇强制保留，
          保证远场（40 m 外）和小目标都有代表，不会全落在近场大簇上；
        · review.csv 的 label 列留 0 给人工填，是 X-AnyLabeling 之外的 Excel 备用通道；
        · 全程不碰点云，也不读写 X-AnyLabeling 的 JSON，所以没有坐标系问题。
    """
    df = pd.read_csv(in_csv)
    # 逐行跑规则：res 与 df 行序一一对应，再拆成三列挂回去
    res = [rule_label(r) for r in df.itertuples(index=False)]
    df["auto_label"] = [r[0] for r in res]
    df["auto_reason"] = [r[1] for r in res]
    df["auto_conf"] = [CONF.get(r[1], "低") for r in res]

    # 写全量预标注表：utf-8-sig 带 BOM（Excel 友好），float 统一 4 位
    auto_path = out_prefix + "_auto.csv"
    df.to_csv(auto_path, index=False, encoding="utf-8-sig", float_format="%.4f")

    if verbose:
        # 类别分布：每类给出簇数、占比，以及距离 / 点数 / 厚度的中位数，便于判断规则偏没偏
        print("全量预标注 → %s（%d 行）\n" % (auto_path, len(df)))
        print("类别分布:")
        for k, name in CLASSES.items():
            m = df.auto_label == k
            if m.sum() == 0:
                continue
            s = df[m]
            print("  %d %-10s %6d 簇 (%5.1f%%)  r中位 %5.1f m  点数中位 %4.0f  dz中位 %5.2f m"
                  % (k, name, m.sum(), 100 * m.mean(), s.r_med.median(),
                     s.n_points.median(), s.dz.median()))
        # 置信度分布 + 规则覆盖率（覆盖率 = auto_label > 0 的比例）
        print("\n  置信度分布:" + "  ".join(
            "%s %d (%.1f%%)" % (k, (df.auto_conf == k).sum(), 100 * (df.auto_conf == k).mean())
            for k in ("高", "中", "低", "无")))
        known = (df.auto_label > 0).mean()
        print("  规则覆盖率: %.1f%%（其余 %d 簇需人工判断）"
              % (100 * known, int((df.auto_label == 0).sum())))

    # 分层抽样：距离带 × 点数带，保证远场和小目标都有代表
    d = df.copy()
    d["rband"] = pd.cut(d.r_med, BANDS_R, labels=["5-10", "10-20", "20-40", "40-60"])
    d["sband"] = pd.cut(d.n_points, BANDS_S, labels=["小", "中", "大"])
    # 每个「距离 × 点数」格至少抽 25 个，平均分配 review_n
    groups = list(d.groupby(["rband", "sband"], observed=True))
    per = max(25, review_n // max(len(groups), 1))
    parts = []
    for _, g in groups:
        parts.append(g.sample(min(len(g), per), random_state=0))
    rev = pd.concat(parts).drop_duplicates("cluster_id")
    # 大簇优先保留（最容易人工判断，也最影响后续）
    big = d[d.n_points >= BIG_CLUSTER_PTS].nlargest(REVIEW_BIG_N, "n_points")
    # 合并后按 review_n 截断；rband / sband 是抽样用的临时列，导出前丢掉
    rev = pd.concat([rev, big]).drop_duplicates("cluster_id").head(review_n)
    rev = rev.drop(columns=["rband", "sband"])
    rev["label"] = 0            # 留空给人工填
    # 写标注子集：label 全 0，等人工改成 1-6
    rev_path = out_prefix + "_review.csv"
    rev.to_csv(rev_path, index=False, encoding="utf-8-sig", float_format="%.4f")

    if verbose:
        # 抽样代表性：子集里的距离分布、点数分位、以及 auto_label>0 的占比
        print("\n标注子集 → %s（%d 簇）" % (rev_path, len(rev)))
        print("  距离: " + "  ".join("%s %d" % (k, v) for k, v in
                                    rev.r_med.pipe(lambda s: pd.cut(s, BANDS_R,
                                                   labels=["5-10", "10-20", "20-40", "40-60"]))
                                    .value_counts().sort_index().items()))
        print("  点数: 中位 %.0f  最大 %.0f" % (rev.n_points.median(), rev.n_points.max()))
        print("  预标注一致率参考: 子集内 auto_label>0 占 %.1f%%"
              % (100 * (rev.auto_label > 0).mean()))
        print("\n填法：用 Excel 打开 review.csv，只改最后一列 label（0-6），")
        print("      参照 auto_label 与 auto_reason 快速校对，不一致的改掉即可。")
        print("      完成后回写点云：")
        print("      python object_detection/cluster_features.py --merge %s \\" % rev_path)
        print("             -i radar_filter/data/6666_polar_cluster.csv \\")
        print("             -o object_detection/data/6666_labeled.csv")
    return 0


def main(argv=None):
    """命令行入口：解析参数、检查输入存在，再调用 prelabel()。

    参数：
        argv：参数列表，None 表示取 sys.argv（方便测试时直接传列表）。
    返回：
        int：0 成功；2 表示输入文件不存在（已打到 stderr）。
    关键点：
        · 输入不存在时**不抛异常**，只返回 2 —— 流水线脚本可以靠退出码判断；
        · -n 覆盖 review_n，其余默认值来自文件顶部常量。
    """
    ap = argparse.ArgumentParser(description="规则预标注 + 标注子集导出")
    ap.add_argument("-i", "--input", default=INPUT_FEATURES, help="特征表（默认 %s）" % INPUT_FEATURES)
    ap.add_argument("-o", "--out-prefix", default=OUT_PREFIX,
                    help="输出前缀（默认 %s），生成 <前缀>_auto.csv / <前缀>_review.csv" % OUT_PREFIX)
    ap.add_argument("-n", "--review-n", type=int, default=REVIEW_N,
                    help="标注子集大小，默认 %d" % REVIEW_N)
    args = ap.parse_args(argv)
    if not os.path.isfile(args.input):
        print("找不到输入: %s" % args.input, file=sys.stderr)
        return 2
    return prelabel(args.input, args.out_prefix, review_n=args.review_n)


if __name__ == "__main__":
    raise SystemExit(main())