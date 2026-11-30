# -*- coding: utf-8 -*-
"""簇特征提取 + 标注模板导出

输入：cluster.py 输出的点云 CSV（带 instance 列，0 = 噪声）
输出：每簇一行 CSV，含几何 / 形状 / 反射率 / 方向统计，最后一列 label 留给标注。

标注约定（label 列填数字）：
    0 未标  1 水面  2 岸壁  3 桥  4 泊位构筑物  5 植被  6 动态漂浮物

用法：
    python object_detection/cluster_features.py -i radar_filter/data/6666_polar_cluster.csv \
           -o object_detection/data/6666_features.csv

    python object_detection/cluster_features.py -i ... -o ... --min-points 20 --sort size

标注完再用 --merge 把标签写回点云 CSV：
    python object_detection/cluster_features.py --merge object_detection/data/6666_features.csv \
           -i radar_filter/data/6666_polar_cluster.csv -o object_detection/data/6666_labeled.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _path(p):
    """相对路径一律按项目根解析，不依赖 PyCharm 的运行目录（cwd）。"""
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(_ROOT, p))

# ================= 输入 / 输出（改这里） =================
INPUT_CLOUD = _path("radar_filter/data/6666_polar_cluster.csv")    # 聚类点云 CSV（需 instance 列）
OUTPUT_FEATURES = _path("object_detection/data/6666_features.csv")     # 每簇一行

# ================= 可调节参数 =================
MIN_POINTS = 1        # 少于该点数的簇不导出
MAX_CLUSTERS = 0      # 最多导出多少簇，0 = 全部
SORT_KEY = "id"       # id / size / range
PCA_MIN_POINTS = 4    # 少于此点数时 PCA 三项退化为 0（协方差不可靠）
WATER_Z = 0.15        # --merge 时：z ≤ 它且没标注的点自动判为「水面」
                      # （与 cluster.py 的 POLAR_ZMIN 一致，水面本身不参与聚类）

# 类别名：与 labeling/ 下的两个脚本严格一致，否则导入时对不上号
CLASSES = {0: "未标", 1: "水面", 2: "岸壁", 3: "桥",
           4: "泊位构筑物", 5: "植被", 6: "动态漂浮物"}

FEATS = ["cluster_id", "frame", "timestamp", "n_points",
         "cx", "cy", "cz", "r_med", "r_min", "r_max",
         "dx", "dy", "dz", "diag", "z_min", "z_max",
         "az_deg", "az_span", "el_med",
         "power_mean", "power_std",
         "l1", "l2", "l3", "linearity", "planarity", "scattering",
         "nx", "ny", "nz", "label"]


def extract(in_csv=INPUT_CLOUD, out_csv=OUTPUT_FEATURES,
            min_points=MIN_POINTS, max_clusters=MAX_CLUSTERS,
            sort_key=SORT_KEY, verbose=True):
    """每个实例簇算一行 31 维特征，写到 out_csv；返回 0 表示成功。

    特征分四组：
      位置/尺寸  cx,cy,cz、dx,dy,dz、diag、方位/仰角、水平距离
      形状       PCA 三个特征值 l1≥l2≥l3，线性度/平面度/散度
      朝向       最小特征值对应的法向 nx,ny,nz（判断"面朝哪"）
      强度       power 的均值/标准差（金属桥面反射更强）
    """
    if verbose:
        print("读取 %s ..." % os.path.basename(in_csv))
    # 只读需要的 6 列，大文件能省不少内存
    df = pd.read_csv(in_csv, usecols=["timestamp", "power", "x", "y", "z", "instance"])
    df = df[df["instance"] > 0]        # instance=0 是噪声/浪花，不参与特征
    if df.empty:
        print("没有成簇点（instance 全为 0）", file=sys.stderr)
        return 1
    df = df.sort_values("instance", kind="stable")   # 按簇号连续排列，便于切片

    inst = df["instance"].values
    ts = df["timestamp"].values
    pw = pd.to_numeric(df["power"], errors="coerce").values.astype(np.float64)
    X = df["x"].values.astype(np.float64)
    Y = df["y"].values.astype(np.float64)
    Z = df["z"].values.astype(np.float64)
    R = np.hypot(X, Y)                 # 水平距离（不是斜距）

    # 每个簇在数组里的起点/终点（簇号已排序，所以是一段连续区间）
    ids, starts = np.unique(inst, return_index=True)
    ends = np.r_[starts[1:], len(inst)]
    if verbose:
        print("  簇 %d 个，点 %d 个，平均每簇 %.0f 点"
              % (len(ids), len(inst), len(inst) / len(ids)))

    # 帧号：按时间戳排序后的序号
    uts = np.unique(ts)
    frame_of = {t: i for i, t in enumerate(uts)}

    rows = []
    for cid, a, b in zip(ids, starts, ends):
        n = b - a
        if n < min_points:
            continue
        x, y, z, r = X[a:b], Y[a:b], Z[a:b], R[a:b]
        p = pw[a:b]
        p = p[np.isfinite(p)]
        cx, cy, cz = x.mean(), y.mean(), z.mean()
        dx, dy, dz = np.ptp(x), np.ptp(y), np.ptp(z)
        diag = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        az = np.degrees(np.arctan2(y, x)) % 360.0
        # 方位跨度：直接 max-min 在 0/360 处会跳变，用"最大空隙法"取补角
        if n >= 3:
            sa = np.sort(az)
            gaps = np.diff(np.r_[sa, sa[0] + 360.0])   # 首尾相接后找最大空档
            az_span = 360.0 - float(gaps.max())
        else:
            az_span = 0.0
        az_c = float(np.degrees(np.arctan2(cy, cx)) % 360.0)
        el = np.degrees(np.arctan2(z, r))

        # PCA：线性度 / 平面度 / 散度，以及法向（最小特征值方向）
        if n >= PCA_MIN_POINTS:
            q = np.column_stack([x, y, z])
            q = q - q.mean(axis=0)                # 先中心化，否则特征值被坐标均值带偏
            cov = (q.T @ q) / n
            w, v = np.linalg.eigh(cov)          # 升序：w[0] 最小
            l3, l2, l1 = float(w[0]), float(w[1]), float(w[2])
            s = l1 if l1 > 1e-12 else 1.0         # 防止除零（点全重合的退化簇）
            linearity = (l1 - l2) / s             # 越大越像"线"（桥杆件、岸壁）
            planarity = (l2 - l3) / s             # 越大越像"面"（桥面）
            scattering = l3 / s                   # 越大越像"团"（植被、浪花）
            nx, ny, nz = (float(t) for t in v[:, 0])   # 法向 = 最小特征值方向
        else:
            l1 = l2 = l3 = 0.0
            linearity = planarity = scattering = 0.0
            nx = ny = nz = 0.0

        rows.append([
            int(cid), frame_of.get(ts[a], -1), float(ts[a]), n,
            cx, cy, cz, float(np.median(r)), float(r.min()), float(r.max()),
            float(dx), float(dy), float(dz), diag, float(z.min()), float(z.max()),
            az_c, az_span, float(np.median(el)),
            float(p.mean()) if p.size else -1.0,
            float(p.std()) if p.size else -1.0,
            l1, l2, l3, linearity, planarity, scattering,
            nx, ny, nz, 0,
        ])

    out = pd.DataFrame(rows, columns=FEATS)
    if sort_key == "size":
        out = out.sort_values("n_points", ascending=False)
    elif sort_key == "range":
        out = out.sort_values("r_med")
    if max_clusters:
        out = out.head(max_clusters)

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    out.to_csv(out_csv, index=False, encoding="utf-8-sig", float_format="%.4f")
    if verbose:
        print("  写出 %s：%d 行 (%.1f MB)"
              % (out_csv, len(out), os.path.getsize(out_csv) / 1024 / 1024))
        print("\n按距离分布：")
        for lo, hi in [(0, 5), (5, 10), (10, 20), (20, 40), (40, 999)]:
            s = out[(out.r_med >= lo) & (out.r_med < hi)]
            if len(s):
                print("  r %3d-%-3d m: %6d 簇  中位点数 %4.0f  中位高度 %.2f m"
                      % (lo, hi, len(s), s.n_points.median(), s.z_min.median()))
        print("\n形状分布（linearity 高＝柱状，planarity 高＝面状，scattering 高＝散乱）:")
        for name, key in (("柱状 线性度>.6", "linearity"), ("面状 平面度>.6", "planarity"),
                          ("散乱 散度>.5", "scattering")):
            m = out[key] > (0.6 if key != "scattering" else 0.5)
            print("  %-16s %6d 簇 (%.1f%%)  中位点数 %.0f"
                  % (name, m.sum(), 100 * m.mean(), out[m].n_points.median() if m.any() else 0))
    return 0


def merge(labels_csv, in_csv, out_csv, verbose=True):
    """把标注 CSV 里的 label 写回点云 CSV 的 label 列。

    未标注的点若 z ≤ WATER_Z 自动判为「水面」——水面几何上就是水平面，
    按高度阈值可 100% 判定，不必占用人工。
    """
    lab = pd.read_csv(labels_csv, usecols=["cluster_id", "label"])
    mapping = dict(zip(lab.cluster_id.astype(np.int64), lab.label.astype(int)))
    if verbose:
        known = {k: v for k, v in mapping.items() if v}
        print("标签表 %d 簇，其中已标注 %d 簇" % (len(mapping), len(known)))

    n = n_water = 0
    with open(in_csv, encoding="utf-8-sig", newline="") as fi, \
            open(out_csv, "w", encoding="utf-8-sig", newline="") as fo:
        rd = csv.reader(fi)
        wr = csv.writer(fo)
        header = next(rd)
        wr.writerow(header)
        i_inst = header.index("instance")
        i_lab = header.index("label")
        i_z = header.index("z") if "z" in header else -1
        for row in rd:
            if len(row) <= max(i_inst, i_lab):
                continue
            try:
                inst = int(row[i_inst])
            except ValueError:
                inst = 0
            v = mapping.get(inst, 0)
            if v == 0 and i_z >= 0:
                try:
                    if float(row[i_z]) <= WATER_Z:
                        v = 1
                        n_water += 1
                except ValueError:
                    pass
            row[i_lab] = str(v)
            wr.writerow(row)
            n += 1
    if verbose:
        print("  水面自动填充 %d 点（z ≤ %.2f m）" % (n_water, WATER_Z))
        print("  写出 %s：%d 行 (%.1f MB)"
              % (out_csv, n, os.path.getsize(out_csv) / 1024 / 1024))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="簇特征提取 / 标注模板 / 标签回写")
    ap.add_argument("-i", "--input", default=INPUT_CLOUD, help="聚类后的点云 CSV（默认 %s）" % INPUT_CLOUD)
    ap.add_argument("-o", "--output", default=OUTPUT_FEATURES, help="输出 CSV（默认 %s）" % OUTPUT_FEATURES)
    ap.add_argument("--min-points", type=int, default=MIN_POINTS, help="少于该点数的簇不导出")
    ap.add_argument("--max-clusters", type=int, default=MAX_CLUSTERS, help="最多导出多少簇，0 = 全部")
    ap.add_argument("--sort", choices=("id", "size", "range"), default=SORT_KEY,
                    help="排序方式，默认 %s" % SORT_KEY)
    ap.add_argument("--merge", default=None,
                    help="标注 CSV 路径：把它里面的 label 写回 -i 点云 CSV")
    args = ap.parse_args(argv)

    if args.merge:
        if not (args.input and args.output):
            print("--merge 需要同时指定 -i 和 -o", file=sys.stderr)
            return 2
        return merge(args.merge, args.input, args.output)
    if not (args.input and args.output):
        print("需要 -i 和 -o，或用 --merge", file=sys.stderr)
        return 2
    if not os.path.isfile(args.input):
        print("找不到输入: %s" % args.input, file=sys.stderr)
        return 2
    return extract(args.input, args.output, min_points=args.min_points,
                   max_clusters=args.max_clusters, sort_key=args.sort)


if __name__ == "__main__":
    raise SystemExit(main())