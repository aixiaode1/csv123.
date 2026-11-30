# -*- coding: utf-8 -*-
"""把 X-AnyLabeling 的标注 JSON 转回簇标签

支持 point（点中簇）和多边形（点在多边形内）两种画法，
每簇按多数票定标签，输出 cluster_labels.csv（cluster_id, label）。

    python labeling/xany_import.py -d labeling/xany -o object_detection/data/6666_cluster_labels.csv

回写点云：
    python object_detection/cluster_features.py --merge object_detection/data/6666_cluster_labels.csv \
           -i radar_filter/data/6666_polar_cluster.csv -o object_detection/data/6666_labeled.csv

输入：
  · 目录里的 *.json —— X-AnyLabeling 存下的标注，即 xany_export.py 的预置 JSON
    经人工「改错标签 / 删误标 / 补漏」之后的版本（v2.4.0 格式：shapes + imageWidth 等）
  · 同名 *.npz —— xany_export.py 写的 cluster_id / px / py，提供「簇号 ↔ 像素」对照；
    没有 npz 的 json 一律跳过（反查不了簇号）
  · classes.txt（可选）—— 类别表；六类包与桥专项包的名字不同，所以优先读它

输出：
  · 一个 CSV（默认 object_detection/data/6666_cluster_labels.csv），只有两列
    cluster_id,label；UTF-8 with BOM，Excel 双击不乱码。只含「被标到过」的簇，
    没出现的簇保持未标，回写时若 z ≤ 0.15 m 会被自动判成水面

在标注闭环里的位置（「人工改完 → 回写」这一步）：
  xany_export.py → X-AnyLabeling 人工修正 → **本脚本**（JSON → cluster_id,label）
  → cluster_features.py --merge（把 label 并回点云 CSV 的 label 列）

坐标口径（重要）：本脚本把 JSON 里的 points 一律当**绝对像素**用，
  与 xany_export.py 导出的整数像素（[0, SIZE)）配套：
  imageWidth / imageHeight 只用来建掩膜、并给越界过滤一个边界（缺失时回落 SIZE = 1200），
  **不做** 「归一化值 × imageWidth」的换算。
  若 JSON 来自归一化（0~1）导出，坐标会被当成长度不足 1 像素，
  所有点都落到左上角、匹配全错——这种情况要在导出设置里切成绝对像素，别改这里的换算。
"""
import argparse
import glob
import json
import os

import cv2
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
INPUT_DIR = _path("labeling/xany")                            # 标注目录（json + npz）；典型 labeling/xany（桥专项用 labeling/bridge）
OUTPUT_CSV = _path("object_detection/data/6666_cluster_labels.csv")   # 输出 cluster_id,label；下一步喂 cluster_features.py --merge

# ================= 可调节参数 =================
SIZE = 1200           # 必须与 xany_export.py 的 SIZE 一致；典型 1200（imageWidth/Height 缺失时的兜底）
POINT_MATCH_PX = 12   # point 标注就近匹配半径（像素），太小会漏标；典型 12 px ≈ 1.2 m @0.1 m/px

CLASS_NAMES = ["未标", "水面", "岸壁", "桥",
               "泊位构筑物", "植被", "动态漂浮物"]   # 兜底类别表，索引 0 = 未标（不回写）
NAME2ID = {n: i for i, n in enumerate(CLASS_NAMES)}   # 类名 → 类别号，仅 classes.txt 读不到时使用


def load_classes(folder):
    """优先读目录里的 classes.txt —— 不同标注包（六类 / 桥专项）类别表不同。

    参数：
        folder (str)：标注目录，约定其中有 classes.txt。
    返回：
        list[str]：索引 0 固定是「未标」，其余按 classes.txt 的行序。
    关键点：
        · 桥专项包的类别表与常规六类包不同，所以「读文件优先」是必须的，
          硬编码类别表会在换包时静默错位；
        · classes.txt 里只有六类（不含「未标」），这里补上索引 0；
        · 文件不存在 / 全为空行时回落到本文件的 CLASS_NAMES。
    """
    p = os.path.join(folder, "classes.txt")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as fh:
            names = [ln.strip() for ln in fh if ln.strip()]
        if names:
            return ["未标"] + names
    return CLASS_NAMES


def shapes_to_pixels(shapes, name2id, h=SIZE, w=SIZE):
    """把标注转成 (掩膜图, 点标注列表)。

    参数：
        shapes：JSON 的 shapes 列表，每项含 label / points / shape_type。
        name2id：类别名 → 类别号；没登记的类名按 0（未标）丢弃。
        h, w：掩膜高宽，默认 SIZE；调用方传 JSON 的 imageHeight / imageWidth。
    返回：
        (mask, pts)：mask 是 (h, w) 的 uint8，像素值就是类别号（0 = 背景）；
                     pts 是 [(x, y, cid), ...]，point 类标注的像素坐标。
    关键点：
        · points 按**绝对像素**直接用，不乘 imageWidth（见模块 docstring 的坐标口径）；
        · polygon 用 cv2.fillPoly 填成色块，后面 mask[py, px] 一次索引就完成
          「点在多边形内」的判断，不用逐点几何测试；
        · point 只记下来，等拿到 npz 里的簇像素再做就近匹配；
        · cid == 0（「未标」）的 shape 直接跳过——人工留着未标相当于放弃这个簇。
    """
    mask = np.zeros((h, w), np.uint8)
    pts = []
    for s in shapes:
        name = s.get("label", "未标")
        cid = name2id.get(name, 0)
        if cid == 0:
            continue
        p = np.array(s.get("points", []), dtype=np.float64)
        if p.ndim != 2 or len(p) == 0:
            continue
        if s.get("shape_type") == "polygon" and len(p) >= 3:
            cv2.fillPoly(mask, [p.astype(np.int32)], int(cid))
        elif len(p) == 1:
            pts.append((int(p[0][0]), int(p[0][1]), cid))
    return mask, pts


def run(folder=INPUT_DIR, out_csv=OUTPUT_CSV, verbose=True):
    """遍历目录里的 JSON，聚合成 cluster_id,label 的 CSV。

    参数：
        folder：标注目录（json + 同名 npz + 可选 classes.txt）。
        out_csv：输出 CSV 路径。
        verbose：是否打印统计。
    返回：
        None（产物落盘）；目录里一个 json 都没有时 SystemExit。
    关键点：
        · 只处理「有同名 npz」的 json —— 没有 npz 就没法把像素反查成簇号；
        · 两种画法投票权重不同：polygon 命中给 10 票、point 就近匹配给 1 票，
          这样一个 point 不会盖掉整块多边形的人工判断；
        · 每簇最后按票数最多的类别定标签，票数只用于定标签、不写进 CSV；
        · 一簇都没标到的帧不产出任何标签，全程空手也允许（输出空表）。
    """
    names = load_classes(folder)
    name2id = {n: i for i, n in enumerate(names)}
    votes = {}
    # 文件遍历：只认 *.json，按文件名排序保证结果可复现（帧号即文件名序号）
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    if not files:
        raise SystemExit("没找到 json：%s" % folder)
    for fp in files:
        stem = os.path.splitext(os.path.basename(fp))[0]
        npz = os.path.join(folder, stem + ".npz")
        # 跳过规则：没有同名 npz 的标注无法反查簇号，直接跳过而不是报错
        if not os.path.isfile(npz):
            continue
        with open(fp, encoding="utf-8") as fh:
            ann = json.load(fh)
        # imageHeight / imageWidth 只用来定掩膜尺寸与越界边界；缺失时回落 SIZE
        h = int(ann.get("imageHeight") or SIZE)
        w = int(ann.get("imageWidth") or SIZE)
        mask, pts = shapes_to_pixels(ann.get("shapes", []), name2id, h, w)
        if mask.max() == 0 and not pts:
            continue
        z = np.load(npz)
        # 兼容两种 npz 键名：xany_export.py 写 cluster_id，bridge_export.py 写 instance
        cid = z["cluster_id"] if "cluster_id" in z else z["instance"]
        px, py = z["px"], z["py"]
        # 越界过滤：像素必须在掩膜范围内，否则花式索引会报错或绕回别的行
        ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        cid, px, py = cid[ok], px[ok], py[ok]

        hit = mask[py, px]                       # 多边形直接命中
        for c in np.unique(cid):
            m = cid == c
            v = hit[m]
            v = v[v > 0]
            if v.size:                            # 多数票
                u, cnt = np.unique(v, return_counts=True)
                votes.setdefault(int(c), []).extend([int(u[cnt.argmax()])] * 10)

        for x, y, c in pts:                       # 点标注：就近匹配
            d = (px - x) ** 2 + (py - y) ** 2
            i = int(d.argmin())
            if d[i] <= POINT_MATCH_PX ** 2:
                votes.setdefault(int(cid[i]), []).append(c)

    # 汇总：每簇取票数最多的类别；votes 里同时存了票数，最后只导出前两列
    rows = []
    for c, v in votes.items():
        if not v:
            continue
        u, cnt = np.unique(v, return_counts=True)
        rows.append((c, int(u[cnt.argmax()]), len(v)))
    df = pd.DataFrame(rows, columns=["cluster_id", "label", "votes"])
    df = df.sort_values("cluster_id")
    # 写 CSV：utf-8-sig 带 BOM，Excel 直接双击不会把中文列名认错
    df[["cluster_id", "label"]].to_csv(out_csv, index=False, encoding="utf-8-sig")

    if verbose:
        print("标注帧 %d，得到 %d 簇标签 → %s" % (len(files), len(df), out_csv))
        for k, name in enumerate(names):
            if k == 0:
                continue
            n = int((df.label == k).sum())
            if n:
                print("  %d %-10s %d 簇" % (k, name, n))


def main():
    """命令行入口：解析参数并调用 run()。

    返回：
        None。
    关键点：
        -d 默认 INPUT_DIR、-o 默认 OUTPUT_CSV，均可用命令行覆盖（例如桥专项包）。
    """
    ap = argparse.ArgumentParser(description="X-AnyLabeling 标注 → 簇标签")
    ap.add_argument("-d", "--dir", default=INPUT_DIR, help="导出目录（默认 %s）" % INPUT_DIR)
    ap.add_argument("-o", "--output", default=OUTPUT_CSV, help="输出 CSV（默认 %s）" % OUTPUT_CSV)
    a = ap.parse_args()
    run(a.dir, a.output)


if __name__ == "__main__":
    main()