# -*- coding: utf-8 -*-
"""导出 BEV 图 + 预置标注 JSON，供 X-AnyLabeling 标注（六类语义）

六类：水面 / 岸壁 / 桥 / 泊位构筑物 / 植被 / 动态漂浮物
水面不靠手标——`z ≤ WATER_Z` 的点在回写时自动判为水面（见 cluster_features.py --merge），
人工只负责分不清的那五类。

    python labeling/xany_export.py            # 默认导出 ~100 帧

渲染规则（都为「一眼看见簇」服务）：
  · 每个簇一个色相 —— 同簇同色，能直接看出块；按高度染色则是一片碎点
  · 亮度随高度 —— 越高越亮
  · 水面层垫底（暗蓝） —— 让整幅场景有底，簇浮在上面
  · 每点画成 DOT_PX 像素方块 —— 0.5 m 目标在 0.1 m/px 下只有 5 像素
  · 每 GRID_M 米一圈网格 + 中心十字 —— 便于判距离方位

输入：
  · INPUT_CLOUD —— 聚类点云 CSV（radar_filter/data/6666_polar_cluster.csv），
    一行一个点；本脚本只取 timestamp / x / y / z / instance 五列。
    instance 是簇号，0 表示未成簇（只在 z ≤ WATER_Z 时当水面画上底色）
  · INPUT_FEATURE —— object_detection/prelabel.py 的产出 <前缀>_auto.csv，
    只用 cluster_id → auto_label 两列做预置标签；
    注意它是**几何规则初判**（阈值见 prelabel.py 顶部 T_*），不是模型推理：覆盖率约 81%、
    高置信只占 0.9%，所以预置标签只是弱先验，必须人工复核

输出（OUTPUT_DIR，默认 labeling/xany/）：
  · classes.txt —— 类别表（六类，不含「未标」），X-AnyLabeling 打开目录时按它建标签栏
  · frame_XXXXX.png —— BEV 渲染图，SIZE×SIZE（默认 1200×1200，0.1 m/px，覆盖 ±60 m）
  · frame_XXXXX.npz —— cluster_id / px / py 三个数组：簇号 ↔ 该簇每个点的像素坐标，
    供 xany_import.py 反查「人工标的点落在哪个簇」
  · frame_XXXXX.json —— X-AnyLabeling 标注（version 2.4.0），每簇预置一个 point

在标注闭环里的位置（半自动标注闭环的「预标注」一步）：
  cluster_features.py → prelabel.py → 本脚本（BEV 图 + 预置 JSON）
  → X-AnyLabeling 人工改错标签 / 删误标 / 补漏
  → xany_import.py（JSON → cluster_id,label）→ cluster_features.py --merge（标签回写点云）

坐标口径（X-AnyLabeling 两种口径，本脚本用**绝对像素**）：
  points 里写的是整数像素，范围 [0, SIZE)，与同一文件里写出的
  imageWidth = imageHeight = SIZE 同量纲 —— 不是 0~1 归一化坐标。
  xany_import.py 直接把 points 当像素用（不乘 imageWidth），两边必须一致；
  若改成归一化导出，点会全挤到左上角，匹配会整体错位。
  imageWidth / imageHeight 在本闭环里只用于确认画布尺寸（读回时当 h、w 的兜底默认值），
  真正的坐标换算依赖导出端与读回端相同的 SIZE 与 RES。
"""
import argparse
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
INPUT_CLOUD = _path("radar_filter/data/6666_polar_cluster.csv")   # 聚类点云 CSV，需 instance 列；典型 6666 段全量，一行一个点
INPUT_FEATURE = _path("object_detection/data/6666_auto.csv")          # 预标注表，需 cluster_id / auto_label；prelabel.py 的产出
OUTPUT_DIR = _path("labeling/xany")                          # 产出 png + npz + json + classes.txt；典型 labeling/xany（桥专项是 labeling/bridge）

# ================= 可调节参数 =================
SIZE = 1200          # 图像边长（像素）；典型 1200，必须与 xany_import.py 的 SIZE 一致
RES = 0.1            # 米/像素 → 覆盖 ±SIZE*RES/2 = ±60 m；典型 0.1（桥专项用 0.03 细 3 倍）
Z_TOP = 12.0         # 高度亮度上限（米），更高按顶亮；典型 12 m（桥专项 8 m）
N_FRAMES = 100       # 导出帧数（时间分桶，每段取簇最多的那帧）；典型 100 帧 / 约 3300 个待标簇
DOT_PX = 5           # 每点画成 DOT_PX×DOT_PX 的方块（像素）；典型 5，≤1 表示不放大
GRID_M = 10          # 网格圈间隔（米），0 = 不画；典型 10 m
WATER_Z = 0.15       # z ≤ 它算水面（米），与 cluster.py 的 POLAR_ZMIN 一致；典型 0.15 m
WATER_BGR = (85, 55, 35)   # 水面底色（暗蓝）；BGR 顺序，典型 (85,55,35)
WATER_DOT = 2        # 水面点方块边长（像素），比簇小，避免压过目标；典型 2

HALF = SIZE * RES / 2.0   # 画布半边长（米），典型 60 m：世界坐标 ±HALF 线性映射到 0~SIZE

# 索引 0 是「未标」，不回写；1-6 是六类
CLASS_NAMES = ["未标", "水面", "岸壁", "桥", "泊位构筑物", "植被", "动态漂浮物"]   # 顺序即 JSON 的 label 名；classes.txt 只写 [1:]，不含「未标」


def world_to_pix(x, y):
    """世界坐标（米）→ 图像像素坐标。

    参数：
        x, y：传感器坐标系下的水平坐标（米），可为标量或 ndarray；
              x 向右为正、y 向前为正，原点在画布中心。
    返回：
        (px, py)：int32 的 ndarray（与入参同形状），已 clip 到 [0, SIZE-1]，
                  可直接用于 canvas[py, px] 这类花式索引。
    关键点：
        · 平移 +HALF 把 ±60 m 摆进 0~SIZE；
        · y 要翻转（HALF - y），因为图像行号向下增大；
        · 先 clip 再索引，越界（理论上不会发生）只会压到边缘，不会 IndexError。
    """
    px = np.clip(((x + HALF) / RES).astype(np.int32), 0, SIZE - 1)
    py = np.clip(((HALF - y) / RES).astype(np.int32), 0, SIZE - 1)
    return px, py


def imwrite_unicode(path, img):
    """写 PNG，绕过 cv2.imwrite 在非 ASCII 路径下的静默失败。

    参数：
        path：输出文件路径，可含中文（本项目路径就带「——」长破折号）。
        img：BGR 的 ndarray。
    返回：
        None；编码失败时抛 IOError。
    关键点：
        走 imencode 拿到内存缓冲再 tofile，不经过 Windows 的 ANSI 路径，
        所以中文 / 长路径都能落盘 —— 别改回 cv2.imwrite（它会不报错也不出文件）。
    """
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError("PNG 编码失败: %s" % path)
    buf.tofile(path)


def cluster_palette(ids):
    """给每个出现的簇号分配一种高饱和颜色。

    参数：
        ids：簇号数组（一个点一个），顺序任意、可重复。
    返回：
        (bgr, u)：bgr 是 (k, 3) 的 BGR 色表，u 是升序去重后的簇号（k = len(u)），
                  bgr[i] 对应 u[i]。
    关键点：
        · 色相在 0~180（OpenCV 的 H 就是这个量程）上均分，S = V = 255 保证饱和明亮；
        · 调用方配合 np.searchsorted(uniq_ids, cid) 把「每点」映射到「每簇」的颜色，
          避免 Python 层逐簇循环；
        · 同簇同色是刻意的：按高度染色会让一个目标碎成一片杂色，看不出块。
    """
    u = np.unique(ids)
    k = max(1, len(u))
    hue = ((np.arange(k) * 180.0 / k) % 180).astype(np.uint8)
    hsv = np.stack([hue,
                    np.full(k, 255, np.uint8),
                    np.full(k, 255, np.uint8)], axis=1).reshape(-1, 1, 3)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).reshape(-1, 3)
    return bgr, u


def _grid():
    """画底图：黑底 + 同心网格圈 + 中心十字。

    参数：
        无（直接用全局 SIZE / GRID_M / RES）。
    返回：
        (SIZE, SIZE, 3) 的 uint8 BGR 画布。
    关键点：
        · GRID_M <= 0 时直接返回全黑，等于关掉网格；
        · 圆心固定在画布中心（= 传感器位置），半径按 rr / RES 换成像素；
        · 网格只是判距离方位的参照物，不参与任何坐标计算，也不进 npz。
    """
    canvas = np.zeros((SIZE, SIZE, 3), np.uint8)
    if GRID_M <= 0:
        return canvas
    c = (SIZE // 2, SIZE // 2)
    for rr in range(GRID_M, int(HALF) + 1, GRID_M):
        cv2.circle(canvas, c, int(round(rr / RES)), (45, 45, 45), 1)
    cv2.line(canvas, (0, SIZE // 2), (SIZE, SIZE // 2), (60, 60, 60), 1)
    cv2.line(canvas, (SIZE // 2, 0), (SIZE // 2, SIZE), (60, 60, 60), 1)
    return canvas


def render(x, y, z, cid, wx, wy):
    """渲染一帧 BEV：水面垫底 + 簇点按「簇色 × 高度亮度」上色。

    参数：
        x, y, z：簇点的世界坐标（米）与高度（米），只含 instance > 0 的点；
        cid：与 x / y / z 等长的簇号数组；
        wx, wy：水面点的世界坐标（instance == 0 且 z ≤ WATER_Z 的点）。
    返回：
        (SIZE, SIZE, 3) 的 uint8 BGR 画布。
    关键点：
        · 先铺水面再画簇，保证簇压在水面上；
        · 亮度 0.45~1.0 随 |z| / Z_TOP 线性上升，越低越暗（高度是唯一可用的第三维）；
        · 两次 dilate 是把 1 像素的点放大成 WATER_DOT / DOT_PX 的方块；
          方块大小只影响观感，不改变坐标。
    """
    canvas = _grid()

    if len(wx):                                   # 水面垫底
        wpx, wpy = world_to_pix(wx, wy)
        canvas[wpy, wpx] = WATER_BGR
        if WATER_DOT > 1:
            canvas = cv2.dilate(canvas, np.ones((WATER_DOT, WATER_DOT), np.uint8))

    if len(x):
        px, py = world_to_pix(x, y)
        uniq_colors, uniq_ids = cluster_palette(cid)
        col = uniq_colors[np.searchsorted(uniq_ids, cid)].astype(np.int16)
        bright = 0.45 + 0.55 * np.clip(np.abs(z) / Z_TOP, 0, 1)   # 越高越亮
        canvas[py, px] = np.clip(col * bright[:, None], 0, 255).astype(np.uint8)
        if DOT_PX > 1:
            canvas = cv2.dilate(canvas, np.ones((DOT_PX, DOT_PX), np.uint8))
    return canvas


def pick_frames(feats, n):
    """按时间分桶挑帧：把整段序列切成 n 段，每段取簇最多的那一帧。

    既覆盖整段航程，又不会全挤在目标密集的某一处。

    参数：
        feats：预标注特征表，需含 frame 列（一行一个簇）。
        n：想导出的帧数。
    返回：
        set[int]：选中的帧号集合。
    关键点：
        · 帧数不足 n 时全给；
        · 每段用 argmax 而不是随机，保证可复现；
        · 桶边界用 linspace 等分，且 b = max(edges[i]+1, edges[i+1]) 保证每桶至少 1 帧。
    """
    cnt = feats.groupby("frame").size().sort_index()
    idx, vals = cnt.index.values, cnt.values
    if n >= len(idx):
        return set(int(v) for v in idx)
    edges = np.linspace(0, len(idx), n + 1).astype(int)
    out = set()
    for i in range(n):
        a, b = edges[i], max(edges[i] + 1, edges[i + 1])
        out.add(int(idx[a + int(np.argmax(vals[a:b]))]))
    return out


def export(in_csv=INPUT_CLOUD, feat_csv=INPUT_FEATURE, out_dir=OUTPUT_DIR,
           n_frames=N_FRAMES, verbose=True):
    """导出 n_frames 帧的 BEV 图 + npz + X-AnyLabeling 预置 JSON。

    参数：
        in_csv：聚类点云 CSV（需 timestamp / x / y / z / instance 列）。
        feat_csv：prelabel.py 的 <前缀>_auto.csv，提供 cluster_id → auto_label。
        out_dir：输出目录，不存在会自动建。
        n_frames：导出帧数，交给 pick_frames 做时间分桶。
        verbose：是否打印进度与统计。
    返回：
        None（产物全部落盘）。
    关键点：
        · classes.txt 先写，X-AnyLabeling 靠它确定标签栏（六类，不含「未标」）；
        · 预置标签来自规则表，查不到的簇号回落 0（未标），人工必须复核；
        · 每簇的 point 落在该簇**最密像素**而不是质心 —— 环形巨簇也不会标到空白处；
        · npz 存 px / py，供 xany_import.py 反查点落在哪个簇；
        · 水面点只上色、不进 shapes，不需要人工标。
    """
    # 类别表：X-AnyLabeling 打开该目录时读它建标签栏；不含索引 0 的「未标」
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "classes.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(CLASS_NAMES[1:]) + "\n")

    # 规则表 → {簇号: 类别号}；auto_label 是 prelabel.py 的几何初判结果
    feats = pd.read_csv(feat_csv)
    lab_of = dict(zip(feats.cluster_id.astype(np.int64), feats.auto_label.astype(int)))
    # 选帧：时间分桶，每桶取簇最多的那一帧（不是等间隔抽帧）
    keep = pick_frames(feats, n_frames)
    n_keep = int(feats.frame.isin(keep).sum())
    if verbose:
        print("六类：%s" % " / ".join(CLASS_NAMES[1:]))
        print("导出 %d 帧，含 %d 个待标簇（全量 %d 簇）" % (len(keep), n_keep, len(feats)))

    # 点云只读 5 列：全量 CSV 很大，usecols 能省内存也省解析时间
    df = pd.read_csv(in_csv, usecols=["timestamp", "x", "y", "z", "instance"])
    # timestamp → 帧号：时间戳去重后按升序编号，与 prelabel.py 的 frame 口径一致
    frames = {t: i for i, t in enumerate(np.unique(df.timestamp.values))}
    df["frame"] = df.timestamp.map(frames)
    df = df[df.frame.isin(keep)]

    n = n_clu = n_water = 0
    for fid, g in df.groupby("frame"):
        # 一帧内的点分两类：instance>0 是簇点；instance==0 且 z≤WATER_Z 是水面点
        cid = g.instance.values.astype(np.int64)
        z = g.z.values
        is_c = cid > 0
        is_w = (~is_c) & (z <= WATER_Z)

        cid_c = cid[is_c]
        px, py = world_to_pix(g.x.values[is_c], g.y.values[is_c])
        # 渲染 BEV：簇色 + 高度亮度，水面垫在底下
        canvas = render(g.x.values[is_c], g.y.values[is_c], z[is_c], cid_c,
                        g.x.values[is_w], g.y.values[is_w])
        name = "frame_%05d" % fid
        imwrite_unicode(os.path.join(out_dir, name + ".png"), canvas)
        # npz：簇号 + 该簇每个点的像素坐标，xany_import.py 靠它把标注反查成簇号
        np.savez_compressed(os.path.join(out_dir, name + ".npz"),
                            cluster_id=cid_c, px=px, py=py)

        shapes = []
        # 每个簇一个预置 point，位置取该簇「最密像素」——不是质心，环状簇也不会标到空白
        for c in np.unique(cid_c):
            m = cid_c == c
            k = (px[m] * SIZE + py[m])
            u, cnt = np.unique(k, return_counts=True)
            pick = u[cnt.argmax()]
            shapes.append({
                "label": CLASS_NAMES[lab_of.get(int(c), 0)],
                # k = px*SIZE + py  →  px = k // SIZE, py = k % SIZE（别写反）
                "points": [[int(pick // SIZE), int(pick % SIZE)]],
                "group_id": None, "shape_type": "point",
                "flags": {}, "description": "c%d" % int(c),
            })
        # 写 JSON：points 是绝对像素（0~SIZE 的整数），imageWidth/Height 同为 SIZE
        with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8") as fh:
            json.dump({"version": "2.4.0", "flags": {}, "shapes": shapes,
                       "imagePath": name + ".png", "imageData": None,
                       "imageHeight": SIZE, "imageWidth": SIZE},
                      fh, ensure_ascii=False, indent=1)
        n += 1
        n_clu += len(shapes)
        n_water += int(is_w.sum())
        if verbose and n % 25 == 0:
            print("  %d/%d 帧" % (n, len(keep)))

    if verbose:
        print("完成：%s（%d 帧，%d 个待标簇，%d 个水面点已上色）"
              % (out_dir, n, n_clu, n_water))
        print("  水面不用标：z ≤ %.2f m 的点回写时自动判为水面" % WATER_Z)


def main():
    """命令行入口：解析参数并调用 export()。

    返回：
        None。
    关键点：
        -i / -f / -o / --frames 的默认值全部来自文件顶部常量，命令行只是覆盖，
        不传参时行为与 README 里的「默认导出 ~100 帧」一致。
    """
    ap = argparse.ArgumentParser(description="导出 BEV + X-AnyLabeling 预置标注（六类）")
    ap.add_argument("-i", "--input", default=INPUT_CLOUD, help="聚类点云 CSV（默认 %s）" % INPUT_CLOUD)
    ap.add_argument("-f", "--features", default=INPUT_FEATURE, help="预标注特征表（默认 %s）" % INPUT_FEATURE)
    ap.add_argument("-o", "--out-dir", default=OUTPUT_DIR, help="输出目录（默认 %s）" % OUTPUT_DIR)
    ap.add_argument("--frames", type=int, default=N_FRAMES, help="导出多少帧，默认 %d" % N_FRAMES)
    a = ap.parse_args()
    export(a.input, a.features, a.out_dir, a.frames)


if __name__ == "__main__":
    main()