# -*- coding: utf-8 -*-
"""桥梁专项标注导出：把桥走廊旋转成水平、放大、逐簇预置标注

桥在 6666 里是一条 37 m 长、距传感器约 20 m、桥面高 2–3.5 m 的低桥，
每帧被聚成 ~5 个簇（每簇 300–450 点）。这里把它单切出来：

    python labeling/bridge_export.py --frames 30

· 走廊：沿桥轴 0~L m、垂直 ±CORRIDOR_W/2 m
· 旋转：把桥轴转成图像水平方向，桥就横躺在图里
· 放大：0.03 m/px（普通标注图是 0.1 m/px，这里细 3 倍）
· 预置：每个簇一个 point，按几何先验填 桥面/岸壁/植被

输入：
  · INPUT_CLOUD —— 聚类点云 CSV（radar_filter/data/6666_polar_cluster.csv），
    只取 timestamp / x / y / z / instance 五列；instance 是簇号（0 = 未成簇）
  · 桥轴两端点 AXIS_A / AXIS_B 是**手填常量**（frame 150 上拟合，见 README 12.8），
    换桥型 / 换架设位置就得重新拟合这两点，否则走廊会切偏

输出（OUTPUT_DIR，默认 labeling/bridge/）：
  · classes.txt —— 六类（河海同一套），X-AnyLabeling 打开目录时读它
  · bridge_XXXXX.png —— 上半是「走廊平面 BEV」、下半是「沿桥轴立面（z 为纵轴）」，
    桥洞在立面里最直观；每帧还画了 5 m 沿轴刻度与 2 m 高度刻度
  · bridge_XXXXX.npz —— instance / px / py 三个数组（簇号 ↔ 平面视图像素），
    注意键名是 instance，xany_import.py 两种键名都认
  · bridge_XXXXX.json —— X-AnyLabeling v2.4.0 标注，每簇预置一个 point

在标注闭环里的位置（六类闭环的「桥专项」旁路）：
  常规 xany_export.py 里桥只占一小块、0.1 m/px 看不出桥墩与桥洞 →
  本脚本单独切走廊、放大 3 倍并预置标签 → X-AnyLabeling 人工确认/改标签
  → xany_import.py -d labeling/bridge → cluster_features.py --merge 回写点云

坐标口径（X-AnyLabeling 两种口径，本脚本用**绝对像素**）：
  points 是整数像素 [0, W) × [0, H)，不是 0~1 归一化；
  但注意这里的 y 只落在**平面视图**那一段（0 ~ H-1），
  立面图在画布下方 H+6 ~ H+6+HE，只用于看图、不放标注点。
  imageWidth = W、imageHeight = 整幅画布高（H + 6 + HE），
  读回时 xany_import.py 按 imageHeight 建整幅掩膜，平面段的点照样命中。
  若改成归一化导出，points 会被当成长度不足 1 像素，全部挤到左上角。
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
INPUT_CLOUD = _path("radar_filter/data/6666_polar_cluster.csv")   # 聚类点云 CSV，需 timestamp/x/y/z/instance 列；典型 6666 段
OUTPUT_DIR = _path("labeling/bridge")   # 产出 png + npz + json + classes.txt；典型 labeling/bridge

# ================= 可调节参数 =================
# 桥轴两端点（传感器坐标系，米）。frame 150 上拟合出来的，见 README 12.8
AXIS_A = (-7.0, 26.0)   # 轴起点 (x, y)，典型 (-7.0, 26.0) m
AXIS_B = (26.0, 10.0)   # 轴终点 (x, y)，典型 (26.0, 10.0) m → 桥长约 37 m
CORRIDOR_W = 12.0    # 走廊宽度（垂直桥轴，米）：桥面 + 两侧桥台；典型 12 m（±6 m）
MARGIN_M = 3.0       # 桥轴两端各留多少米；典型 3 m，防止目标被图边切断
PX = 0.03            # 米/像素（比常规标注图细 3 倍）；典型 0.03（对照 xany_export 的 0.1）
DOT_PX = 3           # 每点方块边长（像素）；典型 3
Z_TOP = 8.0          # 高度亮度上限（米）；典型 8 m（桥面 2–3.5 m，留余量给栏杆）
Z_WATER = 0.15       # z ≤ 它算水面；典型 0.15 m，与 cluster.py 的 POLAR_ZMIN 一致
F0, F1 = 100, 200    # 桥出现的帧范围（10–20 s）；典型 100~200 帧
N_FRAMES = 30        # 送出多少帧给人标；典型 30 帧
MIN_PTS = 20         # 走廊内少于该点数的簇不送标；典型 20 点（碎簇标了也不可信）

# 索引 0 未标；1-6 与常规六类完全一致（3 号是「桥」，不再细分桥墩/桥面）
CLASS_NAMES = ["未标", "水面", "岸壁", "桥", "泊位构筑物", "植被", "动态漂浮物"]   # 顺序即 JSON 的 label 名

# 预置规则阈值
DECK_ZMED = 1.5      # 桥面：中位高度下限（米）；典型 1.5 m
DECK_LEN = 4.0       # 桥面：沿轴长度下限（米）；典型 4 m
PIER_LEN = 2.0       # 桥墩：沿轴长度上限（米）；典型 2 m
PIER_DZ = 1.2        # 桥墩：高度跨度下限（米）；典型 1.2 m


def imwrite_unicode(path, img):
    """写 PNG，绕过 cv2.imwrite 在非 ASCII 路径下的静默失败。

    参数：
        path：输出文件路径，可含中文（本项目路径就带「——」长破折号）。
        img：BGR 的 ndarray。
    返回：
        None；编码失败时抛 IOError。
    关键点：
        走 imencode 拿到内存缓冲再 tofile，不经过 Windows 的 ANSI 路径，
        所以中文 / 长路径都能落盘 —— 别改回 cv2.imwrite。
    """
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError("PNG 编码失败: %s" % path)
    buf.tofile(path)


def axis_frame():
    """由 AXIS_A / AXIS_B 建桥轴局部坐标系。

    参数：
        无（用全局 AXIS_A / AXIS_B）。
    返回：
        (a, u, v, L)：a 是轴起点（米，ndarray），u 是单位轴向量，
                      v 是 u 逆时针 90° 的单位法向，L 是桥长（米）。
    关键点：
        v = (-u_y, u_x)，即**左手侧为正**；后面 project / to_pix / 走廊筛选
        全按这个符号约定，改符号会让平面图上下翻。
    """
    a = np.array(AXIS_A, float)
    b = np.array(AXIS_B, float)
    ab = b - a
    L = float(np.linalg.norm(ab))
    u = ab / L
    v = np.array([-u[1], u[0]])       # 左手侧为正
    return a, u, v, L


def project(P, a, u, v):
    """把点投到桥轴坐标系。

    参数：
        P：形状 (n, 2) 的 xy 点阵（米）。
        a, u, v：axis_frame() 返回的原点与两个单位轴。
    返回：
        (s, p)：沿轴坐标与垂直轴坐标（米），与 P 行数相同。
    关键点：
        纯旋转 + 平移，用矩阵乘 D @ u / D @ v 一次算完所有点，不用循环。
    """
    D = P - a
    return D @ u, D @ v               # 沿轴 s、垂直 p


def to_pix(s, p, L):
    """桥轴坐标 (s, p) → 平面视图像素坐标。

    参数：
        s, p：沿轴 / 垂直轴坐标（米），ndarray。
        L：桥长（米），用来定图宽 W。
    返回：
        (xs, ys, W, H)：像素坐标数组 + 画布宽高（像素）。
    关键点：
        · 图宽 W = (L + 2*MARGIN_M) / PX，图高 H = CORRIDOR_W / PX；
        · 和世界坐标系一样要翻 y（CORRIDOR_W/2 - p），因为图像行号向下；
        · 先 clip 再索引：走廊外的点（MARGIN 内）压到边缘，不会越界。
    """
    W = int((L + 2 * MARGIN_M) / PX) + 1
    H = int(CORRIDOR_W / PX) + 1
    xs = np.clip(((s + MARGIN_M) / PX).astype(int), 0, W - 1)
    ys = np.clip(((CORRIDOR_W / 2 - p) / PX).astype(int), 0, H - 1)
    return xs, ys, W, H


def guess_label(z, s, dz):
    """几何先验：桥=水平长条且悬空（含桥墩、栏杆）；贴水的算岸壁；其余植被。

    参数：
        z：该簇所有点的高度（米），ndarray。
        s：该簇所有点沿桥轴的坐标（米），ndarray。
        dz：预留参数，本函数没有用到（高度跨度由 np.ptp(z) 现算）。
    返回：
        int：CLASS_NAMES 的下标 —— 3 桥 / 2 岸壁 / 5 植被。
    关键点：
        · 桥面：中位高度 ≥ DECK_ZMED 且沿轴长度 ≥ DECK_LEN；
        · 桥墩：中位高度 ≥ DECK_ZMED*0.6、沿轴很短（≤ PIER_LEN）、
          但高度跨度 ≥ PIER_DZ —— 短而高的立柱，与桥面同归 3（不细分）；
        · 贴水（zmed < 0.8 m）算岸壁；
        · 其余一律先给植被，靠人工改：这是「先摆一个大致对的标签」的兜底，
          不是可信分类，预置值只是省一次点击。
    """
    zmed = float(np.median(z))
    slen = float(np.ptp(s))
    if zmed >= DECK_ZMED and slen >= DECK_LEN:
        return 3                                  # 桥（长条悬空）
    if zmed >= DECK_ZMED * 0.6 and slen <= PIER_LEN and float(np.ptp(z)) >= PIER_DZ:
        return 3                                  # 桥（短而高的立柱＝桥墩，同归桥）
    if zmed < 0.8:
        return 2                                  # 岸壁/护岸
    return 5                                      # 其余先给植被，人工再改


def export(in_csv=INPUT_CLOUD, out_dir=OUTPUT_DIR, n_frames=N_FRAMES, verbose=True):
    """导出桥走廊的标注图 + npz + X-AnyLabeling 预置 JSON。

    参数：
        in_csv：聚类点云 CSV（需 timestamp / x / y / z / instance 列）。
        out_dir：输出目录，不存在会自动建。
        n_frames：最多导出多少帧（0 或 None 表示全给）；从有桥的帧里等间隔取。
        verbose：是否打印统计。
    返回：
        int：0（供 main 当退出码）。
    关键点：
        · 三步几何：先投影到桥轴、再裁走廊、再旋转成水平方向；
        · 只保留「走廊内」且「点数 ≥ MIN_PTS」的簇，碎簇不送标；
        · 每帧画两张图（上平面、下立面），标注点只落在平面段；
        · npz 键名是 instance（不是 cluster_id），xany_import.py 两种都认。
    """
    # 类别表：X-AnyLabeling 打开该目录时读它建标签栏（六类，不含「未标」）
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "classes.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(CLASS_NAMES[1:]) + "\n")

    # 建桥轴坐标系，再用它把每个点投成 (s, p)
    a, u, v, L = axis_frame()
    df = pd.read_csv(in_csv, usecols=["timestamp", "x", "y", "z", "instance"])
    uts = np.unique(df.timestamp.values)
    # timestamp → 帧号：searchsorted 拿到该时间戳在升序唯一时间戳里的位置（即帧号）
    df["frame"] = np.searchsorted(uts, df.timestamp.values)
    # 先裁到桥出现的帧段，后面的统计只在这个范围里有意义
    df = df[(df.frame >= F0) & (df.frame <= F1)]

    # 走廊筛选：|p| ≤ CORRIDOR_W/2 且 s 落在 [−MARGIN, L+MARGIN] 内
    P = np.c_[df.x.values, df.y.values]
    s, p = project(P, a, u, v)
    keep = (np.abs(p) <= CORRIDOR_W / 2) & (s >= -MARGIN_M) & (s <= L + MARGIN_M)
    df = df[keep].copy()
    df["s"], df["p"] = s[keep], p[keep]

    # 只保留有簇号的点，按簇统计后决定送哪些簇
    cl = df[df.instance > 0]
    # 每簇一行：点数、沿轴范围、高度分位（供 guess_label 定桥面/桥墩/岸壁）
    stat = cl.groupby("instance").agg(n=("s", "size"), s0=("s", "min"), s1=("s", "max"),
                                      zmed=("z", "median"), z0=("z", "min"), z1=("z", "max"))
    stat["len"] = stat.s1 - stat.s0
    # 跳过规则：点数 < MIN_PTS 的碎簇不送标（标了也不可信）
    big = stat[stat.n >= MIN_PTS]
    if verbose:
        print("桥轴 %.1f m，走廊 ±%.0f m；%d 簇，其中 %d 簇 >=%d 点"
              % (L, CORRIDOR_W / 2, len(stat), len(big), MIN_PTS))

    # 选帧：先取有「大簇」的帧，再用 linspace 等间隔抽 n_frames 帧
    per_frame = cl[cl.instance.isin(big.index)].groupby("frame").size()
    frames = list(per_frame.sort_index().index)
    if n_frames and len(frames) > n_frames:
        idx = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
        frames = [frames[i] for i in sorted(set(idx))]
    if verbose:
        print("桥出现 %d 帧，导出其中 %d 帧" % (len(per_frame), len(frames)))

    n_cluster = 0
    for fid in frames:
        g = df[df.frame == fid]
        g = g[g.instance.isin(big.index)]
        if g.empty:
            continue
        # 平面视图像素化（每帧尺寸一样，W/H 由桥长和走廊宽度决定）
        xs, ys, W, H = to_pix(g.s.values, g.p.values, L)
        HE = int(Z_TOP / PX) + 1                       # 立面高度（z 0~Z_TOP）
        # 画布 = 平面视图 H + 6 像素分隔带 + 立面 HE
        canvas = np.zeros((H + 6 + HE, W, 3), np.uint8)

        zw = g.z.values <= Z_WATER                     # 水面垫底
        if zw.any():
            canvas[ys[zw], xs[zw]] = (85, 55, 35)
            canvas = cv2.dilate(canvas, np.ones((2, 2), np.uint8))
        # 按高度映射 TURBO 假彩：低=蓝、高=红，一眼看出桥面与水面
        col = np.clip(np.abs(g.z.values) / Z_TOP * 255, 0, 255).astype(np.uint8)
        rgb = cv2.applyColorMap(col.reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0, :]
        canvas[ys[~zw], xs[~zw]] = rgb[~zw]
        canvas = cv2.dilate(canvas, np.ones((DOT_PX, DOT_PX), np.uint8))

        # ---- 下半：沿桥轴的立面（z 纵轴）—— 桥洞在这里最直观 ----
        yz = (H + 6 + np.clip((Z_TOP - g.z.values) / Z_TOP * (HE - 1), 0, HE - 1)).astype(int)
        canvas[yz[zw], xs[zw]] = (85, 55, 35)
        canvas[yz[~zw], xs[~zw]] = rgb[~zw]
        cv2.line(canvas, (0, H + 2), (W, H + 2), (60, 60, 60), 1)
        # 高度刻度：每 2 m 一条横线并标 "Nm"（画布 y 向下，所以 Z_TOP - zk）
        for zk in range(2, int(Z_TOP) + 1, 2):
            yy = H + 6 + int((Z_TOP - zk) / Z_TOP * (HE - 1))
            cv2.line(canvas, (0, yy), (W, yy), (35, 35, 35), 1)
            cv2.putText(canvas, "%dm" % zk, (2, yy - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1)

        for k in range(0, int(L) + 1, 5):               # 每 5 m 一条刻度
            xx = int((k + MARGIN_M) / PX)
            if 0 <= xx < W:
                cv2.line(canvas, (xx, H - 8), (xx, H - 1), (70, 70, 70), 1)
                cv2.putText(canvas, "%dm" % k, (xx + 2, H - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1)
        # 标题：帧号、时间（0.1 s/帧）、桥长、比例尺
        cv2.putText(canvas, "frame %d  t=%.1fs  bridge %.0fm  %.2f m/px"
                    % (fid, fid * 0.1, L, PX), (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        name = "bridge_%05d" % fid
        imwrite_unicode(os.path.join(out_dir, name + ".png"), canvas)
        # npz：簇号 + 每个点在平面视图里的像素（键名 instance，读回端两种都认）
        np.savez_compressed(os.path.join(out_dir, name + ".npz"),
                            instance=g.instance.values.astype(np.int64),
                            px=xs, py=ys)

        shapes = []
        # 每簇一个预置 point，取该簇最密像素（不是质心）；标签走 guess_label 的几何先验
        for c in np.unique(g.instance.values):
            m = g.instance.values == c
            key = xs[m] * H + ys[m]
            uu, cc = np.unique(key, return_counts=True)
            pick = uu[cc.argmax()]
            lab = guess_label(g.z.values[m], g.s.values[m], None)
            shapes.append({"label": CLASS_NAMES[lab],
                           "points": [[int(pick // H), int(pick % H)]],
                           "group_id": None, "shape_type": "point",
                           "flags": {}, "description": "c%d" % int(c)})
            n_cluster += 1
        # 写 JSON：绝对像素；imageHeight 是整幅画布高（含立面段），imageWidth = W
        with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8") as fh:
            json.dump({"version": "2.4.0", "flags": {}, "shapes": shapes,
                       "imagePath": name + ".png", "imageData": None,
                       "imageHeight": int(canvas.shape[0]), "imageWidth": W}, fh, ensure_ascii=False, indent=1)

    if verbose:
        print("完成：%s（%d 帧，%d 个待标簇）" % (out_dir, len(frames), n_cluster))
    return 0


def main():
    """命令行入口：解析参数并调用 export()。

    返回：
        int：export() 的返回值（0 = 成功），由 __main__ 传给 raise SystemExit。
    关键点：
        -i / -o / --frames 默认值来自文件顶部常量；桥轴端点 AXIS_A / AXIS_B
        故意没有做成命令行参数——换桥要重拟合，应该改常量并留下记录。
    """
    ap = argparse.ArgumentParser(description="桥梁走廊专项标注导出")
    ap.add_argument("-i", "--input", default=INPUT_CLOUD)
    ap.add_argument("-o", "--out-dir", default=OUTPUT_DIR)
    ap.add_argument("--frames", type=int, default=N_FRAMES, help="导出多少帧，默认 %d" % N_FRAMES)
    a = ap.parse_args()
    return export(a.input, a.out_dir, a.frames)


if __name__ == "__main__":
    raise SystemExit(main())