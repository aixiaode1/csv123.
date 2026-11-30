#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把雷达点云 CSV 渲染成“感知结果图”风格：深色底、按高度着色、无坐标轴、可叠加 3D 框。

输入：LIDAR\\*_radar.csv（列：timestamp, range, ..., x, y, z, ...）
      可选 --boxes boxes.csv（列：cx,cy,cz,dx,dy,dz,yaw，单位米/度）
data：outputs\\<名>_render.png

用法：
    python render_pointcloud.py                              # 用文件顶部 START_S / END_S
    python render_pointcloud.py --start 2 --end 3            # 直接指定起止秒
    python render_pointcloud.py --start 2 --duration 0.5     # 也可用“起点 + 时长”
    python render_pointcloud.py "LIDAR\\yyy_radar.csv" --stride 8 --view 8,-70
    python render_pointcloud.py --boxes boxes.csv

用途：
    把点云 CSV 渲染成「感知结果图」风格：深色底、按高度着色、无坐标轴、可叠加
    3D 框。用于交付截图与人工目视检查聚类/去畸变结果，不参与任何计算。

输入：
    LIDAR 目录下的点云 CSV（列：timestamp, range, ..., x, y, z, ...，单位米）；
    可选 --boxes boxes.csv（列：cx,cy,cz,dx,dy,dz,yaw，长度单位米、角度单位度）。

输出：
    PNG（默认 OUTPUT_DIR/<输入名>_render.png，dpi=170，深色背景）；
    stdout 打印保存路径、点数、时间窗与 x/y 范围。

在流水线里的位置：
    位于去畸变 + 聚类之后：只读它们的产物 CSV 做可视化，不改数据、不回写，
    因此调整本脚本的配色/视角不会影响上游结果。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- 路径配置（输入 + data） ----------------
# 默认输入取 radar_filter 的产物：去畸变 + 聚类后的点云表（含 timestamp/x/y/z）
DEFAULT_CSV = r"E:\pycharm project\pacp——csv\radar_filter\data\6666_radar_deskew_cluster.csv"  # 输入：默认点云 CSV
OUTPUT_DIR = r"/outputs"  # data：渲染图输出目录，-o 可覆盖

# ---------------- 时间窗（直接改这两行，命令行可临时覆盖） ----------------
START_S = 14.0        # 从第几秒开始（相对第一行的时间戳）
END_S = 15.0          # 到第几秒结束；写 None 表示一直读到文件末尾

BG = "#05070f"            # 深色背景
POINT_CMAP = "turbo"      # 高度着色：蓝 → 青 → 绿 → 黄 → 红
BOX_COLOR = "#ff2b2b"     # 3D 框颜色


def load_points(path, stride=3, max_points=300000, start=0.0, end=None):
    """读 CSV 的 timestamp/x/y/z，截取 [start, end] 秒区间，并按 stride 抽样。

    参数：
        path       : 点云 CSV 路径（utf-8-sig，兼容 Excel 导出的 BOM）。
        stride     : 每 N 个点取 1 个，默认 3；只影响画图密度，不改原始数据。
        max_points : 最多返回多少个点，默认 300000，防止散点太多拖死渲染。
        start      : 起始秒（相对第一行时间戳），默认 0.0。
        end        : 结束秒；None 表示一直读到文件末尾。

    返回：
        (ts, xs, ys, zs) 四个 np.ndarray，等长、按下标一一对应（秒 / 米）。

    关键点：
        - 先读第一行的 timestamp 建立 t0，之后所有比较都用 t - t0，
          换一份抓包不必改时间窗参数；
        - t - t0 < start 就 continue（还没到），t - t0 > end 直接 break
          （CSV 按时间递增，过了终点后面不用再看）；
        - 缺列或非数字的行用 try/except 跳过，不让一行坏数据毁掉整张图；
        - i % stride 用文件里的行号，抽样点因此在时间窗内均匀分布。
    """
    import csv
    ts, xs, ys, zs = [], [], [], []
    t0 = None
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            try:
                t = float(row["timestamp"])
                x = float(row["x"]); y = float(row["y"]); z = float(row["z"])
            except (KeyError, ValueError):
                continue
            if t0 is None:
                t0 = t
            if t - t0 < start:                       # 还没到起点
                continue
            if end is not None and t - t0 > end:     # 过了终点，收工
                break
            if i % stride:
                continue
            ts.append(t); xs.append(x); ys.append(y); zs.append(z)
            if len(xs) >= max_points:
                break
    return (np.asarray(ts), np.asarray(xs), np.asarray(ys), np.asarray(zs))


def draw_box(ax, cx, cy, cz, dx, dy, dz, yaw_deg):
    """在 3D 轴上画一个立方体线框，yaw 绕 z 轴旋转。

    参数：
        ax       : matplotlib 的 3D Axes（projection="3d"）。
        cx,cy,cz : 框中心，单位米。
        dx,dy,dz : 框的长宽高，单位米（内部各取一半作为半边长 hx/hy/hz）。
        yaw_deg  : 绕 z 轴的偏航角，单位度（内部转成弧度）。

    返回：
        无返回值，直接往 ax 上画 12 条棱。

    关键点：
        - 8 个顶点由 sx/sy/sz 取 ±1 的三重循环生成，顺序固定；下面的 idx
          就是按这个顺序连边，先角点后 12 条棱，保证不会画出对角线；
        - 水平面内先绕中心旋转 (px, py)：
          x' = cx + px*cos - py*sin，y' = cy + px*sin + py*cos，
          z 方向不参与旋转，直接加 sz*hz；
        - 线宽 1.8、颜色 BOX_COLOR，保证深色底上依然醒目。
    """
    hx, hy, hz = dx / 2, dy / 2, dz / 2
    yaw = np.radians(yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    idx = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
           (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    corners = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                px, py = sx * hx, sy * hy
                corners.append((cx + px * c - py * s, cy + px * s + py * c, cz + sz * hz))
    for a, b in idx:
        ax.plot([corners[a][0], corners[b][0]],
                [corners[a][1], corners[b][1]],
                [corners[a][2], corners[b][2]], color=BOX_COLOR, lw=1.8)


def load_boxes(path):
    """读 3D 框 CSV，返回 [(cx, cy, cz, dx, dy, dz, yaw), ...]。

    参数：
        path : boxes.csv 路径；None 或文件不存在时返回空列表（不报错）。

    返回：
        list[tuple]，每行一个框：中心 cx/cy/cz（米）、尺寸 dx/dy/dz（米）、
        yaw（度，绕 z 轴）。坏行（缺列 / 非数字）跳过，不影响其它框。

    关键点：
        用 DictReader 按列名取值，列顺序无关；文件缺失时静默返回空列表，
        因为 3D 框只是可选叠加项，没有它点云图照样能出。
    """
    import csv
    out = []
    if not path or not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                out.append(tuple(float(row[k]) for k in
                                 ("cx", "cy", "cz", "dx", "dy", "dz", "yaw")))
            except (KeyError, ValueError):
                continue
    return out


# ---------------- 主流程：读点 → 3D 渲染 → 存图 ----------------
def main(argv=None):
    """命令行入口：解析参数 → 读点 → 建 3D 轴 → 画点与框 → 存 PNG。

    参数：
        argv : 参数列表，None 表示用 sys.argv[1:]。

    返回：
        进程退出码：0 成功；1 时间窗内没有点；2 输入文件不存在。

    关键点：
        - 时间窗优先级：--duration > --end > 文件顶部 END_S，起点同理；
          既能「改两行常量直接跑」，也能命令行临时覆盖；
        - 视窗用分位数收紧（1/99、z 取 2/98），少量远点不会把主体压成一小团；
        - 关掉坐标轴、网格、pane 与轴线，只保留纯深色的感知结果图观感；
        - savefig 显式传 facecolor=BG，否则存出来的背景会变白。
    """
    ap = argparse.ArgumentParser(description="点云 CSV → 感知结果风格渲染图")
    ap.add_argument("csv", nargs="?", default=DEFAULT_CSV)
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--stride", type=int, default=3, help="每 N 个点取 1 个")
    ap.add_argument("--start", type=float, default=None,
                    help="起始秒（相对第一行）；默认取文件顶部 START_S = %s" % START_S)
    ap.add_argument("--end", type=float, default=None,
                    help="结束秒；默认取文件顶部 END_S = %s" % END_S)
    ap.add_argument("--duration", type=float, default=None,
                    help="取多长（秒）；给了它就等价于 end = start + duration")
    ap.add_argument("--boxes", default=None, help="3D 框 CSV（cx,cy,cz,dx,dy,dz,yaw）")
    ap.add_argument("--view", default="12,-65", help="视角：仰角,方位角")
    ap.add_argument("--size", type=float, default=1.0, help="点大小")
    args = ap.parse_args(argv)

    # 时间窗优先级：命令行 > 文件顶部常量
    start = START_S if args.start is None else args.start
    # duration 与 end 互斥：同时给时以 duration 为准，终点 = start + duration
    if args.duration is not None:
        end = start + args.duration
    elif args.end is not None:
        end = args.end
    else:
        end = END_S

    path = os.path.abspath(args.csv)
    if not os.path.isfile(path):
        print("找不到文件: %s" % path, file=sys.stderr)
        return 2

    # 按时间窗 + stride 抽样读点；stride 至少取 1，防止后面的取模出错
    ts, x, y, z = load_points(path, max(1, args.stride), start=start, end=end)
    if len(x) == 0:
        print("时间窗 [%s, %s] 内没有点，放宽 --start/--end" % (start, end), file=sys.stderr)
        return 1

    out = args.out or os.path.join(
        OUTPUT_DIR, os.path.splitext(os.path.basename(path))[0] + "_render.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    # 用分位数收紧视窗，避免少量远点把画面撑空
    # 分位数视窗而不是 min/max：远点/噪点不会把主体压成画面中间的一小团
    xl = np.percentile(x, [1, 99]); yl = np.percentile(y, [1, 99]); zl = np.percentile(z, [2, 98])
    xr, yr, zr = xl[1] - xl[0], yl[1] - yl[0], max(zl[1] - zl[0], 1.0)

    # 视角由 --view "仰角,方位角" 给出，默认 12,-65 接近俯视略带侧倾
    elev, azim = (float(v) for v in args.view.split(","))
    fig = plt.figure(figsize=(12, 7.5), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d", facecolor=BG)
    ax.set_facecolor(BG)

    # 按高度着色，vmin/vmax 取 z 的 2%/98%；depthshade=False 避免远近混色
    ax.scatter(x, y, z, c=z, cmap=POINT_CMAP, vmin=zl[0], vmax=zl[1],
               s=args.size, alpha=0.9, depthshade=False, edgecolors="none")
    # 可选叠加 3D 框：boxes.csv 每行一个目标（长度米、yaw 度）
    for b in load_boxes(args.boxes):
        draw_box(ax, *b)

    ax.view_init(elev=elev, azim=azim)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_zlim(zl[0] - 1, zl[1] + 1)
    # 纵横比按数据实际范围给，z 再乘 2.2 做视觉拉伸，否则薄片场景看不见高度
    ax.set_box_aspect((xr, yr, zr * 2.2))
    ax.set_axis_off()
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
        axis.line.set_visible(False)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    # 存盘必须显式给 facecolor，否则保存出来的 PNG 背景会变白
    fig.savefig(out, dpi=170, facecolor=BG)
    print("已保存: %s (%.0f KB)  点数 %d  时间窗 [%s, %s] 秒  x[%.0f,%.0f] y[%.0f,%.0f]"
          % (out, os.path.getsize(out) / 1024, len(x), start, end,
             xl[0], xl[1], yl[0], yl[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
