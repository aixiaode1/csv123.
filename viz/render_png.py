#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""render_png.py —— pcap 直接出「清晰」点云照片（不经过 CSV / PCD）

为了看清建筑、桥梁这类结构：

  1. 配色只用一个色系（深蓝 → 亮蓝 → 白），不做彩虹，结构边缘不会被花颜色糊掉；
  2. 纯黑底、满不透明度、200 dpi，点小但不透明，墙线和桥沿不会“起毛”；
  3. 主图是俯视图（等比例、无透视变形），另有侧视图 x-z（看桥拱/立面）和 3D；
  4. 单帧只有 100 ms 数据，建筑偏稀 → `--accum 10` 把 1 秒叠起来立刻变实心
     （雷达基本不动才这么用；车在跑会拖影，那就 --accum 1）。

照片写到项目根的 outputs\\：
    <抓包名>_f0000_top.png   俯视
    <抓包名>_f0000_side.png  侧视（x-z）
    <抓包名>_f0000_3d.png    3D 透视

用法：
    python render_png.py                                    # 99999.pcapng，4 组，俯视+侧视
    python render_png.py "E:\\lidardata\\7777.pcapng" --count 6 --every 20 --accum 10
    python render_png.py --views top,side,3d --denoise
    python render_png.py --skip 300 --count 1               # 跳到 30 秒处
    python render_png.py --inspect                          # 只看抓包结构，不出图

【输入】
    Mid-360 雷达抓包（.pcapng / .pcap，默认 E:\\lidardata\\99999.pcapng），
    由 pc_lib.iter_frames 解成逐帧点云；一帧默认 100 ms 数据（--frame-ms），
    坐标单位 m（x 前、y 左、z 上，原点在雷达），单帧几千到几万点。
    可选输入：--inspect 只读抓包结构，不读点。

【输出】
    写到 <工程根>\\outputs\\（或 -o 指定目录，目录不存在会自动 mkdir）：
        <抓包名>_f%04d_top.png   俯视图（x-y 平面，等比例，1920×1920 px）
        <抓包名>_f%04d_side.png  侧视图（x-z 立面，宽 2500 px，高按立面比例 3~8 英寸）
        <抓包名>_f%04d_3d.png    三维透视图（elev/azim 可调）
        <抓包名>_grid.png        所有视角的总览拼图（--no-grid 关闭）
    全部为 200 dpi、纯黑底 PNG，单张约 200~400 KB。

【用途】
    给论文 / 汇报快速出「结构看得清」的点云照片；在无显示器的机器上（Agg 后端）
    批量出图；出图前顺手用 --inspect 检查某一秒的点云质量和抓包帧结构。
    依赖：numpy、matplotlib（强制 Agg 后端）；可选 scipy（--denoise）、
    pillow（make_grid 拼总览，PIL 在函数内才 import）。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")          # 必须早于 pyplot：无显示环境（服务器/CI）下用 Agg 才能出图
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

try:
    from pc_lib import inspect, iter_frames   # 同目录的抓包解析：inspect 打印结构，iter_frames 逐帧给点云
except ImportError:                           # 从工程根用 `python viz\render_png.py` 跑时，viz/ 不一定在 sys.path 上
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pc_lib import inspect, iter_frames

HERE = os.path.dirname(os.path.abspath(__file__))      # 本文件所在目录：<工程根>\viz
PROJECT = os.path.dirname(HERE)                        # 工程根目录（viz 的上一级）
PHOTO_DIR = os.path.join(PROJECT, "outputs")           # 默认出图目录：<工程根>\outputs（不存在会创建）
DEFAULT_PCAP = r"E:\lidardata\99999.pcapng"            # 默认抓包路径；典型值 99999.pcapng，可用第一个位置参数覆盖

BG = "#000000"        # 背景色：纯黑，稀疏点才显得亮；十六进制 RGB
FG = "#8fa3b8"        # 前景色：脚注文字与色标刻度的灰蓝；十六进制 RGB
RING = "#1a2430"      # 参考线色：距离环和 z=0 基线，只比背景亮一点，不抢主体

HEIGHT_CMAP = LinearSegmentedColormap.from_list(       # 按高度上色用的色标（5 个控制点）
    "clarity", ["#0f3155", "#2a77a8", "#74c3e8", "#cfeaff", "#ffffff"])
# ↑ HEIGHT_CMAP：深蓝 → 亮蓝 → 白，单色系（不做彩虹），对应高度 0~60 m 常见区间，避免彩边糊掉结构轮廓
INTENSITY_CMAP = LinearSegmentedColormap.from_list(    # 按反射率上色用的色标（4 个控制点）
    "grayish", ["#0b0f13", "#3d444c", "#8d949c", "#ffffff"])
# ↑ INTENSITY_CMAP：近黑 → 灰 → 白，对应 intensity 典型范围 0~255（未归一化，vmin/vmax 交给 scatter 自动定）

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]   # 依次回退，保证中文标题/色标能显示
plt.rcParams["axes.unicode_minus"] = False                                       # 负号用 ASCII，避免缺字形时出现方块


# ------------------------------------------------------------------ 预处理
def denoise(xyz, radius=0.15, min_neighbors=3):
    """去孤立噪点：半径 radius 内邻居少于 min_neighbors 就丢。

    只对 25 m 内做——远处本来就点稀，同一个半径会把建筑山墙当噪声删掉。

    参数：
        xyz: (N, 3) 点云数组，单位 m。
        radius: KD 树查询半径，单位 m；典型值 0.15（15 cm）。
        min_neighbors: 保留一个点所需的最少邻居数；典型值 3。
    返回：
        (M, 3) 数组，M <= N（顺序会变：先近处幸存点、再原样接上远处点）；
        点数不足 10、全是远点、或没装 scipy 时直接返回原数组。
    副作用：
        无；仅在缺 scipy 时往 stderr 打一行“跳过去噪”。
    """
    try:
        from scipy.spatial import cKDTree            # 可选依赖：没装就整体跳过，不影响出图
    except ImportError:
        print("没装 scipy，跳过去噪", file=sys.stderr)
        return xyz
    if len(xyz) < 10:                               # 点太少没有统计意义，也省得建树
        return xyz
    near = np.hypot(xyz[:, 0], xyz[:, 1]) <= 25.0    # 只对 25 m 内的近场做去噪（远场点稀，容易误删）
    if not near.any():
        return xyz
    tree = cKDTree(xyz[near])                       # 只喂近场点建树，查询量小很多
    cnt = np.asarray(tree.query_ball_point(xyz[near], radius, return_length=True))
    # return_length=True 只回邻居个数（不回索引列表），内存从 O(N·k) 降到 O(N)
    return np.vstack([xyz[near][cnt >= min_neighbors], xyz[~near]])   # 近场筛完 + 远场原样拼回


def _limits(xyz, rng):
    """算一组出图共用的范围量：水平半径 + 高度上下限（三个视角用同一套，比例才一致）。

    参数：
        xyz: (N, 3) 点云，单位 m。
        rng: 显示半径，单位 m；> 0 直接用，<= 0 按 99.5% 分位自动估。
    返回：
        (r, zlo, zhi)：r 水平半径（m），zlo/zhi 高度下限/上限（m，取 1% / 99% 分位）。
        高度跨度不足 1 m 时会向上下各撑 0.5 m，避免 zlim 退化成一个点。
    """
    if rng > 0:
        r = float(rng)
    else:
        # 自动半径：99.5% 分位丢掉零星飞点，再夹到 [8, 70] m——太小看不清场地，太大点被摊薄
        r = float(np.clip(np.percentile(np.hypot(xyz[:, 0], xyz[:, 1]), 99.5), 8.0, 70.0))
    zlo = float(np.percentile(xyz[:, 2], 1.0))       # 1% 分位当下限，滤掉地面以下的飞点
    zhi = float(np.percentile(xyz[:, 2], 99.0))      # 99% 分位当上限，滤掉高空噪点
    if zhi - zlo < 1.0:                              # 纯平面数据（跨度 < 1 m）：强行撑开，否则 colormap 全挤在一个值
        zlo, zhi = zlo - 0.5, zlo + 0.5
    return r, zlo, zhi


def _colors(xyz, inten, mode, zlo, zhi):
    """按 mode 决定 scatter 的着色数组、色标和归一化范围。

    参数：
        xyz: (N, 3) 实际参与绘制的点（已按范围裁过）。
        inten: 反射率数组或 None；长度必须与 xyz 对齐才会被采用。
        mode: "intensity"（按反射率）或 "height"（默认，按 z）。
        zlo, zhi: 高度着色时的裁剪上下限，单位 m。
    返回：
        (c, cmap, vmin, vmax)。按反射率时 vmin/vmax 为 None —— 交给 matplotlib
        自动归一化，同时上层据此判断“不画色标”。
    """
    if mode == "intensity" and inten is not None and len(inten) == len(xyz):
        return np.asarray(inten, np.float32), INTENSITY_CMAP, None, None
    return np.clip(xyz[:, 2], zlo, zhi), HEIGHT_CMAP, zlo, zhi   # 超范围的高度夹到端点色，色标刻度才线性


def _cbar(fig, sc, label, ax):
    """在坐标轴右侧挂一条细色标，并把文字调成暗灰蓝以配黑底。

    参数：
        fig: matplotlib Figure。
        sc: scatter 返回的 PathCollection（提供 值→颜色 的映射）。
        label: 色标标题，中文且把单位写进去（如“高度 m (0.0~35.0)”）。
        ax: 色标依附的坐标轴。
    返回：
        None。
    副作用：
        在 fig 上新增一条 colorbar 轴（fraction=0.026 很窄，pad=0.008 贴边），
        并把边框设为不可见。
    """
    cb = fig.colorbar(sc, ax=ax, fraction=0.026, pad=0.008)
    cb.outline.set_visible(False)                                  # 去掉色标外框，黑底上更干净
    cb.ax.tick_params(colors=FG, labelsize=7, length=2)            # 刻度文字用 FG 色、7 pt，不易读但省地方
    cb.set_label(label, color=FG, fontsize=8)


def _auto_size(n, r, width_px, dpi, factor=1.35, lo=0.8, hi=8.0):
    """按点密度算点大小：让点的直径 ≈ factor × 平均点间距，表面才会连成片。

    点间距(px) = 画布宽(px)/2 × sqrt(π/n)：n 个点撒在半径 r 的圆盘上，
    每点占面积 πr²/n。点太少（单帧）时会被上限截住，此时只能靠 --accum。

    参数：
        n: 参与绘制的点数。
        r: 显示半径，单位 m（此处不直接用，尺寸以像素估算）。
        width_px: 画布宽度，单位 px（= figsize 宽 × dpi）。
        dpi: 出图 dpi；用于把像素直径换回 matplotlib 的 pt²。
        factor: 点直径相对平均间距的倍率，典型值 1.35（>1 才会互相搭接成面）。
        lo, hi: 返回面积的下限/上限，单位 pt²；典型值 0.8 / 8.0。
    返回：
        scatter 的 s（面积，单位 pt²，已 clip 到 [lo, hi]）。
    """
    if n <= 1:
        return lo
    spacing_px = width_px / 2.0 * np.sqrt(np.pi / n)     # 每个点平均占的直径（px）
    d_px = np.clip(spacing_px * factor, 1.2, 40.0)       # 直径夹在 1.2~40 px，防极端值
    s = (d_px / (dpi / 72.0)) ** 2                       # px → pt → 面积（matplotlib 的 s 是 pt²）
    return float(np.clip(s, lo, hi))


def _finish(fig, out_path):
    """把 figure 存成 PNG 并立刻释放，返回写出的路径。

    参数：
        fig: matplotlib Figure。
        out_path: 目标 PNG 路径（可能含中文和长破折号 `——`）。
    返回：
        out_path 原样返回，方便调用方收集进 written 列表。
    副作用：
        写文件（200 dpi、纯黑底，保持图内透明/黑底一致）；plt.close(fig) 释放画布，
        批量出图时内存不会越攒越多。

    为什么这里用 fig.savefig 而不是 cv2.imwrite：
        工程路径形如 E:\\pycharm project\\pacp——csv\\，含中文和长破折号 `——`。
        cv2.imwrite 走 OpenCV 的窄字符（ANSI）文件接口，在 Windows 上遇到非 ASCII
        路径会静默返回 False、一个字节都不写（或写到乱码路径），还不抛异常，
        排查起来非常费劲——这是本项目刻意避开它的原因。
        matplotlib 的 savefig 把路径交给 Python 自己的 open()（UTF-8 路径安全），
        画布由 Agg 直接编码成 PNG，既不吃路径的亏，也省掉 RGB→BGR 的转换。
        若真要用 OpenCV 写单张图，正确姿势是 cv2.imencode(".png", img) 拿到内存
        buffer 再 buf.tofile(path)——tofile 也走 Python 文件接口，中文路径同样安全；
        本项目没这个需求，所以保持 savefig 不变。
    """
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)
    return out_path


# ------------------------------------------------------------------ 三种视角
def draw_top(xyz, inten, out_path, rng=0.0, size=1.6, title="", mode="height"):
    """画俯视图（x-y 平面，等比例 1:1，无透视变形），最能看到路网和建筑轮廓。

    参数：
        xyz: (N, 3) 点云，单位 m。
        inten: 反射率数组或 None。
        out_path: 输出 PNG 路径。
        rng: 显示半径，单位 m；<= 0 自动（见 _limits）。
        size: 点面积，单位 pt²（matplotlib 的 s）；<= 0 按点密度自动（见 _auto_size）。
        title: 左下角脚注（抓包名 / 帧号 / 时间 / 点数）。
        mode: "height"（默认按 z 上色）或 "intensity"。
    返回：
        写出的路径；入参点云为空、或按 r 裁完为空时返回 None（不建文件也不报错）。
    副作用：
        新建 figure、写 PNG，随后由 _finish 关闭 figure。
    """
    if len(xyz) == 0:
        return None
    r, zlo, zhi = _limits(xyz, rng)
    # 只用 r×r 的方形窗口内的点（俯视图本来就是方图，裁成方形不浪费分辨率）
    p = xyz[np.abs(xyz[:, 0]) <= r]
    p = p[np.abs(p[:, 1]) <= r]
    if len(p) == 0:
        return None
    # 坐标 → 像素：xlim/ylim 都设成 ±r，再加 set_aspect("equal")，
    # 于是 1 m 在横竖两个方向都是同样的像素数，比例尺不会被拉伸
    c, cmap, vmin, vmax = _colors(p, inten, mode, zlo, zhi)
    if size <= 0:
        size = _auto_size(len(p), r, 9.6 * 200, 200)     # 画布宽 9.6 in × 200 dpi = 1920 px

    # 画布尺寸：9.6×9.6 英寸 × 200 dpi = 1920×1920 px（正方形，配俯视图）
    fig, ax = plt.subplots(figsize=(9.6, 9.6), facecolor=BG)
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.004, top=0.996)   # 几乎铺满，边距只留几像素
    ax.set_facecolor(BG)

    # 距离环：每 20 m 一圈，环上 45° 方向标“20m/40m…”，给读者一个尺度感（不挡点，zorder=0）
    for rr in range(20, int(r) + 1, 20):
        ax.add_patch(Circle((0, 0), rr, fill=False, ec=RING, lw=0.7, zorder=0))
        ax.text(rr * 0.7071, rr * 0.7071, " %dm" % rr, color=RING, fontsize=7, zorder=0)

    # 主散点：c=c（高度或反射率），linewidths=0 + edgecolors="none" 让点保持实心小方块，不“起毛”
    sc = ax.scatter(p[:, 0], p[:, 1], c=c, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=size, linewidths=0, edgecolors="none", zorder=2)
    # 原点处的橙色三角 = 雷达（自车）位置与朝向，方便判断画面中心
    ax.plot([0], [0], marker="^", color="#ff5d3b", ms=8, zorder=3)
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_aspect("equal")                       # 1:1 等比例，桥墩/墙体不会被压扁
    ax.set_xticks([])                            # 俯视图不画刻度，只留距离环
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)                    # 去掉四周边框，纯黑底更接近“照片”观感
    if vmin is not None:                          # vmin 为 None 表示按反射率着色，不画“高度”色标
        _cbar(fig, sc, "高度 m (%.1f~%.1f)" % (vmin, vmax), ax)
    fig.text(0.010, 0.008, title, color=FG, fontsize=9)     # 左下角脚注
    return _finish(fig, out_path)


def draw_side(xyz, inten, out_path, rng=0.0, size=1.6, title="", mode="height"):
    """x-z 立面：桥拱、桥墩、多层建筑最直观（等比例，不压扁）。

    参数：
        xyz: (N, 3) 点云，单位 m。
        inten: 反射率数组或 None。
        out_path: 输出 PNG 路径。
        rng: 水平显示半径，单位 m；<= 0 自动（见 _limits）。
        size: 点面积，单位 pt²；<= 0 自动。
        title: 左下角脚注。
        mode: "height" 或 "intensity"。
    返回：
        输出路径；没有可画的点时返回 None。
    副作用：
        新建 figure、写 PNG 并关闭；画布高度按“高度跨度 / 宽度跨度”自适应。
    """
    if len(xyz) == 0:
        return None
    r, zlo, zhi = _limits(xyz, rng)
    # 纵向也裁一下（上下各放宽 2 m），避免个别飞点把立面比例撑坏
    p = xyz[np.abs(xyz[:, 0]) <= r]
    p = p[(p[:, 2] > zlo - 2) & (p[:, 2] < zhi + 2)]
    if len(p) == 0:
        return None
    c, cmap, vmin, vmax = _colors(p, inten, mode, zlo, zhi)
    if size <= 0:
        size = _auto_size(len(p), r, 12.5 * 200, 200)    # 画布宽 12.5 in × 200 dpi = 2500 px

    # 画布尺寸：宽固定 12.5 英寸；高按 2r 与高度跨度的真实比值算，再夹到 [3.0, 8.0] 英寸
    h = max(3.0, 12.5 * (zhi - zlo + 2.0) / (2 * r))
    fig, ax = plt.subplots(figsize=(12.5, min(h, 8.0)), facecolor=BG)
    fig.subplots_adjust(left=0.004, right=0.972, bottom=0.01, top=0.99)    # 右边留 2.8% 给色标
    ax.set_facecolor(BG)
    ax.axhline(0.0, color=RING, lw=0.8, zorder=0)        # z=0 基线（水面/地面参考），很细，不抢点
    sc = ax.scatter(p[:, 0], p[:, 2], c=c, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=size, linewidths=0, edgecolors="none", zorder=2)
    ax.set_xlim(-r, r)
    ax.set_ylim(zlo - 1, zhi + 1)
    ax.set_aspect("equal")                               # 立面必须等比例，否则桥拱形状会失真
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if vmin is not None:
        _cbar(fig, sc, "高度 m (%.1f~%.1f)" % (vmin, vmax), ax)
    fig.text(0.010, 0.008, title, color=FG, fontsize=9)
    return _finish(fig, out_path)


def draw_3d(xyz, inten, out_path, rng=0.0, size=1.2, elev=24.0, azim=-62.0,
            title="", mode="height"):
    """三维透视散点图：看整体体量、桥面和桥墩的空间关系。

    参数：
        xyz: (N, 3) 点云，单位 m。
        inten: 反射率数组或 None。
        out_path: 输出 PNG 路径。
        rng: 水平显示半径，单位 m；<= 0 自动（见 _limits）。
        size: 点面积，单位 pt²；<= 0 自动（factor=1.0、上限 4.0，3D 里点大会互相遮挡）。
        elev: 仰角，单位度；典型值 24。
        azim: 方位角（azimuth），单位度；典型值 -62。
        title: 左下角脚注。
        mode: "height" 或 "intensity"。
    返回：
        输出路径；没有可画的点时返回 None。
    副作用：
        新建 3D figure、写 PNG 并关闭；关掉面板、网格和三轴线条，只留点。
    """
    if len(xyz) == 0:
        return None
    r, zlo, zhi = _limits(xyz, rng)
    p = xyz[np.abs(xyz[:, 0]) <= r]
    p = p[np.abs(p[:, 1]) <= r]
    if len(p) == 0:
        return None
    c, cmap, vmin, vmax = _colors(p, inten, mode, zlo, zhi)
    if size <= 0:
        size = _auto_size(len(p), r, 12.5 * 200, 200, factor=1.0, hi=4.0)   # 3D 里点要更小，否则前后遮挡

    # 画布尺寸：12.5×8.4 英寸 × 200 dpi = 2500×1680 px（宽幅，适合放近透视图）
    fig = plt.figure(figsize=(12.5, 8.4), facecolor=BG)
    ax = fig.add_subplot(111, projection="3d", facecolor=BG)
    fig.subplots_adjust(left=0.0, right=0.96, bottom=0.0, top=0.98)
    ax.set_facecolor(BG)
    ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=c, cmap=cmap, vmin=vmin, vmax=vmax,
               s=size, linewidths=0, edgecolors="none", depthshade=False)   # depthshade=False：远处不自动变暗，颜色更准
    ax.view_init(elev=elev, azim=azim)                   # 视角：elev 抬多高、azim 左右转多少度
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_zlim(zlo - 1, zhi + 1)
    # 轴向比例：x、y 按真实跨度，z 最多乘 1.6 倍（轻微夸张，让高度看得出来又不失真）
    ax.set_box_aspect((1, 1, max(0.2, (zhi - zlo) / (2 * r) * 1.6)))
    ax.set_axis_off()                                    # 3D 的坐标轴/网格一律不画，纯点更像照片
    ax.grid(False)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_visible(False)                        # 去掉三面灰色背景板
        a.line.set_visible(False)                        # 去掉轴线
    fig.text(0.010, 0.008, title, color=FG, fontsize=9)
    return _finish(fig, out_path)


# ------------------------------------------------------------------ 总览拼图
def make_grid(paths, out_path, cols=2):
    """把多张视角图拼成一张总览图（每行 cols 张，统一宽度，黑底填充）。

    参数：
        paths: 已写出的 PNG 路径列表，顺序即拼图顺序。
        out_path: 输出的总览 PNG 路径。
        cols: 每行几张；典型值 2（俯视 + 侧视），由 main 按 views 数决定。
    返回：
        输出路径；paths 为空时返回 None。
    副作用：
        建 PIL 画布并 save；最后 close 掉所有临时图像，防止批量出图时文件句柄泄漏。

    关于写文件方式：这里用 PIL 的 Image.save（而不是 cv2.imwrite）。
        out_path 同样落在含中文与长破折号 `——` 的工程路径下，cv2.imwrite 的窄字符
        文件接口在 Windows 上会静默失败；PIL 打开/保存走 Python 的文件对象，
        UTF-8 路径没问题。若硬要用 OpenCV，得 cv2.imencode 到内存再 buf.tofile()。
    """
    from PIL import Image                    # 延迟 import：只有出总览图才需要 pillow
    if not paths:
        return None
    ims = [Image.open(p).convert("RGB") for p in paths]
    w = max(i.width for i in ims)                                   # 以最宽的一张为准，其余等比放大
    rows = (len(ims) + cols - 1) // cols                            # 向上取整的行数
    cell_h = max(int(i.height * w / i.width) for i in ims)          # 单元格高度取缩放后的最大高度
    canvas = Image.new("RGB", (w * cols, cell_h * rows), (0, 0, 0)) # 画布尺寸 = 列×行 个单元格，纯黑底
    for k, im in enumerate(ims):
        if im.width != w:
            im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)   # LANCZOS 缩图最锐利
        canvas.paste(im, ((k % cols) * w, (k // cols) * cell_h))     # 按行列贴到对应格子（左上角对齐）
    canvas.save(out_path)
    for im in ims:
        im.close()                           # 及时关句柄：PIL 是惰性读，不 close 会攒一堆打开的文件
    return out_path


# ------------------------------------------------------------------ 主流程
def main(argv=None):
    """命令行入口：读抓包 → 按 --every 取帧、按 --accum 叠加 → 出图 →（可选）拼总览。

    参数：
        argv: 参数列表；None 表示退回 sys.argv[1:]（方便测试里直接传列表）。
    返回：
        进程退出码：0 成功；1 一帧点云都没解析出来；2 输入文件不存在；
        --inspect 时直接返回 pc_lib.inspect 的结果（通常也是 0）。
    副作用：
        在 outdir 下写 PNG（并可能写 _grid.png）、往 stdout 打进度、
        错误信息走 stderr；会创建输出目录。
    """
    ap = argparse.ArgumentParser(description="Mid-360 pcap → 清晰点云照片")
    ap.add_argument("pcap", nargs="?", default=DEFAULT_PCAP)
    ap.add_argument("--count", type=int, default=4, help="出几组")
    ap.add_argument("--every", type=int, default=10, help="每隔多少帧取一组（10 ≈ 1 秒）")
    ap.add_argument("--skip", type=int, default=0, help="跳过前多少帧")
    ap.add_argument("--accum", type=int, default=1, help="每组叠加多少帧（静态场景用 10 更实）")
    ap.add_argument("--frame-ms", type=float, default=100.0)
    ap.add_argument("--views", default="top,side", help="top,side,3d 任意组合")
    ap.add_argument("--range", type=float, default=0.0, help="显示半径 m，0 = 自动")
    ap.add_argument("--size", type=float, default=0.0, help="点大小，0 = 按点密度自动")
    ap.add_argument("--min-z", type=float, default=None,
                    help="只画 z >= 该值的点（例如 -1.5 切掉地面，建筑更突出）")
    ap.add_argument("--elev", type=float, default=24.0)
    ap.add_argument("--azim", type=float, default=-62.0)
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--intensity", action="store_true", help="按反射率着色（默认按高度）")
    ap.add_argument("-o", "--outdir", default=None, help="默认 outputs\\")
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args(argv)

    # ---- 输入校验：pcap 必须真实存在，否则直接退 2（与“没解析出帧”的 1 区分开） ----
    path = os.path.abspath(args.pcap)
    if not os.path.isfile(path):
        print("找不到文件: %s" % path, file=sys.stderr)
        return 2
    if args.inspect:
        return inspect(path)                 # 只看抓包结构：打印帧率/点数分布，不写图

    # ---- 输出准备：目录不存在就建；stem 用抓包名（去扩展名），做文件名前缀 ----
    outdir = os.path.abspath(args.outdir or PHOTO_DIR)
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    views = [v.strip() for v in args.views.split(",") if v.strip()]     # "top, side" 也能正确切
    mode = "intensity" if args.intensity else "height"
    accum = max(1, args.accum)               # 至少叠 1 帧，防 --accum 0

    # ---- 累积状态：xyz/int 是按 accum 帧攒的列表，idx/t 记住本组第一帧的帧号与时间 ----
    written = []
    state = {"xyz": [], "int": [], "idx": None, "t": 0.0, "n": 0}
    t_first = [None]                         # 包成 list 当可变闭包用：全片第一帧的时间，用于算相对时间

    def flush():
        """把 state 里攒够 accum 帧的点云合成一张图，然后清空累积缓冲。

        返回：
            True 表示这一组确实出图了（文件已记进 written）；False 表示缓冲区为空。
        副作用：
            写 PNG 文件、往 written 追加路径、打印一行“帧号/时间/点数”、state["n"] += 1。
        """
        if not state["xyz"]:
            return False
        xyz = np.vstack(state["xyz"])                                # 多帧叠成一帧：同一场景重复采样，点更密
        inten = np.concatenate(state["int"]) if state["int"] else None
        idx, t0 = state["idx"], state["t"]                           # 先取出本组起点信息，再清缓冲
        state.update({"xyz": [], "int": [], "idx": None})
        if args.denoise:
            xyz = denoise(xyz)                                       # 可选：去掉孤立噪点（只动近场）
        if args.min_z is not None and len(xyz):
            xyz = xyz[xyz[:, 2] >= args.min_z]                       # 可选：切掉地面，建筑更突出
        rel = t0 - (t_first[0] if t_first[0] is not None else t0)    # 相对全片起点的时间，单位 s
        title = ("%s   f%04d   t=%5.2fs   %d 点%s"
                 % (stem, idx, rel, len(xyz), "   (叠 %d 帧)" % accum if accum > 1 else ""))
        # 视角名 → 绘制函数。注意 draw_3d 的形参顺序是 (…, size, elev, azim, title, mode)，
        # 和 draw_top / draw_side 的 (…, size, title, mode) 不一样，所以下面分两条分支调用，
        # 不能统一按位置参数透传（早先那样写会让 title 顶到 elev 上，--views 3d 直接 TypeError）。
        outs = {"top": draw_top, "side": draw_side, "3d": draw_3d}
        for v in views:
            fn = outs.get(v)                                         # 未知视角名静默跳过
            if fn is None:
                continue
            # 文件名：<抓包名>_f<帧号><视角>.png，帧号 4 位补零，方便按名字排序
            out = os.path.join(outdir, "%s_f%04d_%s.png" % (stem, idx, v))
            if fn is draw_3d:
                fn(xyz, inten, out, args.range, args.size,
                   elev=args.elev, azim=args.azim, title=title, mode=mode)
            else:
                fn(xyz, inten, out, args.range, args.size, title, mode)
            if os.path.isfile(out):                                  # 只记真正落盘的（点云为空时不会建文件）
                written.append(out)
        print("  f%04d  %6.2fs  %6d 点" % (idx, rel, len(xyz)))
        state["n"] += 1
        return True

    # ---- 主循环：iter_frames 逐帧产出 (帧号, 时间戳, 点云, 反射率, tag) ----
    for idx, t0, xyz, inten, _tag in iter_frames(path, frame_ms=args.frame_ms,
                                                 skip=args.skip):
        if t_first[0] is None:
            t_first[0] = t0                                      # 记下全片第一帧时间（算相对时间用）
        if state["idx"] is None:
            if idx % max(1, args.every):
                continue                     # 还没到下一组起点，跳过
            state["idx"], state["t"] = idx, t0                   # 这一帧作为新一组的起点
        state["xyz"].append(xyz)
        state["int"].append(inten)
        if len(state["xyz"]) >= accum:                           # 攒够 accum 帧 → 出一组图
            flush()
            if state["n"] >= args.count:                         # 够数就收工
                break
    else:
        flush()                                       # ---- for 正常走完（没 break）时，把最后一组也刷出去 ----

    if not written:
        print("没有解析出点云帧（先 --inspect）", file=sys.stderr)
        return 1

    if not args.no_grid and len(written) > 1:
        grid = os.path.join(outdir, "%s_grid.png" % stem)
        make_grid(written, grid, cols=min(2, max(1, len(views))))   # 每行最多 2 张（俯视+侧视）
        print("总览: %s" % grid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())