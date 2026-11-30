#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把点云 CSV 做成“实时运动”的动画：按时间滑动窗口逐帧渲染，输出 MP4（无 imageio 时
自动改为 GIF，流式写）。

输入：LIDAR\\*_radar.csv 或 deskew\\data\\*_radar_deskew.csv（15 列 WaterScenes 格式）
输出：outputs\\<名>_anim.mp4（或 .gif）

用法：
    python animate_pointcloud.py                          # 用文件顶部的时间窗常量
    python animate_pointcloud.py --start 0 --end 6        # 指定起止秒
    python animate_pointcloud.py "LIDAR\\yyy_radar.csv" --start 100 --end 130 --fps 20
    python animate_pointcloud.py --window 0.3 --fps 10    # 每帧显示 0.3 秒的数据
    python animate_pointcloud.py --dpi 80 --stride 2      # 降分辨率/抽点，更快更小

【2026-11-23 优化】（相对初版）
    · 逐帧流式写盘：不再把所有帧攒在内存里——150 s 全量 ~2250 帧 × 2.7 MB 曾要
      ~6 GB 内存，现在恒定 O(1)；
    · CSV 快速读取：跳过段只解析时间戳（不拆整行）、去掉 DictReader，
      6666 全量 753 万行的加载快数倍；
    · 每帧取点用 searchsorted 二分切片，代替对全数组的布尔掩码（O(log n)/帧）；
    · GIF 回退改用 matplotlib PillowWriter 流式写（不再累积 PIL 图像列表）；
    · 时间戳排序自检（乱序时一次性排序，searchsorted 才安全）；
    · 进度 + ETA 打印、--dpi 控制分辨率、结束释放图像。

【2026-11-23 二次优化 · 消除卡顿】
    · 按真实时间戳切帧：去畸变数据只有 10 Hz（时间戳按 0.1 s 量化），
      15 fps + 0.2 s 窗会出约 1/3 重复帧（帧间像素差≈0）且有整窗空档；
      现在一帧 = N 个完整数据窗（N = round(拖尾/数据间隔)），帧率默认等于
      数据帧率，画面每次前进恰好一个窗；
    · 输出链改为 imageio → OpenCV → GIF 三级回退（没装 imageio 也能出 mp4）；
    · fps 高于数据帧率时给出提示。

【输入】
    一个点云 CSV：默认 DEFAULT_CSV，或命令行第一个位置参数。
    15 列 WaterScenes 格式：timestamp, ..., x, y, z, ...（按表头名定位列号，
    表头缺失时退回默认列位 0/6/7/8）。timestamp 单位 s，x/y/z 单位 m，原点在雷达。
    两种数据形态都能吃：① 去畸变产物（一窗一个时间戳，常见 10 Hz，每窗上千点）；
    ② 原始点云（每个点一个时间戳，密度随距离变化）。

【输出】
    <CSV 名>_anim.mp4，落在 OUTPUT_DIR 下（-o 可改），目录不存在会自动创建；
    imageio 与 OpenCV 都不可用时退化为 <CSV 名>_anim.gif。
    帧尺寸 = 12×7.5 英寸 × DPI（默认 1200×750 px），帧率 = --fps（默认 15，
    形态 ① 自动改成数据自身帧率）。渲染用 matplotlib Agg，不弹窗。

【用途】
    把静态 CSV 变成能直接贴进汇报/论文的“运动回放”，直观检查去畸变、聚类、
    目标检测的前处理效果；也用来快速目视排查某几秒数据（噪点、丢帧、水面杂波）。

【依赖】
    numpy、matplotlib（Agg）。写视频是三级回退：imageio + ffmpeg → OpenCV(cv2)
    → matplotlib PillowWriter（GIF），装哪个都能出片。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")          # 必须早于 pyplot：无显示环境（服务器/CI）下用 Agg 才能出图
import matplotlib.pyplot as plt

# ---------------- 路径配置（输入 + 输出） ----------------
_HERE = os.path.dirname(os.path.abspath(__file__))     # 本文件所在目录：<工程根>\viz
PROJECT_ROOT = os.path.dirname(_HERE)                  # 工程根目录
DEFAULT_CSV = r"E:\pycharm project\pacp——csv\radar_filter\data\6666_bridge_candidates.csv"  # 默认输入 CSV（绝对路径），15 列 WaterScenes 格式，典型值即 6666 桥梁场景
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")     # 输出目录：<工程根>\outputs（此前写成 r"/outputs"，在 Windows 上会落到盘符根，已修正）

# ---------------- 时间窗 & 动画参数（改这里即可） ----------------
START_S = 0        # 起始秒，单位 s，典型值 0（相对 CSV 第一行时间戳）
END_S = 20      # 结束秒；None = 读到文件末，单位 s，典型值 20（全量回放可设 150）
WINDOW_S = 0.50        # 拖尾长度：0.2s 会闪烁（每帧换 50% 的点），0.5s 起 80% 保留；单位 s，典型值 0.5
FPS = 15               # 帧率（mode ① 会自动改成数据帧率 10 Hz）；单位 Hz，典型值 15
STRIDE = 1             # 每 N 个文件行取 1 个；单位 行，典型值 1（卡顿时用 2，点数直接减半）
DPI = 100              # 渲染分辨率（帧尺寸 = 12×7.5 英寸 × DPI）；单位 dpi，典型值 100 → 1200×750 px

BG = "#05070f"         # 背景色：近黑的深蓝，水面点（深蓝）压在它上面仍分得清；十六进制 RGB
Z_WATER = 0.0          # z ≤ 此值 = 水面；新导出的 z=0 即水面；单位 m，典型值 0.0
from matplotlib.colors import ListedColormap    # 这个 import 留在常量中间是既有写法：紧接着的 POINT_CMAP 就要用它
POINT_CMAP = ListedColormap(["#2b6f99", "#f5f5f5"])    # 0=水面(蓝) 1=物体(亮白)；两色离散 colormap，配合 vmin=0/vmax=1


def load(path, start, end, stride):
    """读 [start, end] 秒内的点。

    跳过段只解析行首时间戳（不 split 整行、不用 DictReader），所以在动辄几百万行
    的文件上找一段数据也只要几秒。返回 (t, x, y, z, 坏行数)，t 已换成相对秒。

    参数：
        path: CSV 路径（按 utf-8-sig 读，带不带 BOM 都行）。
        start: 起始秒（相对文件第一行时间戳），含；单位 s。
        end: 结束秒，含；None = 读到文件末。
        stride: 抽稀步长，每 stride 个文件行取 1 个；典型值 1。
    返回：
        (t, x, y, z, bad)：四个 numpy 一维数组 + 坏行数。
        t 单位 s（已减去首行时间戳），x/y/z 单位 m；t 保证非降序
        （原始乱序会就地稳定排序，这是后面 searchsorted 的前提）。
    副作用：
        只读文件、不写盘；若发生排序，往 stdout 打一行提示。
    """
    ts, xs, ys, zs = [], [], [], []
    t0 = None
    bad = 0
    # utf-8-sig：导出工具常带 BOM，用 utf-8 会把 BOM 混进第一列表头，导致 index("timestamp") 失败
    with open(path, encoding="utf-8-sig", newline="") as fh:
        # 先按表头名定位列号：timestamp / x / y / z 各自在哪一列（不同导出工具顺序可能不同）
        header = fh.readline().rstrip("\r\n").split(",")
        try:
            ci = header.index("timestamp")
            cx, cy, cz = (header.index(c) for c in ("x", "y", "z"))
        except ValueError:
            ci, cx, cy, cz = 0, 6, 7, 8          # 兜底：WaterScenes 15 列默认位
        fast = (ci == 0)                          # 时间戳在第 0 列才能"只看行首"
        need = max(ci, cx, cy, cz)                # 拆行后至少要这么长才算有效行
        i = -1                                    # 文件行号（stride 按它算）
        # 逐行扫描：时间窗外的行只解析时间戳（1 次 find + 1 次 float），命中窗内才拆整行取坐标
        for line in fh:
            i += 1
            if fast:
                k = line.find(",")                # 找第一个逗号即可截出时间戳，不 split 整行
                if k < 0:
                    bad += 1
                    continue
                try:
                    t = float(line[:k])
                except ValueError:
                    bad += 1
                    continue
            else:
                p = line.split(",")               # 时间戳不在第 0 列：只能整行拆
                if len(p) <= need:
                    bad += 1
                    continue
                try:
                    t = float(p[ci])
                except ValueError:
                    bad += 1
                    continue
            if t0 is None:
                t0 = t                            # 第一条可解析的时间戳 = 0 秒基准
            rel = t - t0
            if rel < start:
                continue                          # 还没到窗起点，只跳点不做任何解析
            if end is not None and rel > end:
                break                              # 时间升序，后面不会再有了
            if stride > 1 and i % stride:
                continue                          # 抽稀：按文件行号取模，跳过这一行
            if fast:                               # 到这里才拆整行
                p = line.split(",")
                if len(p) <= need:
                    bad += 1
                    continue
            try:
                x = float(p[cx]); y = float(p[cy]); z = float(p[cz])
            except ValueError:
                bad += 1
                continue
            ts.append(rel); xs.append(x); ys.append(y); zs.append(z)

    t = np.asarray(ts); x = np.asarray(xs); y = np.asarray(ys); z = np.asarray(zs)
    if len(t) > 1 and (np.diff(t) < 0).any():      # searchsorted 的安全前提
        # 乱序只处理一次：稳定排序保证同一时间戳内点的原始顺序不变，画面不抖
        order = np.argsort(t, kind="stable")
        print("  （时间戳乱序，已排序）")
        t, x, y, z = t[order], x[order], y[order], z[order]
    return t, x, y, z, bad


def main(argv=None):
    """命令行入口：载入 CSV → 建 3D 画布 → 切成帧 → 逐帧流式写视频（三级回退）。

    参数：
        argv: 参数列表；None 表示退回 sys.argv[1:]（方便测试里直接传列表）。
    返回：
        进程退出码：0 成功；1 时间窗内没有点、或数据太短凑不出一帧；2 CSV 不存在。
    副作用：
        读 CSV；写 MP4（必要时写 GIF）；往 stdout 打加载耗时、切帧统计、
        每 100 帧的进度与 ETA、最终文件大小。
    """
    # ---- 参数解析：命令行没显式给的项，一律回落到文件顶部的常量 ----
    ap = argparse.ArgumentParser(description="点云 CSV → 实时运动动画")
    ap.add_argument("csv", nargs="?", default=DEFAULT_CSV)
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--window", type=float, default=None,
                    help="拖尾长度（秒），自动吸附到数据帧的整数倍")
    ap.add_argument("--fps", type=int, default=None,
                    help="输出帧率，默认 = 数据帧率（去畸变数据是 10 Hz）")
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--dpi", type=int, default=None, help="渲染分辨率，默认 %d" % DPI)
    ap.add_argument("--view", default="ego",
                    help="视角：ego(船上水平)/top(俯视雷达图)/ext(外部三维) 或 elev,azim")
    args = ap.parse_args(argv)

    start = START_S if args.start is None else args.start
    end = END_S if args.end is None else args.end
    window = WINDOW_S if args.window is None else args.window
    fps = FPS if args.fps is None else args.fps
    stride = STRIDE if args.stride is None else args.stride
    dpi = DPI if args.dpi is None else args.dpi

    path = os.path.abspath(args.csv)
    if not os.path.isfile(path):
        print("找不到文件: %s" % path, file=sys.stderr)
        return 2

    # ---- 载入：只读 [start, end] 窗内的点，坏行只计数不中断 ----
    t_load = time.time()
    ts, x, y, z, bad = load(path, start, end, max(1, stride))
    if len(ts) == 0:
        print("时间窗 [%s, %s] 内没有点" % (start, end), file=sys.stderr)
        return 1
    span = float(ts.max())          # 时间窗内最后一个时间戳（相对秒）
    t_first = float(ts[0])
    print("加载 %d 个点（%.1f s 数据，坏行 %d），耗时 %.1f s"
          % (len(ts), span - t_first, bad, time.time() - t_load))

    # ---- 输出路径：默认 OUTPUT_DIR/<CSV 名>_anim.mp4，-o 可覆盖 ----
    # 为什么整条输出链都不碰 cv2.imwrite（这里只解释，代码保持原样）：
    #   本工程路径含中文和长破折号——E:\pycharm project\pacp——csv\...。cv2.imwrite /
    #   cv2.imread 走 OpenCV 的窄字符（ANSI）文件接口，Windows 上遇到非 ASCII 路径
    #   会静默返回 False、一个字节都不写，还不抛异常，排查极费劲。
    #   而且逐帧写 PNG 再拼视频既慢又占地（150 s ≈ 2250 帧，单帧约 2.7 MB）。
    #   因此这里把 RGB 帧直接交给 imageio/ffmpeg 或 cv2.VideoWriter 编码成视频流，
    #   全程不用 imwrite。真要用 OpenCV 写单张图，正确姿势是
    #   cv2.imencode(".png", img) 拿到内存 buffer 再 buf.tofile(path)——tofile 走
    #   Python 的文件接口，中文路径安全；GIF 回退的 matplotlib PillowWriter 同理，
    #   PIL 打开/保存路径也走 Python 文件对象。
    #   注意 VideoWriter 同样是窄字符接口，非 ASCII 路径下也可能失败，这正是三级
    #   回退里还留一层 GIF 的意义（失败会落进下面的 except 分支）。
    out_path = args.out or os.path.join(
        OUTPUT_DIR, os.path.splitext(os.path.basename(path))[0] + "_anim.mp4")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # 全程固定的坐标范围，画面才不会跳；以传感器（原点）为中心 → 船在画面中央
    VIEWS = {"ego": (-8, 90), "top": (89, 0), "ext": (12, -65)}
    # ↑ elev/azim 预设：ego 近水平看船头、top 从正上方俯视、ext 高空斜看全场
    v = str(args.view).lower()
    if v in VIEWS:
        elev, azim = VIEWS[v]                            # 用预设视角（单位：度）
    else:
        elev, azim = (float(x) for x in args.view.split(","))   # 支持直接传 "elev,azim"
    if v == "top":
        # 半径取 99% 分位（丢飞点），至少 10 m；z 从水面下 2 m 到 99% 分位
        R = max(np.percentile(np.hypot(x, y), 99), 10.0)
        xl = (-R, R); yl = (-R, R)
        zl = (Z_WATER - 2, np.percentile(z, 99))
    elif v == "ego":
        # ego 与 top 用同一套范围算法，只是 camera 角度不同（水平 vs 俯视）
        R = max(np.percentile(np.hypot(x, y), 99), 10.0)
        xl = (-R, R); yl = (-R, R)
        zl = (Z_WATER - 2, np.percentile(z, 99))
    else:                                            # ext：保持数据自身范围
        xl = np.percentile(x, [1, 99]); yl = np.percentile(y, [1, 99])
        zl = np.percentile(z, [2, 98])

    # ---- 画布：12×7.5 英寸 × dpi = 帧尺寸（默认 1200×750 px，VideoWriter 也用这个尺寸开）----
    fig = plt.figure(figsize=(12, 7.5), facecolor=BG, dpi=dpi)
    ax = fig.add_subplot(111, projection="3d", facecolor=BG)
    ax.set_facecolor(BG)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_zlim(zl[0] - 1, zl[1] + 1)
    # ego/top：z 不夸张（1.0）；ext：夸张 2.2 倍让高度更醒目
    z_ex = 1.0 if v in ("ego", "top") else 2.2
    ax.set_box_aspect((xl[1] - xl[0], yl[1] - yl[0], max(zl[1] - zl[0], 1) * z_ex))
    ax.set_axis_off()                                # 关掉坐标轴：画面上只留点和水面，不留刻度
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)                 # 去掉三面灰色背景板
        axis.line.set_visible(False)                 # 去掉轴线
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.96)   # 顶部留 4% 给标题

    title = fig.text(0.5, 0.97, "", ha="center", va="top", color="#d0d8f0", fontsize=13)
    # 空的 scatter：只建一次，之后每帧改 _offsets3d（复用同一个 collection，避免反复建对象）
    sc = ax.scatter([], [], [], c=[], cmap=POINT_CMAP, vmin=0, vmax=1,
                    s=1.2, depthshade=False, edgecolors="none")

    # ---- 切帧：区分「一窗一个时间戳」与「每点一个时间戳」两种数据 ----
    uniq = np.unique(ts)
    per_ts = len(ts) / max(len(uniq), 1)          # 每个时间戳平均带多少点
    if per_ts >= 3.0:                             # ① 去畸变产物：时间戳按窗量化
        dt = float(np.median(np.diff(uniq))) if len(uniq) > 1 else 0.1    # 数据间隔（s），典型 0.1 s = 10 Hz
        n_win = max(1, int(round(window / dt)))   # 拖尾吸附到整数个窗
        # starts[k] = 第 k 个时间戳在 ts 里的起点下标；末尾补 len(ts) 当哨兵，切片右端才不用特判
        starts = np.searchsorted(ts, uniq, "left").tolist() + [len(ts)]
        # 每帧 = 连续 n_win 个数据窗：[starts[k], starts[k+n_win])
        frames = [(float(uniq[k]), starts[k], starts[k + n_win])
                  for k in range(len(uniq) - n_win)]
        if args.fps is None:                      # 默认按数据自身节奏出片
            fps = max(1, int(round(1.0 / dt)))
        print("数据 %d 个时间戳（间隔 %.3f s → %.0f Hz）；拖尾 %.2f s = %d 窗/帧；"
              "输出 %d 帧 @ %d fps" % (len(uniq), dt, 1.0 / dt, n_win * dt, n_win, len(frames), fps))
        if fps > 1.0 / dt + 1e-6:
            print("  注意：--fps %d 高于数据帧率 %.0f Hz，会出现重复帧（看着卡顿），建议 %d"
                  % (fps, 1.0 / dt, int(round(1.0 / dt))))
    else:                                         # ② 逐点时间戳（原始雷达点云）：滑窗切帧
        step = 1.0 / fps                          # 帧间隔（s）
        # 帧时间序列：从首点到「末点 - 拖尾」，步长 1/fps；右端 +step 保证最后一帧也能取到
        frame_t = np.arange(t_first, max(span - window, t_first) + step, step)
        # 每帧只算两个下标：窗左界 t、窗右界 t+window；后面切片就是 x[i0:i1]
        frames = [(float(t), int(np.searchsorted(ts, t, "left")),
                   int(np.searchsorted(ts, t + window, "left"))) for t in frame_t]
        print("数据为逐点时间戳（%.0f 点/秒）；按 %.2f s 滑窗切帧 → %d 帧 @ %d fps"
              % (len(ts) / max(span - t_first, 1e-9), window, len(frames), fps))
    if not frames:
        print("数据太短，凑不出一帧", file=sys.stderr)
        return 1
    n = len(frames) - 1                           # 末帧下标（帧数 - 1）

    t_wall = time.time()
    prog = {"last": -1}                           # 上次打印进度时的帧号，防重复打印

    def draw_frame(k):
        """第 k 帧：按预计算的 [t, i0, i1] 切片，不扫全数组。

        参数：
            k: 帧下标，范围 0..len(frames)-1。
        返回：
            None（只改内存里的 Artist 对象，真正落盘由外层编码器完成）。
        副作用：
            改写 sc 的点集与颜色、标题文字；每 100 帧往 stdout 打一行进度 + ETA。
        """
        t, i0, i1 = frames[k]
        sc._offsets3d = (x[i0:i1], y[i0:i1], z[i0:i1])
        sc.set_array((z[i0:i1] > Z_WATER).astype(float))    # 0=水面(蓝) 1=物体(白)
        title.set_text("t = %6.2f s      %d points" % (t, i1 - i0))
        if (k % 100 == 0 or k == n) and k != prog["last"]:   # FuncAnimation 会多探一帧
            prog["last"] = k
            el = time.time() - t_wall
            eta = el / (k + 1) * (n - k)                     # 线性外推剩余时间（s）
            print("  帧 %d/%d  t=%.2f s  %d 点  已用 %.0f s  剩余 ~%.0f s"
                  % (k + 1, n + 1, t, i1 - i0, el, eta))

    frame_count = n + 1
    out = None
    # ---- 输出链：① imageio(+ffmpeg) → ② cv2.VideoWriter → ③ GIF，逐级回退 ----
    # 每帧都是「渲染 → 取 RGBA buffer → 丢掉 alpha」直接喂编码器，内存里只留一帧
    try:                                            # ① imageio（+ffmpeg）→ MP4
        import imageio.v2 as imageio
        with imageio.get_writer(out_path, fps=fps, macro_block_size=None) as w:
            for k in range(frame_count):
                draw_frame(k)
                fig.canvas.draw()                    # Agg 后端：先渲染到内存位图
                # buffer_rgba() 返回的是复用的缓冲区，copy() 一份再交给编码器，否则会被下一帧覆盖
                w.append_data(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        out = out_path
    except Exception as exc:
        print("（imageio 不可用：%s）" % exc)
        if out_path and os.path.exists(out_path):
            try: os.remove(out_path)                # 清掉半截的 mp4
            except OSError:
                pass
        try:                                        # ② OpenCV → MP4
            import cv2
            out = os.path.splitext(out_path)[0] + ".mp4"
            # 视频尺寸必须与 fig 像素尺寸一致（12×7.5 英寸 × dpi），否则 VideoWriter 会写坏
            vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (int(12 * dpi), int(7.5 * dpi)))
            for k in range(frame_count):
                draw_frame(k)
                fig.canvas.draw()
                rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
                vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))   # OpenCV 要 BGR，matplotlib 给的是 RGB
            vw.release()
            if not os.path.exists(out) or os.path.getsize(out) == 0:
                raise IOError("VideoWriter 没写出内容")     # 非 ASCII 路径静默失败会走到这里
        except Exception as exc2:                   # ③ 退化为 GIF（PillowWriter 流式）
            print("（cv2 也不可用：%s → 改存 GIF）" % exc2)
            out = os.path.splitext(out_path)[0] + ".gif"
            from matplotlib import animation
            anim = animation.FuncAnimation(fig, draw_frame, frames=frame_count)
            anim.save(out, writer=animation.PillowWriter(fps=fps))   # 逐帧交给 PIL 写，不攒帧
            del anim
            if frame_count > 500:
                print("  提示：帧数较多 GIF 会很大，可用 --dpi 80 / --window 0.1 / --stride 2 缩小")

    # ---- 收尾：释放画布，打印落盘文件与耗时 ----
    plt.close(fig)
    print("已保存: %s (%.1f MB)  %d 帧  渲染 %.0f s" % (
        out, os.path.getsize(out) / 1024 / 1024, frame_count, time.time() - t_wall))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
