#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【可视化】IMU 预积分去畸变（deskew）效果对比图。

画「IMU 预积分去畸变前后对比图」，读三份现成文件（不需要 pcap）：

    ① 原始 radar CSV        LIDAR\\<名>_radar.csv
    ② 去畸变产物            deskew\\data\\<名>_radar_deskew.csv     （imu.py 生成）
    ③ 逐窗统计              deskew\\data\\<名>_radar_deskew_windows.csv

输入（三份，缺一不可，任何一份不存在就退出码 2）：
    -i / --input   原始雷达 CSV。15 列，第 0 列 timestamp、第 6/7/8 列 x/y/z；
                   文件按 ts 升序（read_range 靠这一点做早停）
    --deskew       去畸变后的点云 CSV。列同上，但整窗点共用 ts = 该窗 t_ref
                   （所以只能按 t_ref±1e-6 取窗内的点）
    --windows      逐窗统计 CSV。7 列：window,t_start,t_ref,points,rot_deg,
                   disp_mean_m,disp_max_m（load_windows 只取后 6 列）
   后两份默认按输入文件名 <名> 到 deskew\\data\\ 里找（<名> = 输入文件去扩展名）

输出：
    outputs\\<名>_deskew_cmp.png（-o 可改）：单张六联图，figsize 16.5×10 in、dpi 150；
    同时在 stdout 打印放大窗序号 / 旋转角 / 位移均值 / 文件大小，告警走 stderr。

六联图（2×3 布局）以及每张图看什么：
    ① 处理段全程俯视：原始（灰）vs 去畸变后（红）
       看红点相对灰点是否整体更「收」，岸线/桅杆是否更细更锐；离圆心越远
       （≤ MAX_RANGE 虚线圈）拖影越重，红灰差异也该越大
    ② 旋转最猛的一个补偿窗·去畸变前：点按 Δt（距窗起始的时延）着色，
       拖影表现为「时间彩虹」
       同一条边/同一根桅杆的点被涂成不同颜色、彩虹越长，说明该窗内点被摇出的
       位置差越大（畸变越重）
    ③ 同一窗·去畸变后：同一色标、同一视野——彩虹弧被收拢/拉直
       ②③ 共用 xlim/ylim 和一套色标，可直接叠着眼看「收拢」效果：理想情况整片
       结构塌缩成单色或极短彩虹，形状被拉直
    ④ 每窗旋转角与点位移随时间
       左轴旋转角（°）、右轴位移均值（cm）；两条曲线应同相位（0.1~0.3°/窗 属
       常见船摇，浪大时更高）；竖直虚线标出被放大的那个窗，与 ②③ 对得上号
    ⑤ 旋转角 vs 点位移散点（位移 ≈ 角 × 距离，应强相关）
       看皮尔逊 r：实测 0.85~0.95 属正常（受测距/目标分布影响）；明显偏低（<0.7）要查时间戳、
       外参或窗宽是否配错
    ⑥ 每窗位移均值直方图
       理想是集中在几 cm 的单峰、尾部很短；双峰/长尾说明有异常窗（IMU 丢帧、
       时间对齐错位等）

用法：
    python "deskew\\plot_deskew.py" -i "LIDAR\\6666_radar.csv"
    python "deskew\\plot_deskew.py" -i "LIDAR\\6666_radar.csv" --win 120
输出：outputs\\<名>_deskew_cmp.png
依赖：numpy、matplotlib（跑 payload_viz\\ 画图脚本的那个 Python）

关于本工程的「中文 + 长破折号（——）」路径：
    本脚本只写 PNG 且只走 matplotlib，所以没有 OpenCV 那个中文路径坑——
    fig.savefig(path) 内部用 Python 的 open()（Windows 宽字符 API），中文、空格、
    「——」都能正常落盘。若以后改用 cv2.imwrite，它走的是 ANSI/GBK 窄字符接口，
    遇到这种路径会静默失败（返回 False、文件根本不生成），那时必须先
    cv2.imencode(".png", img) 在内存里编码再 buf.tofile(path)。
    详见文件末尾 fig.savefig 上方的注释（只解释，不改代码）。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

# ---- 第三方依赖 ----
# matplotlib.use("Agg") 必须写在 import pyplot 之前：先把后端钉成非交互的 Agg，
# 无显示环境（PyCharm 远程解释器 / 批处理 / CI）才不会去开窗口；顺序反了会先
# 加载默认交互后端，再切换容易报 "cannot switch backend"。
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_HERE = os.path.dirname(os.path.abspath(__file__))        # 本脚本所在目录：...\pacp——csv\deskew（用绝对路径，不受启动目录影响）
PROJECT_ROOT = os.path.dirname(_HERE)                     # 工程根目录：...\pacp——csv（outputs\ 就挂在它下面）
DESKW_DIR = os.path.join(_HERE, "data")     # imu.py 的产物目录：deskew\data，放 *_radar_deskew.csv 与 *_radar_deskew_windows.csv（不存在会自动建）

# ---------------- 路径配置（输出） ----------------
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")        # 输出目录：<根>\outputs，默认落 <名>_deskew_cmp.png

# ---------------- 设备规格（Livox Mid-360L） ----------------
SENSOR = "Livox Mid-360L"                                 # 设备名，只进图标题；Mid-360L = 10 Hz 帧 / 0.1 s 窗 / 内置 200 Hz IMU / 360°×59°
MAX_RANGE = 70.0        # 最大量程（米）：图① 用虚线圈标出，便于判断拖影/杂点距离；典型值 70.0（40 m@10% 反射率，极限 70 m），只画虚线圈、不截断数据


def setup_cjk_font():
    """把 matplotlib 的默认字体换成系统里第一个可用的中文字体。

    逐个探测 Microsoft YaHei / SimHei / SimSun / DengXian（Windows 自带），用
    findfont(..., fallback_to_default=False) 判断该字体是否真的存在（找不到会抛异常，
    被 except 吞掉后换下一个），命中就写进 rcParams 并关掉 unicode_minus
    （否则负号会渲染成方框）。

    入参：无
    返回：命中的字体名（str）；一个都没找到时返回 None
    副作用：修改全局 plt.rcParams；只影响本次进程后续所有图
    注意：找不到也不抛异常、不中断——宁可中文变方框，也要保证图能出来
    """
    for name in ("Microsoft YaHei", "SimHei", "SimSun", "DengXian"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=name),
                                  fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
        except Exception:
            continue
    return None


def read_range(path, t_lo, t_hi, stride=1):
    """读 [t_lo, t_hi] 内的点（ts, x, y, z）。文件按 ts 升序，可早停；
    跳过段只解析时间戳，不全行 split。返回 4 个 np.array。

    入参：
        path   : 点云 CSV 路径（imu.py 的 15 列格式）
        t_lo   : 时间下界（epoch 秒，含）
        t_hi   : 时间上界（epoch 秒，含）
        stride : 抽样步长，按「落在区间内的行序号」计数（1=全取，3=每 3 行取 1）
    返回：(ts, x, y, z) 四个等长的 np.float64 数组；区间内无点时为 4 个空数组
    副作用：只读文件；坏行 / 短行 / 非数字行静默跳过，不抛异常
    实现要点：
        · 首行是表头，next(fh, None) 跳过（文件为空也不炸）
        · 先用 find(",") 只切出时间戳判区间，命中后才 split 整行——
          海量跳过行不做无谓解析，大文件才跑得动
        · 文件按 ts 升序，所以 t > t_hi 可以直接 break（早停）
    """
    ts, xs, ys, zs = [], [], [], []
    i = 0
    with open(path, encoding="utf-8-sig", newline="") as fh:
        next(fh, None)
        for line in fh:
            line = line.rstrip("\r\n")
            if not line:
                continue
            # 只找第一个逗号定位时间戳列：先判时间再决定要不要 split 整行
            k = line.find(",")
            if k <= 0:
                continue
            try:
                t = float(line[:k])
            except ValueError:
                continue
            if t < t_lo:
                continue
            # 文件按 ts 升序 → 一越过上界就可以早停，后面的行全不要
            if t > t_hi:
                break
            i += 1
            # 抽样：i 只数区间内的行；(i-1)%stride 保证第 1 个点必留（i 从 1 起）
            if (i - 1) % stride:
                continue
            parts = line.split(",")
            # 列数不够（半行 / 坏行）就跳过；x/y/z 固定在第 6/7/8 列（0 起）
            if len(parts) < 9:
                continue
            try:
                x, y, z = float(parts[6]), float(parts[7]), float(parts[8])
            except ValueError:
                continue
            ts.append(t)
            xs.append(x)
            ys.append(y)
            zs.append(z)
    return (np.asarray(ts, float), np.asarray(xs, float),
            np.asarray(ys, float), np.asarray(zs, float))


def load_windows(path):
    """把逐窗统计 CSV 读成「列名 → np.array」的字典。

    表头 7 列：window,t_start,t_ref,points,rot_deg,disp_mean_m,disp_max_m；
    这里只取后 6 列（window 就是行号，画图用不上），全部按 float 解析。

    入参：path —— 逐窗统计 CSV 路径（imu.py 写的 *_radar_deskew_windows.csv）
    返回：dict[str, np.ndarray]，键为 t_start / t_ref / points / rot_deg /
          disp_mean_m / disp_max_m，各数组等长，长度 = 窗数
          · t_start、t_ref：epoch 秒（t_ref 默认 = 窗起始）
          · points：该窗点数
          · rot_deg：该窗旋转角（度，窗首 → 窗尾的相对转角）
          · disp_mean_m / disp_max_m：该窗点位移的均值 / 最大值（米）
          disp_max_m 目前只读不画，留给「最坏点」分析用
    副作用：只读文件；表头缺列时 float(None) 抛 TypeError、数值坏掉抛 ValueError（都不吞）
    """
    # 只留画图要用的 6 列（window 是行号，用不上）；先存 list，最后统一转 array
    cols = {"t_start": [], "t_ref": [], "points": [], "rot_deg": [],
            "disp_mean_m": [], "disp_max_m": []}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            for k in cols:
                cols[k].append(float(row[k]))
    return {k: np.asarray(v, float) for k, v in cols.items()}


def main(argv=None):
    """命令行入口：读三份 CSV → 选窗 → 画六联图 → 存 PNG。

    入参：argv —— 参数列表；None = 取 sys.argv[1:]（传 [] 便于被别处调用/测试）
    返回：0 成功；2 输入文件缺失 / 逐窗统计为空 / 放大窗里没点
          （错误信息打到 stderr，不抛异常，方便批处理连续跑）
    副作用：
        · 写一张 PNG 到 args.out（默认 outputs\\<名>_deskew_cmp.png），
          输出目录不存在会自动创建
        · 往 stdout 打印结果路径与文件大小；点数不一致等告警打印到 stderr
    """
    # ---- 命令行接口：三份输入 + 输出 + 两个调参旋钮（--win / --stride）----
    ap = argparse.ArgumentParser(description="画去畸变前后对比图")
    ap.add_argument("-i", "--input", required=True,
                    help="原始雷达 CSV（LIDAR\\<名>_radar.csv）")
    ap.add_argument("--deskew", default=None,
                    help="deskew CSV，默认 <名>_radar_deskew.csv")
    ap.add_argument("--windows", default=None,
                    help="逐窗统计 CSV，默认 <名>_radar_deskew_windows.csv")
    ap.add_argument("-o", "--out", default=None,
                    help="输出 PNG，默认 outputs\\<名>_deskew_cmp.png")
    ap.add_argument("--win", type=int, default=-1,
                    help="放大哪个窗（序号），默认自动选旋转角最大的")
    ap.add_argument("--stride", type=int, default=3,
                    help="① 全程图的点抽样步长，默认 3")
    args = ap.parse_args(argv)

    # ---- 路径推导：<名> 取输入文件去扩展名；两个配套 CSV 默认同名放 deskew\data ----
    orig = os.path.abspath(args.input)
    stem = os.path.splitext(os.path.basename(orig))[0]
    dsk = args.deskew or os.path.join(DESKW_DIR, stem + "_deskew.csv")
    wincsv = args.windows or os.path.join(DESKW_DIR, stem + "_deskew_windows.csv")
    # 三份输入缺一不可：直接 return 2（不抛异常），便于批处理/自动跑
    for p in (orig, dsk, wincsv):
        if not os.path.isfile(p):
            print("找不到文件: %s" % p, file=sys.stderr)
            return 2
    # 输出 PNG：默认 outputs\<名>_deskew_cmp.png；目录不存在就建（含中文/破折号路径也能建）
    out = args.out or os.path.join(OUTPUT_DIR, stem + "_deskew_cmp.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    # 先定中文字体再开画布——否则标题/图例里的中文会变成方框
    setup_cjk_font()
    # ---- 读逐窗统计：窗宽 W、放大窗 wi、以及该窗的旋转角/位移都从这份 CSV 来 ----
    win = load_windows(wincsv)
    n_win = len(win["rot_deg"])
    if n_win == 0:
        print("逐窗统计是空的", file=sys.stderr)
        return 2
    # W：窗宽（秒）。用相邻 t_start 差值的中位数估，比写死 0.1 稳（--window 改过也跟得上）；
    #    只有一个窗时无从差分，退化为 0.1 s（= Mid-360L 默认帧周期）
    W = float(np.median(np.diff(win["t_start"]))) if n_win > 1 else 0.1

    # wi：放大哪个窗。--win < 0 表示自动 = 旋转角最大的那一窗（畸变最难看的一窗）
    wi = int(np.argmax(win["rot_deg"])) if args.win < 0 else args.win
    t_start = win["t_start"][wi]
    t_ref = win["t_ref"][wi]
    rot_deg = win["rot_deg"][wi]
    disp_mean_cm = win["disp_mean_m"][wi] * 100

    # —— 放大窗：原始（按 ts 落在 [t_start, t_start+W)）与去畸变（ts=t_ref） ——
    #   · 原始侧：imu.py 把整窗点的时间戳改写成 t_ref，所以「原始」只能按时间区间
    #     [t_start, t_start+W) 从原 CSV 捞（减 1e-9 是为了不吃进下一窗的首点）
    #   · 去畸变侧：整窗点共用 t_ref，故取 t_ref±1e-6 的单点邻域（容差盖住浮点误差）
    #   · 两边理应 1:1 对应；点数不等时按前 n 个对齐并告警——只为让 ②③ 同色标可比，
    #     不对数据做任何改动
    _, ox, oy, oz = read_range(orig, t_start, t_start + W - 1e-9)
    _, dx, dy, dz = read_range(dsk, t_ref - 1e-6, t_ref + 1e-6)
    n = min(len(ox), len(dx))
    if n == 0:
        print("放大窗 %d 里没有点" % wi, file=sys.stderr)
        return 2
    if len(ox) != len(dx):
        print("注意：该窗两文件点数不一致（%d vs %d），按前 %d 个对齐"
              % (len(ox), len(dx), n), file=sys.stderr)
    ox, oy, oz = ox[:n], oy[:n], oz[:n]
    dx, dy, dz = dx[:n], dy[:n], dz[:n]
    # 视野框：以位移最大的点为中心，边长 ≈ 20×p99 位移
    # d：逐点位移（原始 → 去畸变）的三维欧氏距离（米）；③ 的「收拢程度」就是它
    d = np.sqrt((dx - ox) ** 2 + (dy - oy) ** 2 + (dz - oz) ** 2)
    # k：位移最大的那个点——最可能看出问题的地方，拿它定视野中心
    k = int(np.argmax(d))
    # half：半视野（米）= 10×p99 位移，再夹到 [1, 8] m：太小框不住拖影，太大点变芝麻
    half = float(np.clip(10.0 * np.percentile(d, 99), 1.0, 8.0))
    # cx, cy：视野中心取该点原始/去畸变位置的中点；②③ 共用这同一块窗口
    cx, cy = 0.5 * (ox[k] + dx[k]), 0.5 * (oy[k] + dy[k])
    # dt_ms：每点距窗起始的时延（ms）= 行序 × 窗宽/(n-1)，只用于 ②③ 的彩虹着色
    #        （CSV 行序≈窗内时序，这里不去查真实时间戳）
    dt_ms = (np.arange(n) * (W * 1000.0 / max(n - 1, 1)))   # 行序≈窗内时序

    # —— ① 全程段：原始段（同一时间范围） vs 去畸变全文件 ——
    # 处理段 = 第一窗起点 → 最后一窗终点（+W）；只有时间范围对齐，灰/红才是同一片区域
    seg_lo, seg_hi = win["t_start"][0], win["t_start"][-1] + W
    # 原始段按 stride 抽样（默认 3）——百万级点直接 scatter 会又慢又糊
    _, gx, gy, _ = read_range(orig, seg_lo, seg_hi, stride=args.stride)
    # 去畸变文件整份读（ts 已被改写成 t_ref，用 [-1, +inf] 全取），同样按 stride 抽样
    _, hx, hy, _ = read_range(dsk, -1.0, float("inf"), stride=args.stride)

    # t0：时间原点，后面所有「相对时间」都以它为 0（图④ 横轴、② 标题的 t=xx s）
    t0 = win["t_start"][0]
    # ---- 布局：2×3 六联图；16.5×10 in × dpi150 ≈ 2475×1500 px，贴报告/PPT 够用 ----
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10))
    fig.suptitle("IMU 预积分去畸变前后对比（%s）：%s（%d 窗 × %.2f s，"
                 "共 %.0f 点；ref=%s）" % (SENSOR, os.path.basename(orig), n_win, W,
                                          win["points"].sum(), "start"), fontsize=14)

    # ---- 图① 全程俯视：灰=原始、红=去畸变后；虚线圈 = MAX_RANGE ----
    ax = axes[0, 0]
    ax.scatter(gx, gy, s=0.3, c="0.55", alpha=0.35, edgecolors="none",
               label="原始（%d 点抽样）" % len(gx))
    ax.scatter(hx, hy, s=0.3, c="#e06666", alpha=0.35, edgecolors="none",
               label="去畸变后（%d 点抽样）" % len(hx))
    ax.set_title("① 处理段俯视 x-y（灰=原始，红=deskew；虚线圈=%.0f m 量程）"
                 % MAX_RANGE)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    # 量程圈画在 zorder=0，保证不压住点；虚线便于目测某团拖影大概在几米处
    ax.add_patch(plt.Circle((0.0, 0.0), MAX_RANGE, fill=False, ls="--",
                            lw=0.8, ec="0.65", zorder=0))
    ax.text(MAX_RANGE * 0.70, MAX_RANGE * 0.70, "%.0f m" % MAX_RANGE,
            fontsize=8, color="0.45", ha="left", va="bottom")

    # ---- 图②③ 放大窗前后对比：同一 xlim/ylim + 同一色标（turbo = 时间彩虹）----
    # 循环里复用同一段画法，只有数据（原始/去畸变）与标题不同；j==0 时顺手画共享色标
    for j, (ax, x, y, ttl) in enumerate((
            (axes[0, 1], ox, oy, "② 窗 %d 去畸变前（t=%.1fs，Δt 着色）" % (wi, t_start - t0)),
            (axes[0, 2], dx, dy, "③ 同一窗去畸变后（同一视野、同一色标）"))):
        # c=dt_ms：颜色表示窗内时延而非位置；彩虹越长 = 同一结构被摇得越散
        sc = ax.scatter(x, y, s=1.0, c=dt_ms, cmap="turbo", edgecolors="none")
        # ②③ 共用 cx/cy±half 的视野框，肉眼可直接对比「收拢」效果
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_title(ttl)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3)
        # 色标只画一次，挂在 ②③ 两图右侧（ax=[...] 让一根 colorbar 跨两列）
        if j == 0:
            fig.colorbar(sc, ax=[axes[0, 1], axes[0, 2]], pad=0.01,
                         label="窗内时延 Δt (ms)")
    # 左下角贴一块白底数值卡：窗旋转角 / 位移均值 / p99，避免标题太长
    axes[0, 1].text(0.02, 0.02,
                    "窗旋转 %.3f°，点位移均值 %.1f cm，p99 %.1f cm"
                    % (rot_deg, disp_mean_cm, np.percentile(d, 99) * 100),
                    transform=axes[0, 1].transAxes, fontsize=9,
                    bbox=dict(fc="white", alpha=0.8, ec="0.7"))

    # ---- 图④ 时间序列：左轴旋转角（红）、右轴位移均值（蓝），双轴看是否同相位 ----
    ax = axes[1, 0]
    # trel：以第一个窗的 t_ref 为 0 的相对时间（s），避免 epoch 大数把横轴压扁
    trel = win["t_ref"] - win["t_ref"][0]
    ax.plot(trel, win["rot_deg"], lw=1.1, color="#e06666", label="每窗旋转角")
    ax.set_title("④ 每窗旋转角 / 点位移均值")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("旋转角 (°)")
    ax.grid(alpha=0.3)
    # twinx：第二个 y 轴共用同一条时间轴（旋转角 ° 与位移 cm 量纲不同，不能同轴）
    ax2 = ax.twinx()
    ax2.plot(trel, win["disp_mean_m"] * 100, lw=1.1, color="#6d9eeb",
             label="点位移均值 (cm)")
    ax2.set_ylabel("点位移均值 (cm)")
    # 竖直虚线 = 被放大的那个窗，让 ④ 与 ②③ 对得上号
    ax.axvline(t_ref - win["t_ref"][0], color="gray", ls="--", lw=0.8)
    # 合并两个轴的图例：分别取 handles/labels 再一次性 legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    # ---- 图⑤ 旋转角 vs 位移均值散点：位移 ≈ 角 × 距离，理论上强相关 ----
    ax = axes[1, 1]
    ax.scatter(win["rot_deg"], win["disp_mean_m"] * 100, s=9,
               c="#674ea7", alpha=0.6, edgecolors="none")
    # 皮尔逊相关系数 r：实测 0.85~0.95 属正常；明显偏低要查时间戳/窗宽/外参
    r = np.corrcoef(win["rot_deg"], win["disp_mean_m"] * 100)[0, 1]
    ax.set_title("⑤ 旋转角 vs 位移均值（r=%.3f；位移≈角×距离）" % r)
    ax.set_xlabel("每窗旋转角 (°)")
    ax.set_ylabel("点位移均值 (cm)")
    ax.grid(alpha=0.3)

    # ---- 图⑥ 位移均值直方图：看分布形状，单峰且窄 = 各窗畸变幅度稳定 ----
    ax = axes[1, 2]
    ax.hist(win["disp_mean_m"] * 100, bins=30, color="#45818e",
            edgecolor="white")
    ax.set_title("⑥ 每窗点位移均值分布")
    ax.set_xlabel("位移均值 (cm)")
    ax.set_ylabel("窗数")
    ax.grid(alpha=0.3)

    # ---- 收尾：布局 + 落盘 ----
    # rect 顶部只占到 0.95，给 suptitle 留 5%，否则标题会被 tight_layout 裁掉
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    # 路径里有中文和长破折号「——」，这里直接 savefig 是安全的：matplotlib 把
    # path 交给 Python 的 open()（Windows 宽字符 API），中文/空格/破折号都不会出问题，
    # 所以不需要 OpenCV 那套绕法。
    # 反过来说，如果哪天改成 cv2.imwrite(out, img)：cv2.imwrite 走 ANSI（本机 GBK/CP936）
    # 窄字符接口，遇到这种路径会静默返回 False、文件根本不生成。真要用 cv2 存图，必须先
    # cv2.imencode(".png", img) 在内存里编码成 ndarray，再用 buf.tofile(path) 落盘
    # （tofile 底层仍是宽字符 open）。当前只走 matplotlib，所以这个坑不存在——仅备忘。
    # dpi=150：约 2475 px 宽，够贴报告/PPT，PNG 大约 1~3 MB
    fig.savefig(out, dpi=150)
    print("对比图完成：%s（放大窗 %d：旋转 %.3f°，位移均值 %.1f cm）"
          % (out, wi, rot_deg, disp_mean_cm))
    print("已保存: %s (%.0f KB)" % (out, os.path.getsize(out) / 1024))
    return 0


# 只在直接运行时才进 main；被 import（复用 read_range / load_windows）时不执行
if __name__ == "__main__":
    raise SystemExit(main())
