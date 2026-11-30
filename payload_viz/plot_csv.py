#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把导出后的 CSV 画成图（不需要 pcap）。
自动按表头判断是「雷达点云表」还是「IMU 表」，各画一张：

雷达表（timestamp, range, ..., x, y, z, ...）：
    ① 俯视 x-y   ② 侧视 x-z   ③ 距离-反射率分布   ④ 每帧点数分布
IMU 表（timestamp, pitch, roll, ..., angular_velocity_x, ...）：
    ① 角速度三轴  ② 加速度三轴  ③ 姿态角  ④ 采样间隔分布

用法：
    python plot_csv.py "LIDAR\\99999_radar.csv"
    python plot_csv.py "IMU\\99999_imu.csv"
    python plot_csv.py "LIDAR\\yyy_radar.csv" --max-rows 500000   # 大文件抽样
默认输出到 <项目>\\outputs\\<输入名>_csv.png

用途：
    抓包导出成 CSV 之后的「离线出图」：不依赖 pcap 与解析层，直接读表画图，
    交付前用来快速自检数据是否合理（点云形状、IMU 是否静止、采样率是否稳定）。

输入：
    ① 的导出 CSV（utf-8-sig，允许 Excel 写的 BOM）。表类型靠表头自动判断：
        含 x / y / z 三列            → 雷达点云表
        含 angular_velocity_* 列     → IMU 表
    大文件用 --max-rows 控制内存（默认 40 万行，之后每 50 行抽 1 行）。

输出：
    PNG（默认 OUTPUT_DIR/<输入名>_csv.png），2x2 四个子图；
    同时向 stdout 打印行数、抽样点数与保存路径。

在流水线里的位置：
    位于 export/*.py 之后，属于「数据校验」环节：只读 CSV、只出图片，
    不修改任何数据文件，也不参与后续的标注/训练流程。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# ---------------- 路径配置（data） ----------------
OUTPUT_DIR = r"/outputs"  # data：所有 PNG 默认落在这里，命令行 -o 可覆盖


def setup_cjk_font():
    """挑一个系统里存在的中文字体并设为 matplotlib 默认字体。

    参数：
        无。

    返回：
        命中的字体名（str），例如 "Microsoft YaHei"；全部缺失时返回 None，
        此时中文会渲染成方块，但不影响出图。

    关键点：
        findfont(..., fallback_to_default=False) 在缺字体时抛异常而不是静默回落，
        try/except 才能判断字体是否真的存在；axes.unicode_minus 置 False 让负号
        正常显示，否则坐标轴的负号会变成方框。
    """
    for name in ("Microsoft YaHei", "SimHei", "SimSun", "DengXian"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
        except Exception:
            continue
    return None


def read_csv(path, max_rows=400_000):
    """读 CSV，返回 (表头, {列名: np.array}, 总行数)，大文件用抽样控制内存。

    参数：
        path     : CSV 路径，按 utf-8-sig 打开（兼容 Excel 导出的 BOM）。
        max_rows : 最多保留多少行原始数据，默认 400000。

    返回：
        head  : 表头 list[str]，顺序与文件一致；
        cols  : dict，列名 -> np.ndarray(float)；空单元格与非数字会被跳过，
                所以数组长度可能小于行数；
        total : 文件实际总行数（不含表头），用于图标题里说明抽样比例。

    关键点：
        - 前 max_rows 行全收，之后每 50 行收 1 行（稀疏抽样），总量上限
          2*max_rows，既能看到后段趋势，又不会把几百万行全读进内存；
        - 逐列转 float，转换失败（空串、带单位、乱码）就跳过该单元格，不中断整列；
        - 列名不做任何规范化，后面靠 x/y/z、timestamp 这些名字判断表类型。
    """
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        head = next(reader)
        total = 0
        rows = []
        for row in reader:
            total += 1
            if total <= max_rows:
                rows.append(row)
            elif total % 50 == 0 and len(rows) < max_rows * 2:   # 超出后继续稀疏抽样
                rows.append(row)
    cols = {}
    for i, name in enumerate(head):
        vals = []
        for r in rows:
            if i < len(r) and r[i] != "":
                try:
                    vals.append(float(r[i]))
                except ValueError:
                    pass
        cols[name] = np.asarray(vals, dtype=float)
    return head, cols, total


def plot_radar(head, c, path, out, total):
    """画雷达点云 CSV 的 4 面板图：俯视 x-y、侧视 x-z、距离-power 分布、每帧点数。

    参数：
        head  : 表头（本函数未直接使用，保留以统一绘图函数签名）。
        c     : read_csv 返回的列字典，至少要有 x / y / z 三列。
        path  : 原始 CSV 路径，仅用于图标题显示文件名。
        out   : 输出 PNG 路径。
        total : CSV 总行数，用于标题里说明抽样比例。

    返回：
        无返回值，直接存图并 print 一行摘要。

    关键点：
        - range / power 列可选：缺 range 时用 sqrt(x^2+y^2+z^2) 现算，
          缺 power 时用全 0 占位，保证绘图逻辑只有一条路径；
        - 散点 s=0.3 + alpha=0.6，几十万点时既能看出形状又不糊成一团；
        - ③ 用 hexbin + bins="log"，因为近距离点密度比远距离高出一两个数量级；
        - ④ 有时间戳就画「每帧点数」直方图，没有就退化成 z 分布，
          这样只有 x/y/z 的残缺表也能出图。
    """
    # 可选列 timestamp / range / power：缺了就兜底，绘图逻辑因此不用分叉
    ts = c.get("timestamp")
    x, y, z = c["x"], c["y"], c["z"]
    # 没有 range 列就现算欧氏距离（米）；没有 power 列就用全 0 占位
    rng = c.get("range", np.sqrt(x ** 2 + y ** 2 + z ** 2))
    pw = c.get("power", np.zeros_like(x))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
    fig.suptitle("雷达点云 CSV：%s（共 %d 行，抽 %d 点绘制）"
                 % (os.path.basename(path), total, len(x)), fontsize=13)

    ax = axes[0, 0]
    # ① 俯视 x-y：颜色映射 power，点小而透明，几十万点也能看出轮廓
    sc = ax.scatter(x, y, c=pw, s=0.3, cmap="turbo", alpha=0.6, edgecolors="none")
    ax.set_title("① 俯视 x-y（颜色=power）")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    fig.colorbar(sc, ax=ax, label="power")

    ax = axes[0, 1]
    # ② 侧视 x-z：颜色映射距离，z=0 处画虚线当地面参考
    sc = ax.scatter(x, z, c=rng, s=0.3, cmap="viridis", alpha=0.6, edgecolors="none")
    ax.set_title("② 侧视 x-z（颜色=距离）")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.axhline(0, color="gray", lw=0.6, ls="--")
    ax.grid(alpha=0.3)
    fig.colorbar(sc, ax=ax, label="距离 (m)")

    ax = axes[1, 0]
    # ③ 距离-power 二维密度：六边形分箱 + 对数色标，近密远疏都看得见
    hb = ax.hexbin(rng, pw, gridsize=60, cmap="magma", mincnt=1, bins="log")
    ax.set_title("③ 距离-power 分布（对数色标）")
    ax.set_xlabel("距离 (m)")
    ax.set_ylabel("power")
    fig.colorbar(hb, ax=ax, label="点数(log10)")

    ax = axes[1, 1]
    if ts is not None and len(ts) == len(x):
        # 同一个 timestamp 视为一帧，统计每帧落进 CSV 的点数
        uniq, counts = np.unique(ts, return_counts=True)
        ax.hist(counts, bins=40, color="#6d9eeb", edgecolor="white")
        ax.set_title("④ 每个时间戳的点数分布（均值 %.1f，共 %d 帧）"
                     % (counts.mean(), len(uniq)))
        ax.set_xlabel("一帧的点数")
        ax.set_ylabel("帧数")
    else:
        # 没有时间戳列就退化成 z 分布，只有 x/y/z 的残缺表也能出图
        ax.hist(z, bins=60, color="#93c47d", edgecolor="white")
        ax.set_title("④ z 分布")
        ax.set_xlabel("z (m)")
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    print("雷达表：%d 行，抽 %d 点 → %s" % (total, len(x), out))


def plot_imu(head, c, path, out, total):
    """画 IMU CSV 的 4 面板图：角速度三轴、加速度三轴、姿态角、采样间隔。

    参数：
        head  : 表头（本函数未直接使用，保留以统一绘图函数签名）。
        c     : read_csv 返回的列字典，必须有 timestamp 列。
        path  : 原始 CSV 路径，仅用于图标题。
        out   : 输出 PNG 路径。
        total : CSV 总行数。

    返回：
        无返回值，直接存图并 print 一行摘要。

    关键点：
        - 横轴是相对时间 t = ts - ts[0]（秒），不依赖设备时钟的绝对起点；
        - 角速度/加速度列按 angular_velocity_x/y/z、linear_acceleration_x/y/z
          命名去取，缺列给空数组，绘制前再用 len(v) == len(t) 拦住长度不符；
        - yaw 没有磁力计，标题里明确写「留空」，避免被误读成数据缺失；
        - ④ 只保留 (0, 100) ms 的间隔，剔掉首包/断流造成的异常差值再算中位数。
    """
    ts = c["timestamp"]
    # 横轴统一用相对时间（秒），不依赖设备时钟的绝对起点
    t = ts - ts[0] if len(ts) else ts
    # 三轴数据按列名取；缺列给空数组，绘制前用 len(v) == len(t) 拦住
    g = [c.get("angular_velocity_%s" % k, np.array([])) for k in "xyz"]
    a = [c.get("linear_acceleration_%s" % k, np.array([])) for k in "xyz"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
    fig.suptitle("IMU CSV：%s（共 %d 行）" % (os.path.basename(path), total), fontsize=13)

    ax = axes[0, 0]
    for k, v, col in zip("xyz", g, ("#e06666", "#93c47d", "#6d9eeb")):
        if len(v) == len(t):
            ax.plot(t, v, lw=0.9, color=col, label="角速度 %s" % k)
    ax.set_title("① 角速度 (rad/s)")
    ax.set_xlabel("时间 (s)")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for k, v, col in zip("xyz", a, ("#e69138", "#8e7cc3", "#76a5af")):
        if len(v) == len(t):
            ax.plot(t, v, lw=0.9, color=col, label="加速度 %s" % k)
    ax.set_title("② 加速度 (m/s²)")
    ax.set_xlabel("时间 (s)")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for k, col in zip(("pitch", "roll"), ("#674ea7", "#38761d")):
        v = c.get(k)
        if v is not None and len(v) == len(t):
            ax.plot(t, v, lw=0.9, color=col, label=k)
    ax.set_title("③ 姿态角 (度)　yaw 无磁力计，留空")
    ax.set_xlabel("时间 (s)")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    if len(ts) > 2:
        # 采样间隔（ms）：先剔掉 <=0 与 >=100 ms 的异常跳变，再统计中位数
        d = np.diff(ts) * 1000.0
        d = d[(d > 0) & (d < 100)]
        ax.hist(d, bins=50, color="#45818e", edgecolor="white")
        ax.set_title("④ 采样间隔分布（中位 %.2f ms ≈ %.0f Hz）" % (np.median(d), 1000.0 / np.median(d)))
        ax.set_xlabel("间隔 (ms)")
        ax.set_ylabel("次数")
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    print("IMU 表：%d 行 → %s" % (total, out))


# ---------------- 主流程：按表头分派 ----------------
def main(argv=None):
    """命令行入口：读 CSV → 按表头判断是雷达表还是 IMU 表 → 画图 → 存 PNG。

    参数：
        argv : 参数列表，None 表示用 sys.argv[1:]。

    返回：
        进程退出码：0 成功；1 认不出表结构；2 输入文件不存在。

    关键点：
        - 表类型判定完全靠表头：含 x/y/z 三列 → 雷达表；含 angular_velocity*
          → IMU 表；两者都不像就报错退出，不做猜测；
        - 输出目录先 makedirs，默认路径落在 OUTPUT_DIR；
        - main 用 return 码表达失败，交给文件末尾的 raise SystemExit 传出。
    """
    ap = argparse.ArgumentParser(description="把导出后的 CSV 画成图")
    ap.add_argument("csv", nargs="?", default=r"E:\pycharm project\pacp——csv\IMU\99999_IMU.csv")
    ap.add_argument("-o", "--out", default=None, help="data PNG，默认 outputs\\<名>_csv.png")
    ap.add_argument("--max-rows", type=int, default=400000, help="最多读取多少行（大文件会抽样）")
    args = ap.parse_args(argv)

    setup_cjk_font()
    path = os.path.abspath(args.csv)
    if not os.path.isfile(path):
        print("找不到文件: %s" % path, file=sys.stderr)
        return 2

    out = args.out or os.path.join(
        OUTPUT_DIR, os.path.splitext(os.path.basename(path))[0] + "_csv.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    head, cols, total = read_csv(path, args.max_rows)
    # 表类型判定只看表头，不猜内容；两种都不像就报错退出
    if {"x", "y", "z"} <= set(head):
        plot_radar(head, cols, path, out, total)
    elif any(h.startswith("angular_velocity") for h in head):
        plot_imu(head, cols, path, out, total)
    else:
        print("认不出表结构，表头是：%s" % ", ".join(head), file=sys.stderr)
        return 1
    print("已保存: %s (%.0f KB)" % (out, os.path.getsize(out) / 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
