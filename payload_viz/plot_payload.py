#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把点云载荷里的数据画出来：
  A 一个 UDP 载荷（96 点）
  B 约 1 秒的数据（x-y 俯视）
  C 侧视（x-z）
  D 距离-反射率分布

用法：
    python plot_payload.py                                   # 默认设备 A（端口 56300）
    python plot_payload.py "E:\\lidardata\\20131206-1-w18.pcap" --sport 57000
    python plot_payload.py "....pcap" --packets 500 -o out.png

两台设备点结构相同（36 B 头 + 96 × 14 B），只有尾部 2 字节不同：
    A：u8 反射率 + u8 tag      B：float16 强度(dB)   —— 脚本按 --sport 自动选

用途：
    直接从抓包里的 UDP 载荷取点云并出图，跨过 CSV 这一层，用来验证「协议解出来
    的点到底长什么样」：单包形状、约 1 秒的俯视轨迹、侧视高度分布与距离-强度关系。

输入：
    pcap/pcapng 抓包（位置参数；默认值见 argparse）。按 --sport 选设备：
        56300 = 设备 A，点尾 u8 反射率 + u8 tag；
        57000 = 设备 B，点尾 float16 强度（dB）。
    --tail 可强制指定尾部类型，默认 auto 即按端口推断。
    载荷固定 1380 B = 36 B 头部 + 96 点 x 14 B，点内 x/y/z 为 int32 毫米。

输出：
    PNG（默认 OUTPUT_DIR/points-A.png 或 B-file.png），2x2 四个面板；
    stdout 打印中文字体命中情况、点数、距离与强度范围。

在流水线里的位置：
    与 draw_payload_map.py 互补的「快速验证」脚本：结构图看字节切分，本脚本看
    真实空间分布。解析复用 export/udp_common.py，不产出任何中间数据文件。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                                  # payload_viz/ 自身
sys.path.insert(0, os.path.dirname(_HERE))                 # 项目根，导入 udp_common
from export.udp_common import iter_records, udp_of      # 复用已验证的解析

# ---------------- 路径配置（输入 + data） ----------------
DEFAULT_PCAP = r"E:\lidardata\yyy.pcapng"          # 输入：默认抓包文件
OUTPUT_DIR = r"/outputs"  # data：结构图 / 点云图
DTYPE_U8 = np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("r", "u1"), ("t", "u1")])  # 设备 A：坐标 int32 毫米 + u8 反射率 + u8 tag（14 B/点）
DTYPE_HALF = np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("r", "<f2")])  # 设备 B：坐标 int32 毫米 + float16 强度 dB（14 B/点，无 tag）


def setup_cjk_font():
    """挑一个系统里存在的中文字体并设为 matplotlib 默认字体。

    参数：
        无。

    返回：
        命中的字体名（str），例如 "Microsoft YaHei"；
        一个都没命中返回 None，此时中文标签会渲染成方块，但不影响出图。

    关键点：
        findfont(..., fallback_to_default=False) 在缺字体时抛异常而不是静默回落，
        try/except 才能判断字体到底在不在；axes.unicode_minus 置 False 让负号
        正常显示。main 里会把返回值 print 出来，方便一眼看出字体是否命中。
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


def load(pcap_path, max_packets=2000, sport=56300, tail="auto"):
    """读抓包取点云：返回 (有效点最多的那个载荷, 合并后的全部有效点, tail)。

    参数：
        pcap_path   : 抓包文件路径（pcap / pcapng 自动识别）。
        max_packets : 最多取多少个「含有效点」的包，默认 2000（约 1 秒 @ 2 kHz）。
        sport       : UDP 源端口，默认 56300（设备 A）；w18 设备是 57000。
        tail        : 点尾 2 B 的含义；"auto" 时按端口推断：57000 → "half"，
                      其余 → "u8"。

    返回：
        best : 有效点最多的那个载荷的结构化数组（96 个点槽，含空点），
               面板 A 用它，保证画出来的是「一个真实 UDP 包」；
        arr  : 所有有效点拼成的一个数组（已剔掉 x=y=z=0 的空槽）；
        tail : 实际使用的尾部类型，"u8" 或 "half"。

    关键点：
        - 只认 1380 B 的载荷；np.frombuffer 不拷贝，直接把剩余 1344 B 当成
          96 条 14 B 记录，dtype 里 "<i4" 是小端 int32（毫米），"<f2" 是 float16；
        - 有效点判据是 x/y/z 不全为 0，空槽三个坐标都是 0；
        - 只有含有效点的包才计入 max_packets，避免把大量空包算进「1 秒」；
        - 一个有效点都没有就抛 SystemExit，并提示检查端口与文件。
    """
    if tail == "auto":
        tail = "half" if sport == 57000 else "u8"
    dtype = DTYPE_HALF if tail == "half" else DTYPE_U8

    # best/best_n 跟踪「有效点最多」的那个包：面板 A 画它，保证是真实单包
    best, best_n = None, -1
    chunks, used = [], 0
    for ts, linktype, frame in iter_records(pcap_path):
        info = udp_of(frame, linktype)
        if not info or info[1] != sport:
            continue
        payload = info[4]
        if len(payload) != 1380:
            continue
        # 跳过 36 B 头部，剩余 1344 B 零拷贝映射成 96 条 14 B 记录
        raw = np.frombuffer(payload[36:], dtype=dtype)
        valid = raw[(raw["x"] != 0) | (raw["y"] != 0) | (raw["z"] != 0)]
        if len(valid) > best_n:                     # 挑“点数最多”的那个包做 A 面板
            best, best_n = raw, len(valid)
        # 只收有回波的包；全空的包不进 B/C/D 面板，否则点数会被空槽稀释
        if len(valid):
            chunks.append(valid)
            used += 1
        if used >= max_packets:
            break
    if not chunks:
        raise SystemExit("没读到点云数据：检查端口（A=56300，w18=57000）与文件")
    return best, np.concatenate(chunks), tail


# ---------------- 主流程：单包 + 多包 4 个面板 ----------------
def main(argv=None):
    """命令行入口：解析参数 → 读抓包 → 毫米转米 → 画 4 个面板 → 存 PNG。

    参数：
        argv : 参数列表，None 表示用 sys.argv[1:]。

    返回：
        无返回值；产物为 PNG 与 stdout 上的摘要行。

    关键点：
        - 坐标从毫米整数除以 1000 换成米，之后所有面板统一用米；
        - 色标文案跟着 tail 走：设备 B 是 dB 强度，设备 A 是 0~255 反射率；
        - 面板 A 只画单包里有回波的槽位，B/C/D 用多包合并后的点；
        - 点面积随强度/反射率线性放大，用来快速看强弱层次是否合理。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("pcap", nargs="?", default=r"E:\lidardata\99999.pcapng")
    ap.add_argument("--packets", type=int, default=2000, help="读取多少个点云包")
    ap.add_argument("--sport", type=int, default=56300, help="点云流源端口，w18 设备是 57000")
    ap.add_argument("--tail", choices=("auto", "u8", "half"), default="auto",
                    help="点尾 2 字节含义：u8=反射率+tag，half=float16 强度")
    ap.add_argument("-o", "--out", default=None, help="默认写入 outputs 目录")
    args = ap.parse_args(argv)
    if not args.out:                       # 默认文件名与文档里的图片对应
        args.out = os.path.join(OUTPUT_DIR, "B-file.png" if args.sport == 57000 else "points-A.png")

    font = setup_cjk_font()
    print("中文字体:", font or "未找到（标签会显示成方块）")

    one, arr, tail = load(args.pcap, args.packets, sport=args.sport, tail=args.tail)
    # 协议里的坐标是毫米整数，统一除以 1000 换成米，后面四个面板都用米
    x, y, z = arr["x"] / 1000.0, arr["y"] / 1000.0, arr["z"] / 1000.0
    refl = arr["r"].astype(float)
    rng = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    # 色标文案跟着尾部类型走：设备 B 是 dB 强度，设备 A 是 0~255 反射率
    cbar_label = "强度 (dB)" if tail == "half" else "反射率 (0-255)"

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("UDP 载荷里的点云数据  (%s)" % os.path.basename(args.pcap), fontsize=14)

    # A: 单个载荷包
    ax = axes[0, 0]
    # 只画这个包里真正有回波的槽位（坐标全 0 的是空槽）
    ok = (one["x"] != 0) | (one["y"] != 0) | (one["z"] != 0)
    ox, oy = one["x"][ok] / 1000.0, one["y"][ok] / 1000.0
    orf = one["r"][ok].astype(float)
    # 点面积随强度/反射率线性放大，强弱层次一眼能看出来
    sc = ax.scatter(ox, oy, c=orf, s=10 + orf / (2.0 if tail == "half" else 3.0),
                    cmap="turbo", edgecolors="none")
    ax.set_title("A · 一个 UDP 载荷 = 1380 B = 头 36 B + 96 点 × 14 B\n（点数最多的那个包，96 点里 %d 个有回波）" % ok.sum())
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    fig.colorbar(sc, ax=ax, label=cbar_label)

    # B: 俯视
    ax = axes[0, 1]
    # 面板 B：多包合并后的俯视图，能看到扫描轨迹与场景轮廓
    sc = ax.scatter(x, y, c=refl, s=0.25, cmap="turbo", alpha=0.6, edgecolors="none")
    ax.set_title("B · 约 1 秒的数据（%d 个包 / %d 个点）俯视 x-y" % (args.packets, len(arr)))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    fig.colorbar(sc, ax=ax, label=cbar_label)

    # C: 侧视
    ax = axes[1, 0]
    # 面板 C：侧视 x-z，z=0 虚线是雷达水平面，用来看目标高度分布
    sc = ax.scatter(x, z, c=refl, cmap="turbo", s=0.3, alpha=0.6, edgecolors="none")
    ax.set_title("C · 侧视 x-z（颜色=%s，看高度分布）" % cbar_label.split(" ")[0])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.axhline(0, color="gray", lw=0.6, ls="--")
    ax.grid(alpha=0.3)
    fig.colorbar(sc, ax=ax, label=cbar_label)

    # D: 距离-反射率
    ax = axes[1, 1]
    # 面板 D：距离-强度二维密度，六边形分箱 + 对数色标
    hb = ax.hexbin(rng, refl, gridsize=60, cmap="magma", mincnt=1, bins="log")
    ax.set_title("D · 距离-%s 分布（对数色标）" % cbar_label.split(" ")[0])
    ax.set_xlabel("距离 (m)")
    ax.set_ylabel(cbar_label)
    fig.colorbar(hb, ax=ax, label="点数(log10)")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=150)
    print("已保存: %s (%.0f KB)" % (args.out, os.path.getsize(args.out) / 1024))
    print("点数 %d，距离 %.1f~%.1f m，%s %.1f~%.1f" % (len(arr), rng.min(), rng.max(),
                                                 cbar_label, refl.min(), refl.max()))


if __name__ == "__main__":
    main()
