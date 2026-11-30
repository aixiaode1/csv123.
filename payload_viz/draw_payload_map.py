#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
画出 UDP 载荷的「分区结构图」：每一段字节代表什么字段、实际值是多少。

三层：
  ① 整体布局：36 B 头 + 96 个点 × 14 B = 1380 B
  ② 头部放大：逐字段（偏移、字节数、字段名、实际值）
  ③ 单个点放大：x / y / z / 反射率 / tag

用法：python draw_payload_map.py [pcap] [-o out.png]

用途：
    把「1380 B 载荷怎么切」画成一张对照图：整体 36 B 头 + 96 点 x 14 B 的布局、
    头部逐字段实际值、单个点的 x/y/z/反射率/tag 放大，末尾再给出填充率与点频等
    汇总统计，用于核对自定义协议字段的定义、偏移与实际抓包是否吻合。

输入：
    pcap/pcapng 抓包（位置参数；缺省用命令行默认值），按 --sport 过滤：
        56300 = 设备 A：点尾 2 B 是 u8 反射率 + u8 tag；
        57000 = 设备 B：点尾 2 B 是 float16 强度，单位 dB。
    载荷固定 1380 B = 36 B 头部 + 96 点 x 14 B，点内 x/y/z 为 int32 毫米。

输出：
    PNG 结构图，默认 OUTPUT_DIR/A-file.png（设备 A）或 B-file.png（设备 B）。

在流水线里的位置：
    与 draw_imu_map.py 并列的「结构核对」环节：读抓包、出图片、不产数据文件。
    解析复用 export/udp_common.py；本文件另外提供 box() 与 setup_cjk_font()，
    被 draw_imu_map.py 直接 import 复用，改这两个函数会同时影响两张结构图。
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                                  # payload_viz/ 自身
sys.path.insert(0, os.path.dirname(_HERE))                 # 项目根，导入 udp_common
from export.udp_common import iter_records, udp_of

# ---------------- 路径配置（输入 + data） ----------------
DEFAULT_PCAP = r"E:\lidardata\yyy.pcapng"          # 输入：默认抓包文件
OUTPUT_DIR = r"/outputs"  # data：结构图 / 点云图
C_HEAD = "#cfe2f3"  # 头部 36 B 底色（浅蓝），各面板统一
C_POINT = "#ffe599"  # 点槽底色（浅黄），奇数槽用 #fff2cc 做条纹
C_X, C_Y, C_Z = "#f4cccc", "#d9ead3", "#c9daf8"  # ③ 里 x/y/z 三个 int32 的底色（红/绿/蓝系）
C_R, C_T = "#d0e0e3", "#e6d7f0"  # 点尾 2 B 底色：反射率/强度、tag


def setup_cjk_font():
    """挑一个系统里存在的中文字体并设为 matplotlib 默认字体。

    参数：
        无。

    返回：
        命中的字体名（str），例如 "Microsoft YaHei"；一个都没命中返回 None，
        此时中文标签会渲染成方块，但不影响脚本继续出图。

    关键点：
        findfont(..., fallback_to_default=False) 在缺字体时抛异常而不是静默回落，
        这样 try/except 才能判断「系统里到底有没有这个字体」；
        同时把 axes.unicode_minus 置 False，负号才不会显示成方框。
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


def grab(pcap_path, sport=56300, sample=300):
    """取代表包 + 统计：首个有回波的点、包间设备时间戳差、平均填充率。

    参数：
        pcap_path : 抓包文件路径（pcap / pcapng 由 iter_records 自动识别）。
        sport     : UDP 源端口，默认 56300（设备 A）；57000 则按设备 B 的尾部解析。
        sample    : 最多统计多少个包，默认 300（够算中位包间隔与平均填充率）。

    返回：
        (first_p, idx, vals, delta_ns, fill_pct, tail)
        first_p  : 首个含有效点的载荷 bytes，面板 ③ 用它取原始字节；
        idx      : 该有效点在 96 个点槽里的下标；
        vals     : (x, y, z, r, t)，设备 B 的 t 为 None；
        delta_ns : 相邻包「设备时间戳」差值的中位数，单位 ns；
        fill_pct : 有回波的点槽占比（百分比 0~100）；
        tail     : "u8" 或 "half"，决定点尾 2 B 怎么解。

    关键点：
        - 只认 1380 B 的载荷，长度不符直接跳过；
        - 有效点判据是 x/y/z 不全为 0（空槽三个坐标都是 0）；
        - "half" 分支用 "<iiie" 解 3 个 int32 毫米坐标 + 1 个 float16 强度，
          "u8" 分支用 "<iiiBB" 解坐标 + u8 反射率 + u8 tag；
        - 包间隔先排序再取中位数，抗丢包/乱序造成的个别大跳变。
    """
    tail = "half" if sport == 57000 else "u8"
    first, devs, fills, n = None, [], [], 0
    first_p = None
    for ts, linktype, frame in iter_records(pcap_path):
        info = udp_of(frame, linktype)
        if not info or info[1] != sport:
            continue
        p = info[4]
        if len(p) != 1380:
            continue
        n += 1
        # 设备时间戳固定在 [28:36]，u64 小端、单位 ns，用来算包间隔与点频
        devs.append(struct.unpack("<Q", p[28:36])[0])
        filled = 0
        # 逐点扫 96 个点槽：坐标全 0 视为空槽，否则算「有回波」
        for i in range(96):
            c = p[36 + i * 14: 36 + (i + 1) * 14]
            # 设备 B：float16 强度（dB）；设备 A：u8 反射率 + u8 tag
            if tail == "half":
                x, y, z, h = struct.unpack("<iiie", c)
                ok = bool(x or y or z)
                vals = (x, y, z, h, None)
            else:
                x, y, z, r, t = struct.unpack("<iiiBB", c)
                ok = bool(x or y or z)
                vals = (x, y, z, r, t)
            if ok:
                filled += 1
                if first is None:
                    first = (i, vals)
                    first_p = p
        fills.append(filled)
        if n >= sample and first is not None:
            break
    if first is None:
        raise SystemExit("没读到点云包")
    deltas = sorted(devs[i + 1] - devs[i] for i in range(len(devs) - 1)) if len(devs) > 1 else []
    delta = deltas[len(deltas) // 2] if deltas else 0
    return first_p, first[0], first[1], delta, sum(fills) / len(fills) / 96 * 100, tail




def box(ax, x, w, y, h, face, name, value, offset, rot=0, fs=10, fs2=9):
    """在给定位置画一个「字段方块」：矩形 + 上方字段名 + 中间取值 + 下方字节偏移。

    参数：
        ax     : matplotlib Axes。
        x, w   : 方块左边界与宽度（单位是字节数，坐标轴按字节刻度）。
        y, h   : 下边界与高度（通常 y=0、h=1）。
        face   : 填充色（十六进制字符串）。
        name   : 方块上方的字段名。
        value  : 方块中间的取值文本（十六进制或十进制）。
        offset : 方块下方的偏移标注，形如 "[1:3]"。
        rot    : 预留的旋转角度参数，当前实现未使用（保持签名兼容）。
        fs     : 字段名字号。
        fs2    : 取值字号。

    返回：
        无返回值，直接往 ax 上添加图元。

    关键点：
        - 名字画在 y+h+0.12、偏移画在 y-0.08，靠 va 对齐避免压住方块；
        - 取值用等宽字体（monospace），十六进制字节才能上下对齐；
        - 该函数被 draw_imu_map.py 复用，改样式会同时影响两张结构图。
    """
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor="#333333", lw=1.0))
    ax.text(x + w / 2, y + h + 0.12, name, ha="center", va="bottom",
            fontsize=fs, fontweight="bold")
    ax.text(x + w / 2, y + h / 2, value, ha="center", va="center",
            fontsize=fs2, family="monospace")
    ax.text(x + w / 2, y - 0.08, offset, ha="center", va="top", fontsize=8, color="#555555")


# ---------------- 主流程：画 4 个面板 ----------------
def main(argv=None):
    """命令行入口：解析参数 → 抓代表包 → 画 4 个面板 → 存 PNG。

    参数：
        argv : 参数列表，None 表示用 sys.argv[1:]（便于测试注入）。

    返回：
        无返回值；产物为 PNG 与 stdout 上的一行「已保存」。

    关键点：
        - 默认输出名按端口区分：57000 → B-file.png，其余 → A-file.png；
        - 头部字段在 main 里一次性解出（长度/厂商/点数/包序号/设备时间戳），
          面板 ② 只负责展示，避免重复 unpack；
        - 面板 ③ 按 tail 分支：设备 B 只有 float16 强度，没有 tag；
        - 面板 ④ 的填充率、点频都由 grab 的统计值算出，不重新扫一遍文件。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("pcap", nargs="?", default=r"E:\lidardata\99999.pcapng")
    ap.add_argument("--sport", type=int, default=56300)
    ap.add_argument("-o", "--out", default=None, help="默认写入 outputs 目录")
    args = ap.parse_args(argv)
    if not args.out:                       # 默认文件名与文档里的图片对应
        args.out = os.path.join(OUTPUT_DIR, "B-file.png" if args.sport == 57000 else "A-file.png")

    setup_cjk_font()
    # grab 一次扫描同时拿到代表包与三项统计，不必重复读文件
    p, idx, vals, delta_ns, fill_pct, tail = grab(args.pcap, args.sport)
    px, py, pz = vals[0], vals[1], vals[2]

    # 头部一次性解包：长度 u16、厂商 2 B、点数 u16、包序号 u16、设备时间戳 u64(ns)
    ln = struct.unpack("<H", p[1:3])[0]
    vendor = p[3:5]
    dots = struct.unpack("<H", p[5:7])[0]
    seq = struct.unpack("<H", p[7:9])[0]
    dev_ns = struct.unpack("<Q", p[28:36])[0]

    # 4 行网格：整体布局 / 头部 / 单点 / 汇总文字，高度比见 height_ratios
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(4, 1, height_ratios=[0.7, 1.7, 1.0, 0.45], hspace=0.55)
    fig.suptitle("UDP 载荷结构图 · 1380 字节 = 36 B 头部 + 96 点 × 14 B\n(%s)" %
                 os.path.basename(args.pcap), fontsize=14)

    # ---------------- ① 整体布局 ----------------
    ax = fig.add_subplot(gs[0])
    ax.set_title("① 整体布局：载荷 1380 字节", fontsize=11, loc="left")
    ax.add_patch(Rectangle((0, 0), 36, 1, facecolor=C_HEAD, edgecolor="#333", lw=1.2))
    ax.text(18, 0.5, "36 B", ha="center", va="center", fontsize=8, fontweight="bold")
    for i in range(96):
        ax.add_patch(Rectangle((36 + i * 14, 0), 14, 1,
                               facecolor=C_POINT if i % 2 == 0 else "#fff2cc",
                               edgecolor="#888", lw=0.4))
    ax.annotate("96 个点 × 14 B = 1344 B", xy=(36 + 48 * 14 + 7, 1.0),
                xytext=(36 + 38 * 14, 1.9), fontsize=10,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("头部 36 B", xy=(18, 1.0), xytext=(60, 1.9), fontsize=10,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlim(-10, 1395)
    ax.set_ylim(-0.1, 2.3)
    ax.set_xlabel("字节偏移")
    ax.set_yticks([])
    ax.grid(axis="x", alpha=0.3)

    # ---------------- ② 头部 ----------------
    ax = fig.add_subplot(gs[1])
    ax.set_title("② 头部 36 字节逐字段", fontsize=11, loc="left")
    fields = [
        (1, "版本", "0x%02x" % p[0], "[0]"),
        (2, "长度", "%d" % ln, "[1:3]"),
        (2, "厂商", p[3:5].hex(" "), "[3:5]"),
        (2, "点数", "%d" % dots, "[5:7]"),
        (2, "包序号", "%d" % seq, "[7:9]"),
        (2, "类型", p[9:11].hex(" "), "[9:11]"),
        (17, "保留（全 0）", "", "[11:28]"),
        (8, "设备时间戳 (ns)", "%.6f s" % (dev_ns / 1e9), "[28:36]"),
    ]
    x = 0
    for w, name, value, off in fields:
        box(ax, x, w, 0, 1, C_HEAD, name, value, off, fs=9, fs2=9)
        x += w
    ax.set_xlim(-0.3, 36.3)
    ax.set_ylim(-0.35, 1.45)
    ax.axis("off")

    # ---------------- ③ 单个点 ----------------
    ax = fig.add_subplot(gs[2])
    # 面板 ③ 分两支：设备 B 只有 float16 强度，没有 tag
    if tail == "half":
        pr, pt = vals[3], None
        ax.set_title("③ 第 %d 个点（14 字节）：坐标 + 强度（设备 B，尾部是 float16）" % idx,
                     fontsize=11, loc="left")
        fields = [
            (4, "x = %d mm\n(%.3f m)" % (px, px / 1000), C_X, "[0:4]"),
            (4, "y = %d mm\n(%.3f m)" % (py, py / 1000), C_Y, "[4:8]"),
            (4, "z = %d mm\n(%.3f m)" % (pz, pz / 1000), C_Z, "[8:12]"),
            (2, "强度 = %.2f dB" % pr, C_R, "[12:14]"),
        ]
    else:
        pr, pt = vals[3], vals[4]
        ax.set_title("③ 第 %d 个点（14 字节）：坐标 + 反射率 + tag（设备 A）" % idx,
                     fontsize=11, loc="left")
        fields = [
            (4, "x = %d mm\n(%.3f m)" % (px, px / 1000), C_X, "[0:4]"),
            (4, "y = %d mm\n(%.3f m)" % (py, py / 1000), C_Y, "[4:8]"),
            (4, "z = %d mm\n(%.3f m)" % (pz, pz / 1000), C_Z, "[8:12]"),
            (1, "反射率\n%d" % pr, C_R, "[12]"),
            (1, "tag\n%d" % pt, C_T, "[13]"),
        ]
    x = 0
    for w, name, face, off in fields:
        ax.add_patch(Rectangle((x, 0), w, 1, facecolor=face, edgecolor="#333", lw=1.0))
        ax.text(x + w / 2, 0.62, name, ha="center", va="center", fontsize=9)
        raw = p[36 + idx * 14 + x: 36 + idx * 14 + x + w].hex(" ")
        ax.text(x + w / 2, 0.22, raw, ha="center", va="center", fontsize=9, family="monospace")
        ax.text(x + w / 2, -0.08, off, ha="center", va="top", fontsize=8, color="#555")
        x += w
    ax.set_xlim(-0.2, 14.2)
    ax.set_ylim(-0.4, 1.2)
    ax.axis("off")

    # ---------------- ④ 汇总文字 ----------------
    ax = fig.add_subplot(gs[3])
    ax.axis("off")
    # 只在面板 ④ 用一次 sqrt，就近 import，不污染模块级命名空间
    import math
    per_point_us = (delta_ns / 96 / 1000.0) if delta_ns else 0.0
    rate_khz = (96 / (delta_ns / 1e9) / 1000.0) if delta_ns else 0.0
    # 汇总文字：填充率 / 本点距离 / 点频，全部由已解出的值算出
    txt = (
        "填充率：抽样统计平均 {fill:.0f}% 的点槽有回波，其余为 x=y=z=0 的空点\n"
        "坐标单位是毫米，÷1000 得米；本点距离 = √(x²+y²+z²) = {dist:.3f} m\n"
        "设备时间戳每包递增 {delta:,} ns = 96 点 × {per:.2f} µs，即点频 {rate:.0f} kHz"
    ).format(fill=fill_pct,
             dist=math.sqrt(px ** 2 + py ** 2 + pz ** 2) / 1000,
             delta=delta_ns, per=per_point_us, rate=rate_khz)
    ax.text(0.01, 0.5, txt, fontsize=10, va="center", linespacing=1.8)

    # 存盘：Agg 后端无需显示器，dpi=150 兼顾清晰度与文件大小
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print("已保存:", args.out, "%.0f KB" % (os.path.getsize(args.out) / 1024))


if __name__ == "__main__":
    main()
