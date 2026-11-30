#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""export/export_radar.py —— ② 点云导出（all\\*_all.csv → LIDAR\\<名>_radar.csv）

从 ① 的索引表里挑出点云载荷再拆点。**不写死端口**：按载荷特征识别——

    载荷 1380 B = 36 B 头 + 96 点 × 14 B
    头： [0]=0x00, [1:3]=u16 LE 长度 1380, [5:7]=u16 LE 点数 96
    点： [0:4] int32 LE x(mm), [4:8] y(mm), [8:12] z(mm),
         [12:14] 设备 A：u8 反射率 + u8 tag；设备 B（端口 57000）：float16 强度(dB)

设备 A 与 B 的端口不同（56300 / 57000），所以门槛只认"长度 + 魔数 + 点数域"，
端口仅用来决定点尾那 2 字节怎么解释。

输出 15 列，与 WaterScenes 口径一致：
    timestamp,range,doppler,azimuth,elevation,power,x,y,z,
    comp_height,comp_velocity,u,v,label,instance
（doppler / comp_* / u,v 本雷达不提供，留空；label=-1、instance=0 表示未标注）

坐标系：以传感器正下方的水面为原点（z=0 = 水面，z>0 = 水上方）。
x、y 以传感器为中心（x 前 y 左），z 自动检测水面高度后平移。
range / elevation 也随 z 平移同步重算。

输入：① 产出的 raw_data\\all\\*_all.csv（每行一条 UDP 载荷：SrcPort + PayloadHex 十六进制串，
      由 udp_common.iter_all_rows 还原成 bytes，键名 payload_viz）。
输出：raw_data\\LIDAR\\<名>_radar.csv（15 列，utf-8-sig 带 BOM）。

处理步骤：
    1. 逐行读 *_all.csv，取出 payload_viz 与 SrcPort，非点云载荷直接跳过；
    2. 用「长度 + 3 字节魔数 + 自述长度 + 点数域」四道校验认出点云包，再按
       36 B 包头 + 14 B/点 解包，顺手丢掉全零空点（实测约 74%）；
    3. 第一遍只扫 z 值，取低半区（z < 中位数）直方图主峰作为水面高度 z_water；
    4. 同时收集 (pcap epoch, 包头 ns) 样本对，np.polyfit 拟合 ns → epoch 线性时基；
    5. 第二遍写盘：z 平移到水面为零点，range / elevation 同步重算，timestamp 按
       包内序号把包时长摊到每个点上，逐行追加写出；
    6. 打印点数 / 包数 / 耗时，返回 (n_pts, n_pkt, z_water)。

用法：
    python export_radar.py                              # 自动取 all\\ 里最新的 _all.csv
    python export_radar.py -i all\\6666_all.csv
    python export_radar.py --keep-zero                  # 保留全零点（默认丢弃）
    python export_radar.py --max-points 1000000         # 只导前 100 万点
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import struct
import sys
import time

import numpy as np

try:
    from .udp_common import (ALL_DIR, POINT_HEADER_LEN, POINT_PREFIX,
                             POINT_STRIDE, PROJECT_ROOT, iter_all_rows)
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from udp_common import (ALL_DIR, POINT_HEADER_LEN, POINT_PREFIX,
                            POINT_STRIDE, PROJECT_ROOT, iter_all_rows)

LIDAR_DIR = os.path.join(PROJECT_ROOT, "raw_data", "LIDAR")   # ② 的产物目录
# 输出目录：LIDAR\<名>_radar.csv（由上面的 LIDAR_DIR 决定）
OUTPUT_DIR = LIDAR_DIR
# 默认输入：不传参数时用这个（改这里即可）
DEFAULT_INPUT = r"E:\pycharm project\pacp——csv\raw_data\all\7777_all.csv"
FIELDS = ["timestamp", "range", "doppler", "azimuth", "elevation", "power",
          "x", "y", "z", "comp_height", "comp_velocity", "u", "v",
          "label", "instance"]        # 15 列固定表头（WaterScenes 口径，列序不能改）

INTENSITY_PORT = 57000          # 设备 B：点尾 2 字节是 float16 强度
MM = 0.001                      # 毫米 → 米


class _Stop(Exception):
    """达到 --max-points 时用来跳出循环的哨兵异常（第二遍写盘里 raise、就地吃掉）。"""


def parse_payload(payload, sport, keep_zero=False, with_index=False):
    """把一条点云载荷拆成 15 列的行列表；不是点云载荷就返回 None。

    入参：payload = UDP 原始字节；sport = 源端口，只用来决定点尾 2 字节怎么解释
    （57000 = 设备 B 的 float16 强度，其余按 u8 反射率）；keep_zero 保留全零空点；
    with_index=True 时返回 [(包内序号, 行), ...]——逐点时间要用这个序号。
    返回：行列表（或 (序号, 行) 列表），每行就是一条待写出的 15 列 CSV 记录。
    坑：别的端口也可能发 1380 B 载荷，所以四道校验全过才算点云，否则返回 None。
    """
    # ① 长度门槛：至少 36 B 包头 + 1 个 14 B 点，短于此必是噪声
    n = len(payload)
    if n < POINT_HEADER_LEN + POINT_STRIDE:
        return None
    # ② 魔数：载荷前 3 字节必须是 00 64 05，避免把别的 UDP 流当点云
    if payload[:3] != POINT_PREFIX:
        return None
    # ③ 自述长度：偏移 1 的 u16 LE 应等于实际长度（不写死 1380，兼容别的包长）
    if struct.unpack_from("<H", payload, 1)[0] != n:
        return None
    # ④ 点数域：偏移 5 的 u16 LE 是点数，须 > 0 且点区不越界（防截断包）
    npts = struct.unpack_from("<H", payload, 5)[0]
    if npts <= 0 or POINT_HEADER_LEN + npts * POINT_STRIDE > n:
        return None

    # 端口只决定强度解释方式：设备 A(56300) u8 反射率、设备 B(57000) float16(dB)
    f16 = str(sport) == str(INTENSITY_PORT)         # 设备 B 用 float16 强度
    out = []
    for i in range(npts):
        off = POINT_HEADER_LEN + i * POINT_STRIDE   # 第 i 个点在 payload 里的起始偏移
        # 点结构：偏移 0/4/8 三个 int32 LE = x / y / z，单位 mm
        xi, yi, zi = struct.unpack_from("<iii", payload, off)
        if not keep_zero and xi == 0 and yi == 0 and zi == 0:
            continue                                # 空点（≈74%）
        x = xi * MM
        y = yi * MM
        z = zi * MM
        if f16:
            # 设备 B：点尾 2 字节是 float16（"<e"）强度，单位 dB，留 2 位小数
            power = "%.2f" % struct.unpack_from("<e", payload, off + 12)[0]
        else:
            power = payload[off + 12]               # 反射率 u8（tag 忽略）
        # 直角坐标 → 球坐标：range(m) / azimuth / elevation(rad)
        rng = math.sqrt(x * x + y * y + z * z)
        az = math.atan2(y, x)
        el = math.atan2(z, math.hypot(x, y))
        # 15 列一次成型：doppler/comp_*/u,v 本雷达没有，留空；label=-1、instance=0 = 未标注
        row = [None, "%.4f" % rng, "", "%.6f" % az, "%.6f" % el, power,
               "%.4f" % x, "%.4f" % y, "%.4f" % z,
               "", "", "", "", -1, 0]
        out.append((i, row) if with_index else row)
    return out


CLOCK_OFFSET = 28               # 包头 64 位纳秒时钟（偏移 32 是它的高 32 位）


def header_clock(payload):
    """从包头取 (ns64, 包内点数, 每点步长 ns)；非法载荷返回 None。

    坑：pcap 抓包时间戳相对传感器 ns 时钟有 1~13 ms 抖动，所以逐点时间信包头时钟，
    pcap 只做绝对基准。实测偏移 28 的 8 字节 = 传感器纳秒时钟，单调递增、无回绕
    （高 32 位每 4.29 s 进 1）；偏移 3 的 2 字节是包间隔（单位 0.1 µs，实测 4750 →
    475 µs/包）。返回 None 时调用方退回整包 pcap 时间戳。
    """
    # 与 parse_payload 同样的四道校验（长度 / 魔数 / 自述长度 / 点数域）
    n = len(payload)
    if n < POINT_HEADER_LEN + POINT_STRIDE or payload[:3] != POINT_PREFIX:
        return None
    if struct.unpack_from("<H", payload, 1)[0] != n:
        return None
    npts = struct.unpack_from("<H", payload, 5)[0]
    if npts <= 0 or POINT_HEADER_LEN + npts * POINT_STRIDE > n:
        return None
    # ns 时间戳：偏移 28 的 u64 LE；偏移 3 的 u16 是整包时长（单位 0.1 µs）
    ns = struct.unpack_from("<Q", payload, CLOCK_OFFSET)[0]
    ti = struct.unpack_from("<H", payload, 3)[0]          # 0.1 µs 单位
    step = (ti * 100) // npts if ti else 5000   # 0.1 µs → ns 再按点数摊；ti=0 兜底 5000 ns/点
    return ns, npts, step


def convert(all_csv, out_csv, keep_zero=False, max_points=0, verbose=True,
            use_sensor_clock=True):
    """读 ① 的 all.csv，写点云 CSV，返回 (点数, 点云包数, 水面高度)。

    入参：all_csv = 输入 *_all.csv；out_csv = 输出 CSV（目录不存在会自动创建）；
    keep_zero 保留全零空点；max_points > 0 时最多写这么多点（0 = 不限）；
    verbose 打印进度；use_sensor_clock=False 退回整包 pcap 时间戳（老行为）。
    返回：(n_pts, n_pkt, z_water)；输入里一个点都没有时返回 (0, 0, 0.0)。
    坑：去畸变要的是逐点时间，pcap 时间戳有 ms 级抖动，必须靠包头 ns 时钟拟合。

    时间戳：默认用包头 64 位纳秒时钟（偏移 28），线性拟合到 epoch 秒后**逐点**写入
    —— pcap 抓包时间戳相对它有 1~13 ms 抖动，包头时钟是 ns 级干净的，去畸变靠它；
    同一包的 96 个点按 dot_num 等分包时间跨度，得到真正的逐点时间（不再整包共用
    一个时间戳）。--pcap-time 可退回老行为。

    坐标系：以传感器为原点（x 前 y 左 z 上）。z 在写入前统一平移到水面为零点
    —— 先扫一遍 z 直方图找水面（低处主峰），再输出 z' = z - z_water，
    传感器自身高度 = -z_water（正值，在水面上方）。
    """
    t0 = time.perf_counter()                                # 只用于最后打印耗时
    # 产物目录（raw_data/LIDAR）可能还不存在，先建出来
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)

    # --- 第一遍：收集 z 找水面 + 收集 (epoch, ns) 对做时钟拟合 ---
    z_vals = []                                             # 全部点的 z（mm 已换算成 m）
    clk_e, clk_n = [], []                                   # pcap epoch 秒 / 包头 ns，配对做拟合
    for row in iter_all_rows(all_csv):
        payload = row["payload_viz"]                        # ① 已还原成原始字节
        pts = parse_payload(payload, row["SrcPort"], keep_zero)
        # 不是点云载荷（别的端口 / 别的协议）直接跳过
        if pts is None:
            continue
        for p in pts:
            z_vals.append(float(p[8]))                      # p[8] 是已格式化的 z 字符串
        # 时钟样本只取前 20 万个包：足够拟合，又不会把小内存撑爆
        if use_sensor_clock and len(clk_n) < 200000:
            c = header_clock(payload)
            if c is not None and c[0]:
                try:
                    clk_e.append(float(row["EpochTime"]))
                except (TypeError, ValueError):
                    continue                                # 时间列缺失 / 非数字，跳过该包
                clk_n.append(float(c[0]))
        # 第一遍也受 --max-points 约束，免得大文件白扫一遍
        if max_points and len(z_vals) >= max_points:
            break
    if not z_vals:
        return 0, 0, 0.0                                    # 一个点都没有：空产物
    z_arr = np.asarray(z_vals)
    # 水面 = 低半区（z < 中位数的部分）的直方图主峰
    low = z_arr[z_arr < np.median(z_arr)]
    # 低半区点太少，直方图不可靠，退回中位数
    if len(low) < 100:
        z_water = float(np.median(low)) if len(low) else 0.0
    else:
        # 0.25 m 一格做直方图，取最高格的中点当水面高度
        hist, edges = np.histogram(low, bins=np.arange(low.min(), low.max() + 0.25, 0.25))
        z_water = float((edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2)
    if verbose:
        print("  水面检测: z = %.2f m（传感器在 z = +%.2f m）" % (z_water, -z_water))

    # --- 时钟拟合：epoch = base + slope·(ns − n0) ---
    base = None                                             # None = 拟合失败，用 pcap 时间戳
    slope = 0.0
    n0 = 0.0                                                # 拟合用的 ns 原点（大数相减会掉精度）
    if use_sensor_clock and len(clk_n) >= 100:
        n_arr = np.asarray(clk_n, dtype=float)
        e_arr = np.asarray(clk_e, dtype=float)
        n0 = float(n_arr[0])
        xs = n_arr - n0                                     # 以首包为原点，减小数值量级
        ys = e_arr - e_arr[0]
        slope, icpt = np.polyfit(xs, ys, 1)                 # 一阶最小二乘：ns → epoch 秒
        # 合理性检查：1 s 墙钟应等于 1e9 ns，slope 落在 0.5e-9~1.5e-9 之外判为配对失败
        if 0.5e-9 < slope < 1.5e-9:
            base = float(e_arr[0] + icpt)
            resid = float(np.max(np.abs(ys - (slope * xs + icpt))))
            if verbose:
                print("  逐点时钟：%d 个包头纳秒时钟拟合，残差 ≤ %.1f ms（pcap 只做绝对基准）"
                      % (len(n_arr), resid * 1e3))
        else:
            if verbose:
                print("  时钟拟合异常（slope=%.3e），退回 pcap 时间戳" % slope)
            base = None

    def epoch_of(ns):
        """包头 ns → epoch 秒；只在 base 拟合成功时被调用（线性映射，够快不做校验）。"""
        return base + slope * (ns - n0)

    # --- 第二遍：写入（z 已减去水面偏移，时间用逐点时钟）---
    n_pts = 0
    n_pkt = 0
    z_off = -z_water                        # z' = z + z_off，把水面平移到 z = 0
    step = 5000                             # 兜底：5 µs/点（96 点 / 480 µs）
    prev_ns = None                          # 上一包的包头 ns，用来量真实包间隔
    # utf-8-sig：写出 BOM，Excel 双击不乱码；边解析边写，不把全量点堆进内存
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(FIELDS)             # 先写 15 列表头
        try:
            for row in iter_all_rows(all_csv):
                payload = row["payload_viz"]
                pts = parse_payload(payload, row["SrcPort"], keep_zero, with_index=True)
                if pts is None:
                    continue
                n_pkt += 1
                c = header_clock(payload) if base is not None else None   # 没拟合出时基就不必算 ns
                if c is not None and c[0]:
                    ns_i = c[0]
                    # 用相邻两包的实测间隔 / 点数当每点步长，比包头里的时长字段更贴近实测
                    if prev_ns is not None and 0 < ns_i - prev_ns < 2000000:
                        step = (ns_i - prev_ns) // c[1]      # 实测包间隔 / 点数
                    else:
                        step = c[2]                          # 首包 / 间隔跳变：用包头理论步长
                    prev_ns = ns_i
                else:
                    ns_i = None
                ts_pcap = "%.6f" % float(row["EpochTime"])   # 退回老行为时的整包时间戳
                # 包里第 idx 个点：ns 从包头时刻起按 step 线性外推
                for idx, p in pts:
                    # timestamp = epoch 秒，7 位小数（≈100 ns 分辨率）
                    p[0] = ("%.7f" % epoch_of(ns_i + idx * step)) if ns_i is not None else ts_pcap
                    # 重新计算 z 相关字段（z、range、elevation 都随平移变化）
                    x_ = float(p[6]); y_ = float(p[7]); z_ = float(p[8]) + z_off
                    p[8] = "%.4f" % z_
                    p[1] = "%.4f" % math.sqrt(x_*x_ + y_*y_ + z_*z_)
                    p[4] = "%.6f" % math.atan2(z_, math.hypot(x_, y_))
                    writer.writerow(p)          # 逐行追加写出，内存占用与输入大小无关
                    n_pts += 1
                    if max_points and n_pts >= max_points:
                        raise _Stop()           # 用异常跳出 for + try 两层
        except _Stop:
            pass

    if verbose:
        print("② 完成：%d 条点云包 → %d 点，耗时 %.1f 秒"
              % (n_pkt, n_pts, time.perf_counter() - t0))
        print("   %s (%.1f MB)" % (out_csv, os.path.getsize(out_csv) / 1024 / 1024))
    return n_pts, n_pkt, z_water


def newest_all_csv():
    """在 all 目录里按 mtime 取最新的 *_all.csv 路径；目录缺失或没有产物时返回 None。

    入参：无（目录取自 udp_common.ALL_DIR）；返回：绝对路径字符串或 None。
    坑：文件名里的数字大小不等于抓包先后，所以按修改时间挑，而不是按名字排序。
    """
    if not os.path.isdir(ALL_DIR):
        return None
    # 只认 ① 的产物命名 *_all.csv
    files = [os.path.join(ALL_DIR, f) for f in os.listdir(ALL_DIR)
             if f.endswith("_all.csv")]
    return max(files, key=os.path.getmtime) if files else None


def main(argv=None):
    """命令行入口：解析参数 → 定输入 / 输出 → 调 convert；返回进程退出码。

    入参 argv 为参数列表（None = 取自 sys.argv）；返回 0 成功、1 导出异常、2 找不到输入。
    坑：默认会落到 DEFAULT_INPUT 这个写死的路径，换数据集时记得显式 -i，别被默认值坑到。
    """
    ap = argparse.ArgumentParser(description="② 点云导出：all.csv → LIDAR/*_radar.csv")
    ap.add_argument("input", nargs="?", default=None,
                    help="输入 all.csv 路径（缺省用 DEFAULT_INPUT）")
    ap.add_argument("-i", "--all", default=None, help="同上，显式指定输入")
    ap.add_argument("-o", "--out", default=None,
                    help="输出 CSV，默认 %s\\<名>_radar.csv" % OUTPUT_DIR)
    ap.add_argument("--keep-zero", action="store_true", help="保留空点（全零）")
    ap.add_argument("--max-points", type=int, default=0, help="最多导出多少点，0 = 不限")
    ap.add_argument("--pcap-time", action="store_true",
                    help="用 pcap 抓包时间戳（老行为）；默认用包头纳秒时钟出逐点时间")
    args = ap.parse_args(argv)

    # 输入优先级：位置参数 > -i/--all > DEFAULT_INPUT > all 目录里最新的 *_all.csv
    all_csv = args.input or args.all or DEFAULT_INPUT or newest_all_csv()
    if not all_csv or not os.path.isfile(all_csv):
        print("找不到 ① 的产物（*_all.csv）", file=sys.stderr)
        return 2
    # 输出名：输入名去掉 _all 后缀，再拼 _radar.csv
    stem = os.path.splitext(os.path.basename(all_csv))[0]
    stem = stem[:-4] if stem.endswith("_all") else stem
    out = args.out or os.path.join(OUTPUT_DIR, stem + "_radar.csv")
    try:
        convert(all_csv, out, keep_zero=args.keep_zero, max_points=args.max_points,
                use_sensor_clock=not args.pcap_time)
    except Exception as exc:
        # 打印原因即可，别抛栈；退出码 1 交给调用方判断
        print("导出失败: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())