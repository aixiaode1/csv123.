#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""export/export_all.py —— ① 全量导出（pcap/pcapng → all\\<名>_all.csv）

把抓包里**所有 UDP 包**原样导出成一张索引表，不做任何上层解析：

    No, Time, EpochTime, SrcIP, SrcPort, DstIP, DstPort, UDPLen, PayloadHex

PayloadHex 默认写**完整载荷**（`--hex 0`）——②③ 要从这里反解点云和 IMU，
截断就没法用了；只想看一眼结构时才用 `--hex 32` 缩小文件。

用法：
    python export_all.py                                  # 读 DEFAULT_PCAP
    python export_all.py "E:\\lidardata\\6666.pcapng"
    python export_all.py "....pcapng" --start 20 --duration 15
    python export_all.py "....pcapng" --max-packets 5000  # 只导前 5000 个 UDP 包

容器层与 UDP 提取复用 udp_common（与 ②③ 同一份口径）。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

try:                                        # 作为包导入（payload_viz 里 import export.*）
    from .udp_common import (ALL_FIELDS, ALL_DIR, iter_records, udp_of)
except ImportError:                         # 直接 python export_all.py 运行
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from udp_common import (ALL_FIELDS, ALL_DIR, iter_records, udp_of)

import csv

DEFAULT_PCAP = r"E:\lidardata\6666.pcapng"      # 不传参时默认读这个文件
# 输出目录：① 的产物统一放 all\（由 udp_common.ALL_DIR 决定）
OUTPUT_DIR = ALL_DIR


def convert(pcap_path, csv_path, hex_bytes=0, max_packets=0,
            start=0.0, duration=None, verbose=True):
    """把一个抓包里的全部 UDP 包写成索引 CSV，返回 (包数, 各流统计)。

    参数：
        hex_bytes   载荷保留字节数，0 = 完整（下拉 ②③ 要解析全量，别截断）
        max_packets 最多导出多少包，0 = 不限（试跑时用）
        start       从抓包第几秒开始（时间轴按第一个 UDP 包算）
        duration    取多长（秒），None = 到结尾
    返回：
        n     实际写出的包数
        flows {(src, sport, dst, dport): [包数, 字节数]}，用于打印流量 TOP10
    """
    t0 = time.perf_counter()
    flows = {}
    t_first = None      # 第一个 UDP 包的时间戳，作为 start/duration 的零点
    stop_ts = None      # start + duration 换算出的绝对截止时刻
    n = 0
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:   # utf-8-sig 让 Excel 不乱码
        writer = csv.writer(fh)
        writer.writerow(ALL_FIELDS)
        for ts, linktype, frame in iter_records(pcap_path):   # 流式读，2 GB 抓包也不占内存
            info = udp_of(frame, linktype)
            if info is None:                                  # 非 UDP（TCP/ARP/ICMP…）跳过
                continue
            src, sport, dst, dport, payload = info
            if t_first is None:
                t_first = ts
                stop_ts = ts + duration if duration else None
            if ts - t_first < start:                          # 还没到起点
                continue
            if stop_ts is not None and ts > stop_ts:          # 超过时长，后面不用看了
                break

            n += 1
            key = (src, sport, dst, dport)
            rec = flows.get(key)                              # 顺便累计每条流的包数/字节数
            if rec is None:
                flows[key] = [1, len(payload)]
            else:
                rec[0] += 1
                rec[1] += len(payload)

            hexs = payload.hex() if hex_bytes == 0 else payload[:hex_bytes].hex()
            writer.writerow([n, "%.6f" % ts, "%.6f" % ts, src, sport, dst, dport,
                             len(payload), hexs])
            if max_packets and n >= max_packets:              # 试跑上限
                break

    if verbose:
        cost = time.perf_counter() - t0
        print("① 完成：%d 个 UDP 包，%d 条流，耗时 %.1f 秒" % (n, len(flows), cost))
        print("   %s (%.1f MB)" % (csv_path, os.path.getsize(csv_path) / 1024 / 1024))
        for key, (pkts, nbytes) in sorted(flows.items(), key=lambda kv: -kv[1][0])[:10]:
            print("     %s:%d -> %s:%d  %d 包  %.1f MB"
                  % (key[0], key[1], key[2], key[3], pkts, nbytes / 1024 / 1024))
    return n, flows


def main(argv=None):
    ap = argparse.ArgumentParser(description="① 全量导出：抓包里所有 UDP 数据 → 索引 CSV")
    ap.add_argument("pcap", nargs="?", default=DEFAULT_PCAP,
                    help="抓包文件 .pcap / .pcapng，默认 %s" % DEFAULT_PCAP)
    ap.add_argument("-o", "--csv", default=None,
                    help="输出 CSV，默认 %s\\<名>_all.csv" % OUTPUT_DIR)
    ap.add_argument("--hex", type=int, default=0,
                    help="载荷保留字节数，0 = 完整（默认，下游需要），32 = 只看结构")
    ap.add_argument("--max-packets", type=int, default=0, help="最多导出多少个 UDP 包，0 = 不限")
    ap.add_argument("--start", type=float, default=0.0, help="从第几秒开始")
    ap.add_argument("--duration", type=float, default=None, help="取多长（秒）")
    args = ap.parse_args(argv)

    path = os.path.abspath(args.pcap)
    if not os.path.isfile(path):
        print("找不到文件: %s" % path, file=sys.stderr)
        return 2

    csv_path = args.csv or os.path.join(
        OUTPUT_DIR, os.path.splitext(os.path.basename(path))[0] + "_all.csv")
    try:
        convert(path, csv_path, hex_bytes=args.hex, max_packets=args.max_packets,
                start=args.start, duration=args.duration)
    except Exception as exc:
        print("导出失败: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())