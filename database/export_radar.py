#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""database/export_radar.py —— ② 点云导出（all\\*_all.csv → LIDAR\\<名>_radar.csv）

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

try:
    from .udp_common import (ALL_DIR, POINT_HEADER_LEN, POINT_PREFIX,
                             POINT_STRIDE, PROJECT_ROOT, iter_all_rows)
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from udp_common import (ALL_DIR, POINT_HEADER_LEN, POINT_PREFIX,
                            POINT_STRIDE, PROJECT_ROOT, iter_all_rows)

LIDAR_DIR = os.path.join(PROJECT_ROOT, "LIDAR")     # ② 的产物目录
# 输出目录：LIDAR\<名>_radar.csv（由上面的 LIDAR_DIR 决定）
OUTPUT_DIR = LIDAR_DIR
FIELDS = ["timestamp", "range", "doppler", "azimuth", "elevation", "power",
          "x", "y", "z", "comp_height", "comp_velocity", "u", "v",
          "label", "instance"]

INTENSITY_PORT = 57000          # 设备 B：点尾 2 字节是 float16 强度
MM = 0.001                      # 毫米 → 米


class _Stop(Exception):
    """达到 --max-points 时用来跳出循环。"""


def parse_payload(payload, sport, keep_zero=False):
    """把一条点云载荷拆成 15 列的行列表；不是点云载荷就返回 None。"""
    n = len(payload)
    if n < POINT_HEADER_LEN + POINT_STRIDE:
        return None
    if payload[:3] != POINT_PREFIX:
        return None
    if struct.unpack_from("<H", payload, 1)[0] != n:
        return None
    npts = struct.unpack_from("<H", payload, 5)[0]
    if npts <= 0 or POINT_HEADER_LEN + npts * POINT_STRIDE > n:
        return None

    f16 = str(sport) == str(INTENSITY_PORT)         # 设备 B 用 float16 强度
    out = []
    for i in range(npts):
        off = POINT_HEADER_LEN + i * POINT_STRIDE
        xi, yi, zi = struct.unpack_from("<iii", payload, off)
        if not keep_zero and xi == 0 and yi == 0 and zi == 0:
            continue                                # 空点（≈74%）
        x = xi * MM
        y = yi * MM
        z = zi * MM
        if f16:
            power = "%.2f" % struct.unpack_from("<e", payload, off + 12)[0]
        else:
            power = payload[off + 12]               # 反射率 u8（tag 忽略）
        rng = math.sqrt(x * x + y * y + z * z)
        az = math.atan2(y, x)
        el = math.atan2(z, math.hypot(x, y))
        out.append([None, "%.4f" % rng, "", "%.6f" % az, "%.6f" % el, power,
                    "%.4f" % x, "%.4f" % y, "%.4f" % z,
                    "", "", "", "", -1, 0])
    return out


def convert(all_csv, out_csv, keep_zero=False, max_points=0, verbose=True):
    """读 ① 的 all.csv，写点云 CSV，返回 (点数, 点云包数)。"""
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    n_pts = 0
    n_pkt = 0
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(FIELDS)
        try:
            for row in iter_all_rows(all_csv):
                pts = parse_payload(row["payload"], row["SrcPort"], keep_zero)
                if pts is None:
                    continue
                n_pkt += 1
                ts = "%.6f" % float(row["EpochTime"])
                for p in pts:
                    p[0] = ts
                    writer.writerow(p)
                    n_pts += 1
                    if max_points and n_pts >= max_points:
                        raise _Stop()
        except _Stop:
            pass

    if verbose:
        print("② 完成：%d 条点云包 → %d 点，耗时 %.1f 秒"
              % (n_pkt, n_pts, time.perf_counter() - t0))
        print("   %s (%.1f MB)" % (out_csv, os.path.getsize(out_csv) / 1024 / 1024))
    return n_pts, n_pkt


def newest_all_csv():
    """all\\ 里最新的 *_all.csv（没有就返回 None）。"""
    if not os.path.isdir(ALL_DIR):
        return None
    files = [os.path.join(ALL_DIR, f) for f in os.listdir(ALL_DIR)
             if f.endswith("_all.csv")]
    return max(files, key=os.path.getmtime) if files else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="② 点云导出：all.csv → LIDAR/*_radar.csv")
    ap.add_argument("-i", "--all", default=None, help="① 的产物，缺省取 all\\ 里最新的")
    ap.add_argument("-o", "--out", default=None,
                    help="输出 CSV，默认 %s\\<名>_radar.csv" % OUTPUT_DIR)
    ap.add_argument("--keep-zero", action="store_true", help="保留空点（全零）")
    ap.add_argument("--max-points", type=int, default=0, help="最多导出多少点，0 = 不限")
    args = ap.parse_args(argv)

    all_csv = args.all or newest_all_csv()
    if not all_csv or not os.path.isfile(all_csv):
        print("找不到 ① 的产物（*_all.csv）", file=sys.stderr)
        return 2
    stem = os.path.splitext(os.path.basename(all_csv))[0]
    stem = stem[:-4] if stem.endswith("_all") else stem
    out = args.out or os.path.join(OUTPUT_DIR, stem + "_radar.csv")
    try:
        convert(all_csv, out, keep_zero=args.keep_zero, max_points=args.max_points)
    except Exception as exc:
        print("导出失败: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())