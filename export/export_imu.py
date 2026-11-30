#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""export/export_imu.py —— ③ IMU 导出（all\\*_all.csv → IMU\\<名>_imu.csv）

从 ① 的索引表里挑出 IMU 载荷。识别同样不看端口，只看长度：

    载荷 60 B = 36 B 头 + 6 × float32
    [1:3]  u16 LE 长度域 = 60
    [36:48] float32 ×3  角速度  (rad/s)
    [48:60] float32 ×3  加速度  (g)，导出时 × 9.80665 换成 m/s²

输出列与 WaterScenes 对齐：

    timestamp, pitch, roll, yaw,
    angular_velocity_x/y/z, linear_acceleration_x/y/z, magnetic_field_x/y/z

    · pitch / roll 由加速度反解（度）：pitch = asin(-ax/|a|)，roll = atan2(ay, az)
    · yaw、magnetic_field_* 留空（本设备无磁力计）
    · linear_acceleration 已是 m/s²，与 WaterScenes 的 ≈9.84 同量级

用法：
    python export_imu.py                       # 自动取 all\\ 里最新的 _all.csv
    python export_imu.py -i all\\6666_all.csv
    python export_imu.py --gyro-deg            # 角速度换成 deg/s
    python export_imu.py --flat-attitude       # 不反解姿态（pitch/roll 留空）
    python export_imu.py --max-rows 10000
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
    from .udp_common import (ALL_DIR, IMU_PAYLOAD_LEN, PROJECT_ROOT, iter_all_rows)
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from udp_common import (ALL_DIR, IMU_PAYLOAD_LEN, PROJECT_ROOT, iter_all_rows)

IMU_DIR = os.path.join(PROJECT_ROOT, "raw_data", "IMU")       # ③ 的产物目录
# 输出目录：IMU\<名>_imu.csv（由上面的 IMU_DIR 决定）
OUTPUT_DIR = IMU_DIR
# 默认输入：不传参数时用这个（改这里即可）
DEFAULT_INPUT = r"E:\pycharm project\pacp——csv\raw_data\all\99999_all.csv"
FIELDS = ["timestamp", "pitch", "roll", "yaw",
          "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
          "linear_acceleration_x", "linear_acceleration_y", "linear_acceleration_z",
          "magnetic_field_x", "magnetic_field_y", "magnetic_field_z"]

G = 9.80665                     # g → m/s²
RAD2DEG = 180.0 / math.pi


def parse_payload(payload):
    """60 B 的 IMU 载荷 → (gx, gy, gz, ax, ay, az)[g]；不是就返回 None。"""
    if len(payload) != IMU_PAYLOAD_LEN:
        return None
    if struct.unpack_from("<H", payload, 1)[0] != IMU_PAYLOAD_LEN:
        return None
    return struct.unpack_from("<6f", payload, 36)


def attitude(ax, ay, az):
    """由加速度反解 pitch / roll（度）；加速度为 0（静止失重/缺数据）时返回空串。

    pitch = asin(-ax/|a|)，roll = atan2(ay, az)。
    只在静止时可信：运动时的加速度会污染重力方向。
    """
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm < 1e-6:
        return "", ""
    s = max(-1.0, min(1.0, -ax / norm))
    return "%.6f" % (math.asin(s) * RAD2DEG), "%.6f" % (math.atan2(ay, az) * RAD2DEG)


def convert(all_csv, out_csv, gyro_deg=False, flat_attitude=False,
            max_rows=0, verbose=True):
    """① 的 all.csv → IMU 13 列 CSV，返回写出行数。

    打印说明：
      · 载荷只认 60 B 且 [1:3] 长度域 = 60 的包，其它（雷达/视频流）自动跳过
      · 角速度默认 rad/s（WaterScenes 口径），--gyro-deg 才转 deg/s
      · 加速度载荷里是 g，乘 G 换成 m/s²
      · pitch/roll 由重力方向反解，只在静止时可信；--flat-attitude 可整列留空
      · yaw 与磁力计三列留空：本设备没有磁力计
    """
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    n = 0
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(FIELDS)
        for row in iter_all_rows(all_csv):        # 流式读，逐行判断是不是 IMU 载荷
            rec = parse_payload(row["payload_viz"])
            if rec is None:                       # 不是 60 B 的 IMU 包，跳过
                continue
            gx, gy, gz, ax, ay, az = rec
            if gyro_deg:                          # rad/s → deg/s（可选）
                gx, gy, gz = gx * RAD2DEG, gy * RAD2DEG, gz * RAD2DEG
            ax, ay, az = ax * G, ay * G, az * G   # g → m/s²
            pitch, roll = ("", "") if flat_attitude else attitude(ax, ay, az)
            writer.writerow([row["EpochTime"], pitch, roll, "",     # yaw 留空
                             "%.6f" % gx, "%.6f" % gy, "%.6f" % gz,
                             "%.6f" % ax, "%.6f" % ay, "%.6f" % az,
                             "", "", ""])                            # 磁力计三列留空
            n += 1
            if max_rows and n >= max_rows:        # 试跑时限制行数
                break

    if verbose:
        print("③ 完成：%d 条 IMU → %s (%.1f MB)，耗时 %.1f 秒"
              % (n, out_csv, os.path.getsize(out_csv) / 1024 / 1024,
                 time.perf_counter() - t0))
    return n


def newest_all_csv():
    if not os.path.isdir(ALL_DIR):
        return None
    files = [os.path.join(ALL_DIR, f) for f in os.listdir(ALL_DIR)
             if f.endswith("_all.csv")]
    return max(files, key=os.path.getmtime) if files else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="③ IMU 导出：all.csv → IMU/*_imu.csv")
    ap.add_argument("input", nargs="?", default=None,
                    help="输入 all.csv 路径（缺省用 DEFAULT_INPUT）")
    ap.add_argument("-i", "--all", default=None, help="同上，显式指定输入")
    ap.add_argument("-o", "--out", default=None,
                    help="输出 CSV，默认 %s\\<名>_imu.csv" % OUTPUT_DIR)
    ap.add_argument("--gyro-deg", action="store_true", help="角速度换成 deg/s")
    ap.add_argument("--flat-attitude", action="store_true", help="不反解 pitch/roll")
    ap.add_argument("--max-rows", type=int, default=0, help="最多导出多少行，0 = 不限")
    args = ap.parse_args(argv)

    all_csv = args.input or args.all or DEFAULT_INPUT or newest_all_csv()
    if not all_csv or not os.path.isfile(all_csv):
        print("找不到 ① 的产物（*_all.csv）", file=sys.stderr)
        return 2
    stem = os.path.splitext(os.path.basename(all_csv))[0]
    stem = stem[:-4] if stem.endswith("_all") else stem
    out = args.out or os.path.join(OUTPUT_DIR, stem + "_imu.csv")
    try:
        convert(all_csv, out, gyro_deg=args.gyro_deg,
                flat_attitude=args.flat_attitude, max_rows=args.max_rows)
    except Exception as exc:
        print("导出失败: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())