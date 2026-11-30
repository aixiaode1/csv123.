#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""export/udp_common.py —— pcap/pcapng 解析 + UDP 提取（公共层）

三个 export_*.py 与 payload_viz\\ 下的画图脚本共用这一份口径，避免各写一套：

    iter_records(path)            -> 逐条产出 (抓包时间, 链路类型, 原始帧)
    udp_of(frame, linktype)       -> (src, sport, dst, dport, payload_viz) 或 None
    iter_all_rows(path)           -> 逐行读 ① 的 *_all.csv，产出 dict

只要抓包里是 UDP，本层就能拿到载荷；认不认某条载荷由上层（export_radar /
export_imu）自己按长度/魔数/点数域判断，不看端口——两台设备的端口不同
（56300 与 57000），写死端口会一个点都读不出来。
"""

from __future__ import annotations

import csv
import os
import struct
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)

# ---------------- 路径（改这里即可） ----------------
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "raw_data", "all")   # ① 全量 CSV 的输出目录
ALL_DIR = OUTPUT_DIR                               # 旧名，保留兼容

# ---------------- 容器层常量 ----------------
PCAP_MAGICS = {
    b"\xd4\xc3\xb2\xa1": ("<", 1e6), b"\xa1\xb2\xc3\xd4": (">", 1e6),
    b"\x4d\x3c\xb2\xa1": ("<", 1e9), b"\xa1\xb2\x3c\x4d": (">", 1e9),
}
PCAPNG_MAGIC = b"\x0a\x0d\x0d\x0a"

# ① 全量 CSV 的列
ALL_FIELDS = ["No", "Time", "EpochTime", "SrcIP", "SrcPort",
              "DstIP", "DstPort", "UDPLen", "PayloadHex"]

# ---------------- 点云 / IMU 载荷常量（上层复用） ----------------
POINT_PAYLOAD_LEN = 1380        # 36 B 头 + 96 点 × 14 B
POINT_HEADER_LEN = 36
POINT_STRIDE = 14
POINT_PREFIX = b"\x00\x64\x05"  # 载荷前 3 字节魔数
IMU_PAYLOAD_LEN = 60            # 36 B 头 + 6 × float32
IMU_PORT = 56400                # 仅用于识别设备 A 的 IMU 流（不强制）


def iter_records(path):
    """逐条产出 (抓包时间, 链路类型, 原始帧字节)，自动识别 pcap / pcapng。

    判断只看文件头 4 字节：
        0a0d0d0a           → pcapng（块结构，字节序要从 SHB 里取）
        d4c3b2a1 / 4d3cb2a1 等 → pcap（后面是大小端与微秒/纳秒的 4 种组合）
    读错格式会直接抛 ValueError，避免下游拿到空数据还以为文件是空的。
    """
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic == PCAPNG_MAGIC:
            fh.seek(0)              # pcapng 的分支要重读 Section Header，指针回零
            yield from _pcapng(fh)
        elif magic in PCAP_MAGICS:
            yield from _pcap(fh, magic)
        else:
            raise ValueError("不是 pcap/pcapng 文件（文件头 %r）" % magic)


def _pcap(fh, magic):
    """经典 pcap：24 B 全局头（已读 4 B 魔数）+ 每包 16 B 记录头 + 数据。"""
    endian, div = PCAP_MAGICS[magic]      # div：微秒=1e6，纳秒=1e9
    rest = fh.read(20)
    if len(rest) < 20:
        return
    linktype = struct.unpack(endian + "I", rest[16:20])[0]   # 全局头末尾是链路类型
    while True:
        hdr = fh.read(16)
        if len(hdr) < 16:                 # 文件尾或截断
            return
        sec, frac, incl, _orig = struct.unpack(endian + "IIII", hdr)
        if incl > 0x04000000:              # 64 MB 以上肯定是坏了，别硬读
            raise ValueError("异常抓包长度: %d" % incl)
        data = fh.read(incl)
        if len(data) < incl:               # 截断的抓包：能读到多少算多少
            return
        yield sec + frac / div, linktype, data


def _pcapng(fh):
    """pcapng：块循环。SHB 定字节序 → IDB 记链路类型/时间精度 → EPB 出数据包。"""
    endian, interfaces = "<", []
    while True:
        head = fh.read(8)
        if len(head) < 8:
            return
        if head[0:4] == PCAPNG_MAGIC:                 # Section Header Block
            bom = fh.read(4)
            if len(bom) < 4:
                return
            # 0x1A2B3C4D 按大端读才对，说明整个文件是大端
            endian = ">" if bom == b"\x1a\x2b\x3c\x4d" else "<"
            blen = struct.unpack(endian + "I", head[4:8])[0]
            fh.read(blen - 12)                        # 跳过 SHB 剩余部分
            interfaces = []                           # 新的 section 重置接口表
            continue
        btype, blen = struct.unpack(endian + "II", head)
        if blen < 12 or blen > 0x0FFFFFFF:            # 长度异常说明端序判断错了
            raise ValueError("pcapng 块长度异常: %d" % blen)
        rest = fh.read(blen - 8)
        if len(rest) < blen - 8:
            return
        body = rest[:-4]                              # 末尾 4 B 是重复的长度，去掉
        if btype == 1:                                # Interface Description Block
            linktype = struct.unpack(endian + "H", body[0:2])[0]
            divisor, pos = 10 ** 6, 8                 # 默认微秒精度
            while pos + 4 <= len(body):               # 遍历选项：code + len + value
                code, olen = struct.unpack(endian + "HH", body[pos:pos + 4])
                pos += 4
                if code == 0:                         # opt_endofopt
                    break
                if code == 9 and olen >= 1:           # if_tsresol：时间戳分辨率
                    v = body[pos]
                    divisor = (2 ** (v & 0x7F)) if (v & 0x80) else (10 ** v)
                pos += (olen + 3) // 4 * 4            # 选项按 4 字节对齐
            interfaces.append((linktype, divisor))
        elif btype == 6:                              # Enhanced Packet Block
            if len(body) < 20:
                continue
            iface, hi, lo, cap, _orig = struct.unpack(endian + "IIIII", body[:20])
            linktype, div = interfaces[iface] if iface < len(interfaces) else (1, 10 ** 6)
            # 64 位时间戳拼起来再除以分辨率，才是秒
            yield ((hi << 32) | lo) / div, linktype, body[20:20 + cap]


def _ipv6_str(raw):
    try:
        import socket
        return socket.inet_ntop(socket.AF_INET6, raw)
    except Exception:
        return ":".join(raw[i:i + 2].hex() for i in range(0, 16, 2))


def udp_of(frame, linktype):
    """返回 (src_ip, sport, dst_ip, dport, payload_viz) 或 None。"""
    if linktype == 1:                                   # Ethernet
        if len(frame) < 14:
            return None
        off, etype = 12, struct.unpack(">H", frame[12:14])[0]
        while etype in (0x8100, 0x88A8, 0x9100) and len(frame) > off + 6:
            off += 4
            etype = struct.unpack(">H", frame[off:off + 2])[0]
        ip = off + 2
    elif linktype in (101, 12):                         # raw IP
        ip = 0
        etype = 0x0800 if frame and (frame[0] >> 4) == 4 else 0x86DD
    else:
        return None
    if ip >= len(frame):
        return None

    if etype == 0x0800:                                 # IPv4
        if len(frame) < ip + 20 or (frame[ip] >> 4) != 4:
            return None
        ihl = (frame[ip] & 0x0F) * 4
        if frame[ip + 9] != 17:                         # 非 UDP
            return None
        if struct.unpack(">H", frame[ip + 6:ip + 8])[0] & 0x1FFF:
            return None                                 # 分片偏移非 0，载荷不完整
        src = ".".join(str(b) for b in frame[ip + 12:ip + 16])
        dst = ".".join(str(b) for b in frame[ip + 16:ip + 20])
        udp = ip + ihl
    elif etype == 0x86DD:                               # IPv6
        if len(frame) < ip + 40:
            return None
        nh = frame[ip + 6]
        src = _ipv6_str(frame[ip + 8:ip + 24])
        dst = _ipv6_str(frame[ip + 24:ip + 40])
        udp = ip + 40
        for _ in range(8):                              # 跳过扩展头
            if nh in (0, 43, 60):
                if len(frame) < udp + 8:
                    return None
                nh, udp = frame[udp], udp + (frame[udp + 1] + 1) * 8
            elif nh == 51:
                if len(frame) < udp + 8:
                    return None
                nh, udp = frame[udp], udp + (frame[udp + 1] + 2) * 4
            elif nh == 44:
                return None                             # 分片
            else:
                break
        if nh != 17:
            return None
    else:
        return None

    if len(frame) < udp + 8:
        return None
    sport, dport, ulen = struct.unpack(">HHH", frame[udp:udp + 6])
    payload = frame[udp + 8:udp + 8 + max(0, ulen - 8)] if ulen >= 8 else frame[udp + 8:]
    return src, sport, dst, dport, payload


# ---------------------------------------------------------------- 读 ① 的产物
def iter_all_rows(path):
    """逐行读 *_all.csv，产出 dict（含 payload_viz 原始字节，键名 payload_viz）。"""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        for row in rd:
            hexs = row.get("PayloadHex") or ""
            try:
                row["payload_viz"] = bytes.fromhex(hexs)
            except ValueError:
                row["payload_viz"] = b""
            yield row


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="公共层自检：数一数抓包里有多少 UDP 流")
    ap.add_argument("pcap")
    args = ap.parse_args(argv)
    flows = {}
    for ts, lt, frame in iter_records(args.pcap):
        info = udp_of(frame, lt)
        if info is None:
            continue
        key = (info[1], info[3])
        flows[key] = flows.get(key, 0) + 1
    for (sp, dp), n in sorted(flows.items(), key=lambda kv: -kv[1]):
        print("  %d -> %d : %d 包" % (sp, dp, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())