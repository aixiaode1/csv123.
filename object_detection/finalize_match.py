# -*- coding: utf-8 -*-
"""按人工确认的对应关系，输出 correspondence / per_frame / 叠图。

自动匹配（bridge_match.py、bridge_match_track.py）在"方位几乎不变 + 雷达 70 m 截断"
的条件下分辨力不足，所以最终映射在这里显式写出，并把证据一起落盘。

    python object_detection/finalize_match.py

输入：
    video_track/out/track.csv        视频侧逐帧轨道表（frame,time_s,track_id,conf,x1..y2）
    data/w18_bridge_full.csv         雷达侧桥候选（time_s,cx,cy,r,span,score...）
    raw_data/videoi/*.mp4            原视频（只为抽帧画叠图）

输出（video/match/）：
    correspondence.csv   每个结构一行：track 链、时间范围、框宽中位、对应的雷达 az/r、证据
    per_frame.csv        逐帧框：是哪座结构的、框坐标、置信度
    overlay/*.jpg        叠图：红框标出该结构，左上角写结构与雷达参数
    verify_sheet.jpg     从叠图里均匀挑 6 张拼成 2×3，用于快速验收
    report.txt           判据说明 + 不确定项

对应关系不在代码里算，而是写在下面的 STRUCTS 常量里（人工确认后用）。
证据来源：yolo/runs/track_v2.csv（ByteTrack 轨道）+ w18_bridge_full.csv（雷达簇）
"""
import csv
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VIDEO = os.path.join(_ROOT, "object_detection", "video")

# ================= 输入 / 输出（改这里） =================
TRACK_CSV = os.path.join(_ROOT, "object_detection", "video_track", "out", "track.csv")  # 视频侧轨道表
RADAR_CSV = os.path.join(_ROOT, "object_detection", "data", "w18_bridge_full.csv")     # 雷达侧桥候选
VIDEO = os.path.join(_ROOT, "raw_data", "videoi",
                     "K21407651_1_20231206T160543Z_20231206T161052Z.mp4")              # 原视频（抽帧用）
OUT_DIR = os.path.join(_VIDEO, "match")                                                # 结果目录

# ================= 可调参数（改这里） =================
OFFSET_S = 6.05          # 雷达 t=0 对应的视频秒数（w18 起点 16:05:49.05，视频起点 16:05:43）
FPS = 15.0               # 视频帧率，用于 frame ↔ time_s 互换
N_OVERLAY = 10           # 一共画多少张叠图（按结构数量均分）
JPEG_QUALITY = 90        # 叠图 JPEG 质量

# ================= 对应关系（人工确认后改这里） =================
# 视频侧结构：track_id 链（ByteTrack 换 ID 时同一结构会有多个号，串起来写）
# 雷达侧：az 近似值（度）+ r（米），来自 data/w18_bridge_full.csv 的统计结果
# note 会原样写进 correspondence.csv 和 report.txt，方便日后回看依据
STRUCTS = [
    dict(name="桥（钢桁架，主桥）", tracks=["1", "52", "58", "72", "76"], radar_az=-43.6,
         radar_r=35.8, note="track 1→52 宽度连续(1329→1405px)，160–180 s 占满画面，同期雷达丢失该簇 → 从桥下穿过"),
    dict(name="高架（下方小框）", tracks=["2"], radar_az=-27.8,
         radar_r=52.5, note="视频 29.6 s 出画，雷达簇 ~80 s 消失，都是先没的那个"),
]


def load_tracks(path):
    """读轨道表，按 track_id 分组并各自按时间排序。

    入参：path —— video_track/out/track.csv（UTF-8，可能带 BOM，所以用 utf-8-sig）
    返回：{track_id: [ {t, x1, y1, x2, y2, conf}, ... ]}
    说明：同一帧同一 track 只会有一行（ByteTrack 已保证），这里不再去重。
    """
    per = defaultdict(list)
    with open(path, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            per[r["track_id"]].append(dict(
                t=float(r["time_s"]), x1=float(r["x1"]), x2=float(r["x2"]),
                y1=float(r["y1"]), y2=float(r["y2"]), conf=float(r["conf"])))
    for v in per.values():
        v.sort(key=lambda d: d["t"])   # 后续取首尾时间、抽帧都依赖有序
    return per


FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",      # 微软雅黑
    r"C:\Windows\Fonts\simhei.ttf",    # 黑体
    r"C:\Windows\Fonts\simsun.ttc",    # 宋体
]


def put_text_cn(img, text, org=(30, 40), size=34, color=(0, 255, 0)):
    """在图上写中文：cv2.putText 只认 ASCII，中文会变成问号，所以改用 PIL。

    入参：img —— BGR 的 numpy 图（原地修改）；text —— 要写的字符串；
          org —— 左上角坐标；size —— 字号（像素）；color —— BGR 颜色。
    fallback：找不到中文字体或没装 Pillow 时，退回 cv2.putText（中文会变 ?）。
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = None
        for p in FONT_CANDIDATES:          # 按顺序找第一个存在的中文字体
            if os.path.exists(p):
                font = ImageFont.truetype(p, size)
                break
        if font is None:
            raise OSError("no CJK font")
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))   # OpenCV BGR → PIL RGB
        ImageDraw.Draw(pil).text((org[0], org[1]), text, font=font,
                                 fill=(color[2], color[1], color[0]))  # 颜色也要倒过来给
        img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)        # 写回原数组，调用方不用接返回值
    except Exception:
        cv2.putText(img, text.encode("ascii", "replace").decode(),
                    org, cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)


def main():
    """跑一遍：读轨道表 → 按 STRUCTS 汇总 → 写三张表 + 叠图 + 拼图 + 报告。

    流程：
      ① 每个结构把它的 track 链拼成一条长轨迹（按时间排序）
      ② 统计时间范围、框中心 u 中位、框宽中位，写 correspondence.csv
      ③ 每个点写一行 per_frame.csv（video_struct 列标明属于哪座结构）
      ④ 按 N_OVERLAY 抽时间点，回原视频取帧、画红框、写中文标签 → overlay/
      ⑤ 从叠图里均匀挑 6 张拼 2×3 → verify_sheet.jpg
      ⑥ 写 report.txt（判据 + 不确定项）
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    per = load_tracks(TRACK_CSV)

    corr_rows = []
    frame_rows = []
    for s in STRUCTS:
        # 结构 = 若干条 track 的时间序列拼起来（ByteTrack 断链时会换 ID）
        pts = [p for tid in s["tracks"] for p in per.get(tid, [])]
        pts.sort(key=lambda d: d["t"])
        if not pts:
            raise SystemExit("找不到 track %s" % s["tracks"])
        ws = [p["x2"] - p["x1"] for p in pts]          # 框宽：判断远近的主要观测量
        us = [(p["x1"] + p["x2"]) / 2 for p in pts]   # 框中心：判断左右
        corr_rows.append([s["name"], ",".join(s["tracks"]), round(pts[0]["t"], 1),
                          round(pts[-1]["t"], 1), round(float(np.median(us))),
                          round(float(np.median(ws))), s["radar_az"], s["radar_r"], s["note"]])
        for p in pts:
            frame_rows.append([int(round(p["t"] * FPS)), round(p["t"], 2), s["name"],
                               p["x1"], p["y1"], p["x2"], p["y2"], p["conf"]])

    # ① 对应表：一个结构一行（evidence 列把判据原文带出去）
    with open(os.path.join(OUT_DIR, "correspondence.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["video_struct", "track_ids", "t_start_s", "t_end_s",
                     "u_median_px", "w_median_px", "radar_az_deg", "radar_range_m", "evidence"])
        wr.writerows(corr_rows)

    # ② 逐帧表：一行一个框，video_struct 标明它属于哪座结构
    with open(os.path.join(OUT_DIR, "per_frame.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "video_struct", "x1", "y1", "x2", "y2", "conf"])
        wr.writerows(frame_rows)

    # ③ 叠图：每个结构按时间均匀取点，回视频抽帧画红框
    cap = cv2.VideoCapture(VIDEO)
    overlay_dir = os.path.join(OUT_DIR, "overlay")
    if os.path.isdir(overlay_dir):              # 先清空，避免上次的旧图混进来
        for f in os.listdir(overlay_dir):
            if f.endswith(".jpg"):
                os.remove(os.path.join(overlay_dir, f))
    os.makedirs(overlay_dir, exist_ok=True)
    n = 0
    for s in STRUCTS:
        pts = sorted([p for tid in s["tracks"] for p in per.get(tid, [])], key=lambda d: d["t"])
        if not pts:
            continue
        # 每个结构分到 N_OVERLAY/结构数 张，步长 = 该结构点数 / 张数
        step = max(1, len(pts) // max(1, N_OVERLAY // len(STRUCTS)))
        for p in pts[::step]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(p["t"] * FPS)))
            ok, im = cap.read()
            if not ok:                          # HEVC 坏帧：跳过这张，不影响其它
                continue
            x1, y1, x2, y2 = [int(v) for v in (p["x1"], p["y1"], p["x2"], p["y2"])]
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 4)   # 红框 = 判定的结构
            put_text_cn(im, "%s  R(az=%.0f, r=%.0f m)  t=%.1fs"
                        % (s["name"], s["radar_az"], s["radar_r"], p["t"]), (30, 30))
            # 路径含中文/长破折号，cv2.imwrite 会静默失败，这里用 imencode + tofile
            ok2, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok2:
                buf.tofile(os.path.join(overlay_dir, "f%06d.jpg" % int(round(p["t"] * FPS))))
            n += 1
    print("写出 %d 行对应、%d 行逐帧、%d 张叠图 → %s" % (len(corr_rows), len(frame_rows), n, OUT_DIR))

    # ④ 验收拼图：从叠图里均匀挑 6 张，拼成 2×3
    files = sorted(f for f in os.listdir(overlay_dir) if f.endswith(".jpg"))
    if files:
        pick = [files[int(i * (len(files) - 1) / 5.0)] for i in range(6)] if len(files) >= 6 else files
        tiles = []
        for fn in pick:
            # 同样避开 imread：中文路径下它返回 None
            im = cv2.imdecode(np.fromfile(os.path.join(overlay_dir, fn), dtype=np.uint8),
                              cv2.IMREAD_COLOR)
            if im is not None:
                tiles.append(cv2.resize(im, (640, 360)))
        while len(tiles) < 6:                   # 不足 6 张用黑块补齐，保证网格尺寸固定
            tiles.append(np.zeros((360, 640, 3), np.uint8))
        sheet = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack(tiles[4:6])])
        ok3, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok3:
            buf.tofile(os.path.join(OUT_DIR, "verify_sheet.jpg"))
        print("验收拼图: %s" % os.path.join(OUT_DIR, "verify_sheet.jpg"))

    # ⑤ 报告：把判据和不确定项一起写下来，避免最后只剩一个结论
    lines = ["雷达 <-> 视频 对应（最终）", "=" * 40,
             "视频轨道: %s" % os.path.basename(TRACK_CSV),
             "雷达候选: %s" % os.path.basename(RADAR_CSV),
             "时间偏移: %.2f s（雷达 t=0 = 视频第 91 帧）" % OFFSET_S, ""]
    for s, row in zip(STRUCTS, corr_rows):
        lines.append("%s  ↔  雷达 az=%.1f° / r=%.1f m" % (s["name"], s["radar_az"], s["radar_r"]))
        lines.append("    视频 track %s，%.1f–%.1f s，u≈%.0f px，框宽中位 %.0f px"
                     % (row[1], row[2], row[3], row[4], row[5]))
        lines.append("    证据: %s" % s["note"])
    lines += ["", "判据说明:",
              "  · 用'消失顺序'和'宽度连续性'，因为雷达 az 全片几乎不变（−43.6°/−27.8°），",
              "    且雷达和相机的安装角未知，'az 大小 ↔ u 大小'这条不可用。",
              "  · 视频侧 1→52 的框宽 1329→1405 px 连续，间隔 1 s（ByteTrack 换 ID），认作同一座桥。",
              "  · 桥在 160–180 s 占满画面，雷达同一时段（150 s 起）丢失该簇，符合'从桥下穿过'。",
              "  · 高架框（track 2）29.6 s 先出画，雷达里先消失的也是 R2（~80 s 后无检测）。",
              "", "不确定项:",
              "  · 高架与桥的上下关系（谁在上面）未用图像语义确认，仅按轨迹连续性判定。",
              "  · 300 s 之后雷达重新看到两个簇（船已过桥），视频已无桥，属正常。"]
    with open(os.path.join(OUT_DIR, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()