# -*- coding: utf-8 -*-
"""从 w18 对应的视频段抽帧，供人工标注 / YOLO 训练。

    python object_detection/video_frames.py                # 每 1 s 一帧
    python object_detection/video_frames.py --every 0.5    # 每 0.5 s 一帧（约 610 张）
    python object_detection/video_frames.py --list         # 只打印视频信息

约定：
    · 文件名 f{帧号:06d}_t{秒:07.2f}.jpg，帧号与 time_s 一一对应，后面所有脚本都按它配对
    · 同时写 frames/index.csv（frame,time_s,path），标注工具里丢帧也能对回来
    · 顺序解码（每 N 帧取 1 帧），不做随机 seek，1080p 全片约 1–2 分钟

时间基准：视频段 4 = 2023-12-06 16:05:43（本地），w18 起点 16:05:49.05，
所以雷达 time_s=0 对应视频第 91 帧（见 bridge_match.py 的 OFFSET_S）。
"""
import argparse
import csv
import os
import sys

import cv2

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ================= 输入 / 输出（改这里） =================
INPUT_VIDEO = os.path.join(
    _ROOT, "raw_data", "videoi",
    "K21407651_1_20231206T160543Z_20231206T161052Z.mp4")
OUTPUT_DIR = os.path.join(_ROOT, "object_detection", "video", "frames")

# ================= 可调参数（改这里） =================
EVERY_S = 1.0          # 采样间隔（秒）；0.5 = 610 张
START_S = 0.0          # 起始秒（视频时间轴）
END_S = None           # 结束秒；None = 到片尾
JPEG_QUALITY = 90      # 抽帧质量，标注够用即可


def main():
    """视频抽帧：每 EVERY_S 秒存一张 JPEG，并写 index.csv 记录帧号/时间/文件名。

    用 grab() + retrieve() 而不是 read()：grab 只解复用不解码，
    跳过的帧不花解码时间，长视频能快不少。
    """
    ap = argparse.ArgumentParser(description="视频抽帧")
    ap.add_argument("-v", "--video", default=INPUT_VIDEO)
    ap.add_argument("-o", "--out", default=OUTPUT_DIR)
    ap.add_argument("--every", type=float, default=EVERY_S, help="采样间隔（秒）")
    ap.add_argument("--start", type=float, default=START_S, help="起始秒（视频时间轴）")
    ap.add_argument("--end", type=float, default=END_S, help="结束秒，默认到片尾")
    ap.add_argument("--quality", type=int, default=JPEG_QUALITY)
    ap.add_argument("--list", action="store_true", help="只打印视频信息")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit("打不开视频: %s" % a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = n / fps
    print("视频: %s" % os.path.basename(a.video))
    print("  %dx%d  %.1f fps  %d 帧  %.1f s" % (w, h, fps, n, dur))
    if a.list:
        return

    step = max(1, int(round(a.every * fps)))       # 间隔多少帧取一张
    end = dur if a.end is None else min(a.end, dur)
    first = max(0, int(round(a.start * fps)))      # 起始帧号
    last = min(n - 1, int(round(end * fps)))       # 结束帧号（含）

    os.makedirs(a.out, exist_ok=True)
    rows = []
    idx = 0
    saved = 0
    while idx <= last:
        ok = cap.grab()
        if not ok:
            break
        if idx >= first and idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            t = idx / fps
            name = "f%06d_t%07.2f.jpg" % (idx, t)
            path = os.path.join(a.out, name)
            # 项目路径含中文/长破折号，cv2.imwrite 在 Windows 上会静默失败，改用 imencode + tofile
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            if ok:
                buf.tofile(path)
            rows.append((idx, round(t, 3), name))
            saved += 1
            if saved % 50 == 0:
                print("  已抽 %d 帧（到 %.0f s）" % (saved, t))
        idx += 1

    with open(os.path.join(a.out, "index.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "path"])
        wr.writerows(rows)
    print("完成: %d 帧 → %s" % (saved, a.out))
    print("下一步: 用 X-AnyLabeling 画 rectangle（标签名 bridge），导出到 object_detection/video/labels_xany/")


if __name__ == "__main__":
    main()