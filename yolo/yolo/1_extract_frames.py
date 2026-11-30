# -*- coding: utf-8 -*-
"""① 抽帧：视频 → frames/ + frames_index.csv

    python 1_extract_frames.py                    # 默认每 10 帧一张
    python 1_extract_frames.py --every 5          # 更密
    python 1_extract_frames.py --start 1200 --end 3000   # 只抽某一段（桥出现的那段）

输出：
    frames/f_000000.jpg ...    帧图片，文件名 = 原始帧号
    frames/frames_index.csv    帧号、时间、墙钟时间、图片路径

输入/输出路径：见文件顶部 INPUT_VIDEO / FRAMES_DIR（默认取 config.py，可单独覆盖）。
"""
import argparse
import csv
import os

import cv2
import numpy as np

import config as C

# ================= 输入 / 输出路径（先改这里） =================
# 默认取 config.py；要单独给本脚本换路径，直接把等号右边改成字符串，例如：
#   INPUT_VIDEO = r"E:\new\video.mp4"
INPUT_VIDEO = C.VIDEO              # 输入：视频
FRAMES_DIR = C.FRAMES_DIR          # 输出：帧图片 + frames_index.csv

# ================= 可调节参数（按需改） =================
EVERY = C.EXTRACT_EVERY
START = C.EXTRACT_START
END = C.EXTRACT_END
QUALITY = C.JPEG_QUALITY


def imwrite_unicode(path, img, quality=92):
    """cv2.imwrite 在中文/特殊字符路径下会静默失败，改走 imencode + tofile。"""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError("JPEG 编码失败: %s" % path)
    buf.tofile(path)


def wallclock(sec, start_str):
    """第 sec 秒对应的墙钟时间字符串。"""
    import datetime
    fmt = "%Y-%m-%d %H:%M:%S"
    t0 = datetime.datetime.strptime(start_str, fmt)
    return (t0 + datetime.timedelta(seconds=float(sec))).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def main():
    ap = argparse.ArgumentParser(description="从视频抽帧")
    ap.add_argument("--video", default=INPUT_VIDEO)
    ap.add_argument("--out-dir", default=FRAMES_DIR, help="输出目录，默认 frames/")
    ap.add_argument("--every", type=int, default=EVERY, help="每 N 帧抽一张，默认 %d" % EVERY)
    ap.add_argument("--start", type=int, default=START, help="起始帧，默认 %d" % START)
    ap.add_argument("--end", type=int, default=END, help="结束帧（不含），0=到片尾")
    ap.add_argument("--quality", type=int, default=QUALITY)
    a = ap.parse_args()

    if not os.path.isfile(a.video):
        raise SystemExit("找不到视频: %s" % a.video)
    C.ensure_dirs()
    os.makedirs(a.out_dir, exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit("打不开视频: %s" % a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    end = a.end if a.end > 0 else total
    end = min(end, total)

    print("视频 %dx%d  %.2f fps  %d 帧  %.1f s" % (w, h, fps, total, total / fps))
    print("抽帧: 第 %d~%d 帧，每 %d 帧一张 → 约 %d 张"
          % (a.start, end, a.every, (end - a.start + a.every - 1) // a.every))

    rows = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    idx = a.start
    n = 0
    while idx < end:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - a.start) % a.every == 0:
            name = "f_%06d.jpg" % idx
            path = os.path.join(a.out_dir, name)
            imwrite_unicode(path, frame, a.quality)
            sec = idx / fps
            rows.append([idx, "%.3f" % sec, wallclock(sec, C.VIDEO_START), name])
            n += 1
            if n % 50 == 0:
                print("  已抽 %d 张（当前帧 %d）" % (n, idx))
        idx += 1
    cap.release()

    csv_path = os.path.join(a.out_dir, "frames_index.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "time_s", "wallclock", "image"])
        wr.writerows(rows)
    print("\n完成：%d 张 → %s" % (len(rows), a.out_dir))
    print("索引：%s" % csv_path)
    print("\n下一步：用 X-AnyLabeling 打开 %s 画框（只画画面里可见的桥），"
          "存成同名的 .json 放进 labels_raw/" % a.out_dir)


if __name__ == "__main__":
    main()