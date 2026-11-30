# -*- coding: utf-8 -*-
"""② 标注 → YOLO 数据集

    python 2_make_dataset.py

先做这一步：用 X-AnyLabeling 打开 frames/，给画面里的桥画矩形框，
导出 labelme 格式 json，放进 labels_raw/（文件名必须和图片同名，如 f_000120.json）。

输出：
    dataset/images/train|val/*.jpg
    dataset/labels/train|val/*.txt      YOLO 格式：class cx cy w h（归一化）
    dataset/data.yaml

输入/输出路径：见文件顶部 INPUT_FRAMES / INPUT_LABELS / OUTPUT_DATASET（默认取 config.py）。
"""
import argparse
import csv
import glob
import json
import os
import shutil

import cv2
import numpy as np

import config as C

# ================= 输入 / 输出路径（先改这里） =================
# 默认取 config.py；要单独给本脚本换路径，直接把等号右边改成字符串，例如：
#   INPUT_FRAMES = r"E:\new\frames"
INPUT_FRAMES = C.FRAMES_DIR        # 输入：帧图片（含 frames_index.csv）
INPUT_LABELS = C.LABEL_DIR         # 输入：X-AnyLabeling 导出的 json
OUTPUT_DATASET = C.DATASET_DIR     # 输出：YOLO 数据集（images/ labels/ data.yaml）

# ================= 可调节参数（按需改） =================
VAL_RATIO = C.VAL_RATIO
MIN_BOX_PX = 4          # 框宽或高小于这个像素直接丢弃（误点）
IGNORE_UNLABELED = False  # True = 没 json 的图直接跳过；False = 当负样本
MIN_AREA_RATIO = 0.002    # 框面积小于整图 0.2% 也丢弃（碎框）


def load_shapes(json_path):
    """读 labelme/xany json，返回 [(x1,y1,x2,y2), ...] 像素坐标。"""
    with open(json_path, encoding="utf-8-sig") as fh:   # 兼容带 BOM 的 json
        ann = json.load(fh)
    boxes = []
    for s in ann.get("shapes", []):
        pts = np.array(s.get("points", []), dtype=np.float64)
        if pts.ndim != 2 or len(pts) < 2:
            continue
        x1, y1 = pts[:, 0].min(), pts[:, 1].min()
        x2, y2 = pts[:, 0].max(), pts[:, 1].max()
        boxes.append((x1, y1, x2, y2))
    return boxes


def to_yolo(boxes, w, h):
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1 = max(0.0, min(x1, w - 1)); x2 = max(0.0, min(x2, w - 1))
        y1 = max(0.0, min(y1, h - 1)); y2 = max(0.0, min(y2, h - 1))
        bw, bh = x2 - x1, y2 - y1
        if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
            continue
        if bw * bh < MIN_AREA_RATIO * w * h:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        lines.append("0 %.6f %.6f %.6f %.6f" % (cx, cy, bw / w, bh / h))
    return lines


def read_index(frames_dir):
    p = os.path.join(frames_dir, "frames_index.csv")
    if not os.path.isfile(p):
        return {}
    out = {}
    with open(p, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            out[r["image"]] = r
    return out


def main():
    ap = argparse.ArgumentParser(description="标注转 YOLO 数据集")
    ap.add_argument("--frames", default=INPUT_FRAMES, help="输入：帧目录")
    ap.add_argument("--labels", default=INPUT_LABELS, help="输入：json 目录")
    ap.add_argument("--out", "--out-dir", dest="out", default=OUTPUT_DATASET,
                    help="输出：数据集目录")
    ap.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    ap.add_argument("--ignore-unlabeled", action="store_true", default=IGNORE_UNLABELED,
                    help="没 json 的图跳过（默认当负样本）")
    a = ap.parse_args()

    imgs = sorted(glob.glob(os.path.join(a.frames, "*.jpg")))
    if not imgs:
        raise SystemExit("frames/ 里没有 jpg，先跑 1_extract_frames.py")
    index = read_index(a.frames)

    # labels_raw/_skip.txt：一行一个图片名，这些帧整帧排除（既不训练也不当负样本）
    skip_file = os.path.join(a.labels, "_skip.txt")
    skip_names = set()
    if os.path.isfile(skip_file):
        with open(skip_file, encoding="utf-8-sig") as fh:
            skip_names = set(ln.strip() for ln in fh if ln.strip())

    pos, neg, skipped, empty_json = [], [], [], 0
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        if os.path.basename(p) in skip_names or stem in skip_names:
            skipped.append(p)
            continue
        js = os.path.join(a.labels, stem + ".json")
        if not os.path.isfile(js):
            if a.ignore_unlabeled:
                skipped.append(p)
                continue
            neg.append(p)
            continue
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            skipped.append(p)
            continue
        h, w = im.shape[:2]
        lines = to_yolo(load_shapes(js), w, h)
        if lines:
            pos.append((p, lines))
        else:
            neg.append(p)
            empty_json += 1

    if not pos:
        raise SystemExit("一张有框的图都没有 —— labels_raw/ 里是不是还没放 json？")

    def frame_no(p):
        try:
            return int(os.path.splitext(os.path.basename(p))[0].split("_")[1])
        except Exception:
            return 0

    # 正负样本各自按时间切：后 20% 做 val，避免"同一时刻的相邻帧"同时进训练和验证
    pos.sort(key=lambda t: frame_no(t[0]))
    neg.sort(key=frame_no)
    n_pv = max(1, int(round(len(pos) * a.val_ratio)))
    n_nv = max(1, int(round(len(neg) * a.val_ratio))) if neg else 0
    split = {"train": [], "val": []}
    split["val"] += pos[-n_pv:]
    split["train"] += pos[:-n_pv]
    if neg:
        split["val"] += [(p, []) for p in neg[-n_nv:]]
        split["train"] += [(p, []) for p in neg[:-n_nv]]

    for sub in ("train", "val"):
        for d in ("images", "labels"):
            os.makedirs(os.path.join(a.out, d, sub), exist_ok=True)
    for sub, items in split.items():
        for p, lines in items:
            name = os.path.basename(p)
            shutil.copy2(p, os.path.join(a.out, "images", sub, name))
            with open(os.path.join(a.out, "labels", sub,
                                   os.path.splitext(name)[0] + ".txt"), "w") as fh:
                fh.write("\n".join(lines) + ("\n" if lines else ""))

    yaml_path = os.path.join(a.out, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as fh:
        fh.write("path: %s\n" % a.out.replace("\\", "/"))
        fh.write("train: images/train\n")
        fh.write("val: images/val\n")
        fh.write("names:\n")
        for i, n in enumerate(C.CLASS_NAMES):
            fh.write("  %d: %s\n" % (i, n))

    print("有框 %d 张，无框 %d 张（其中空 json %d），跳过 %d"
          % (len(pos), len(neg), empty_json, len(skipped)))
    print("划分 train %d / val %d" % (len(split["train"]), len(split["val"])))
    print("data.yaml → %s" % yaml_path)
    if empty_json:
        print("\n[!] 有 %d 个 json 是空的 —— 确认是「确实没桥」还是「忘了画」。" % empty_json)


if __name__ == "__main__":
    main()