# -*- coding: utf-8 -*-
"""X-AnyLabeling 的矩形标注 → YOLO 数据集。

    python object_detection/video_labels.py            # 生成 dataset/ 与 bridge.yaml
    python object_detection/video_labels.py --dry-run  # 只统计，不落盘

输入 / 输出见下面“输入输出”一段；划分方式、标签别名见“可调参数”。
"""
import argparse
import json
import os
import shutil
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VIDEO = os.path.join(_ROOT, "object_detection", "video")

# ================= 输入 / 输出（改这里） =================
FRAMES_DIR = os.path.join(_VIDEO, "frames")          # 抽帧产物 *.jpg
XANY_DIR = os.path.join(_VIDEO, "labels_xany")       # X-AnyLabeling 导出的 *.json
DATASET_DIR = os.path.join(_VIDEO, "dataset")        # 输出：YOLO 数据集

# ================= 可调参数（改这里） =================
VAL_EVERY = 5                # 每 N 张取 1 张做 val（时序分散，避免相邻帧泄漏）
MIN_TRAIN_IMAGES = 20        # 少于该数量给警告
CLASS_NAMES = ["bridge"]     # 类别顺序；下标即 YOLO 的 class id
LABEL_MAP = {                # 标注工具里的标签名 → 类别 id
    "bridge": 0, "Bridge": 0, "桥": 0, "桥梁": 0,
}


def shapes_to_boxes(shapes, w, h):
    """任意 shape → 归一化 xyxy；支持 rectangle / polygon / rotation。"""
    out = []
    for s in shapes:
        name = str(s.get("label", "")).strip()
        if name not in LABEL_MAP:
            continue
        pts = s.get("points") or []
        if len(pts) < 2:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x1, x2 = max(0.0, min(xs)), min(float(w), max(xs))
        y1, y2 = max(0.0, min(ys)), min(float(h), max(ys))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        out.append((LABEL_MAP[name],
                    (x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                    (x2 - x1) / w, (y2 - y1) / h))
    return out


def main():
    """把 X-AnyLabeling 的 JSON 转成 YOLO 数据集：images/labels + train/val 两个清单 + bridge.yaml。

    要点：
      · JSON 可能在 labels_xany/，也可能被工具直接存到 frames/，两处都找
      · 图片按帧号顺序、每 VAL_EVERY 张抽 1 张做 val（不是随机打乱，避免相邻帧泄漏）
      · 找不到对应图片的 JSON 直接跳过并打印，不中断
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=FRAMES_DIR)
    ap.add_argument("--xany", default=XANY_DIR)
    ap.add_argument("--dataset", default=DATASET_DIR)
    ap.add_argument("--val-every", type=int, default=VAL_EVERY)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    # 标注 json 可能在 labels_xany/，也可能被 X-AnyLabeling 直接存到 frames/（默认行为）
    found = {}
    for d in (a.xany, a.frames):
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.lower().endswith(".json"):
                found.setdefault(os.path.splitext(f)[0], os.path.join(d, f))
    jsons = sorted(found.items())
    if not jsons:
        raise SystemExit("没有找到标注 json（labels_xany/ 或 frames/）：%s" % a.xany)

    items = []
    nbox = 0
    empty = []
    for stem, jpath in jsons:
        img = os.path.join(a.frames, stem + ".jpg")
        if not os.path.exists(img):
            print("  跳过（找不到图）:", os.path.basename(jpath))
            continue
        with open(jpath, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        w = float(data.get("imageWidth") or 1920)
        h = float(data.get("imageHeight") or 1080)
        boxes = shapes_to_boxes(data.get("shapes", []), w, h)
        if not boxes:
            empty.append(os.path.basename(jpath))
            continue
        nbox += len(boxes)
        items.append((stem, boxes, img, w, h))

    items.sort(key=lambda x: x[0])
    print("可用标注 %d 张，框 %d 个，无框 %d 张" % (len(items), nbox, len(empty)))
    if len(items) < MIN_TRAIN_IMAGES:
        print("⚠ 样本少于 %d 张，训练会很不稳；建议至少 100–150 张" % MIN_TRAIN_IMAGES)
    if a.dry_run:
        return

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = os.path.join(a.dataset, *sub.split("/"))
        os.makedirs(d, exist_ok=True)

    ntr = nva = 0
    for i, (stem, boxes, img, w, h) in enumerate(items):
        split = "val" if (i % a.val_every == 0 and len(items) >= a.val_every) else "train"
        shutil.copy2(img, os.path.join(a.dataset, "images", split, stem + ".jpg"))
        with open(os.path.join(a.dataset, "labels", split, stem + ".txt"), "w", encoding="utf-8") as f:
            for c, cx, cy, bw, bh in boxes:
                f.write("%d %.6f %.6f %.6f %.6f\n" % (c, cx, cy, bw, bh))
        if split == "val":
            nva += 1
        else:
            ntr += 1

    yaml_path = os.path.join(a.dataset, "bridge.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("path: %s\n" % a.dataset.replace("\\", "/"))
        f.write("train: images/train\nval: images/val\n")
        f.write("names:\n")
        for i, name in enumerate(CLASS_NAMES):
            f.write("  %d: %s\n" % (i, name))
    print("数据集: train %d / val %d" % (ntr, nva))
    print("配置: %s" % yaml_path)
    print("下一步: python object_detection/video_train.py")


if __name__ == "__main__":
    main()