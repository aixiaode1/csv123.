# 视频桥梁检测（YOLOv11 + ByteTrack）

从行车视频里检测桥梁并追踪，输出逐帧框表，供后续和雷达点云做时空对齐。

目标视频：`K21407651_1_20231206T160543Z_20231206T161052Z.mp4`
1920×1080 / 15 fps / 4,642 帧 / 309.5 s / 起录 2023-12-06 16:05:43

---

## 一、在 4070 机器上安装

```powershell
cd "E:\pycharm project\yolo识别"
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

验证显卡可用：

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

应当打印 `True` 和 `NVIDIA GeForce RTX 4070`。

---

## 二、跑之前先改 `config.py`

只有一处要改：`VIDEO` 指向视频文件的实际路径。其余参数按需调。

若视频不在这台机器上，**在放视频的机器上先跑第 1 步抽帧**，再把 `frames/` 整个目录拷过来。

---

## 三、四步流程

> **参数约定**：所有脚本（`1_extract_frames.py` ~ `5_detect.py`）最前面都有两块：
> 「输入 / 输出路径」和「可调节参数」，默认取 `config.py`。要给某一步换路径/参数，
> 直接改它顶部几行；运行时也可以用 `--out-dir` / `--out` / `--source` / `--data` / `--conf` 等覆盖。

### ① 抽帧

```powershell
python 1_extract_frames.py
```

默认每 10 帧抽一张，全片约 465 张，落在 `frames/`。

只想抽桥出现的那一段：

```powershell
python 1_extract_frames.py --start 1200 --end 3000 --every 5
```

同时生成 `frames/frames_index.csv`：帧号、秒数、**墙钟时间**、文件名。

> 墙钟时间是关键：雷达 CSV 里的 `timestamp` 是 epoch 秒，两者能直接对上
> （雷达比视频晚 6.0 s 起录）。

### ② 标注

用 **X-AnyLabeling** 打开 `frames/`，画矩形框，类别名填 `bridge`。

标注规范（重要）：

| 情况 | 怎么标 |
|---|---|
| 桥完整在画面内 | 紧贴桥体外沿（桥面+桥墩+栏杆） |
| 桥被画面边缘裁掉 | 标到画面边界，截断即可 |
| 桥占满整幅画面、看不到边界 | **这帧整帧排除**，写进 `labels_raw/_skip.txt`（一行一个文件名），既不训练也不当负样本 |
| 画面里没有桥 | 不画框，留空即可（自动当负样本） |

标完把 json 放进 `labels_raw/`，文件名必须和图片同名（`f_000120.jpg` → `f_000120.json`）。

> 支持点、矩形、多边形：脚本统一取外接矩形。画歪了不要紧，取的是 bbox。

### ③ 组数据集

```powershell
python 2_make_dataset.py
```

生成 `dataset/`（`images/train|val`、`labels/train|val`、`data.yaml`）。

正负样本**各自按时间切最后 20% 做验证集**，避免相邻帧泄漏导致指标虚高。

### ④ 训练

```powershell
python 3_train.py
```

默认 `yolo11s.pt` / 640 / batch 16 / 100 轮 / 早停 30。4070 12 GB 下约 15~25 分钟。

显存紧张：

```powershell
python 3_train.py --model yolo11n.pt --batch 8
```

权重落在 `C:\yolo_runs\train\weights\`，同时拷一份 `runs/best.pt`。

### ⑤ 推理 + 追踪

```powershell
python 4_track.py
```

产出：

- `runs/track_track.mp4` —— 带框和 track_id 的视频
- `runs/track_track.csv` —— 逐帧逐目标

CSV 列：

```
frame, time_s, wallclock, track_id, label, conf, x1, y1, x2, y2
```

`wallclock` 与雷达 CSV 的 `timestamp` 同一套时间，后续融合直接按它对齐。

只出表不出视频：

```powershell
python 4_track.py --no-video
```

---

## 四、目录结构

```
yolo识别/
├── config.py             ← 全局默认路径和参数
├── 1_extract_frames.py   ① 抽帧        （顶部：INPUT_VIDEO / FRAMES_DIR）
├── 2_make_dataset.py     ② 标注 → YOLO （顶部：INPUT_FRAMES / INPUT_LABELS / OUTPUT_DATASET）
├── 3_train.py            ③ 训练        （顶部：INPUT_DATA / INPUT_MODEL / OUTPUT_RUNS / OUTPUT_BEST）
├── 4_track.py            ④ 推理 + 追踪 （顶部：INPUT_WEIGHTS / INPUT_SOURCE / OUTPUT_DIR）
├── 5_detect.py           ⑤ 检测入口    （顶部：INPUT_VIDEO / INPUT_WEIGHTS / OUTPUT_DIR）
├── requirements.txt
├── frames/               帧图片 + frames_index.csv
├── labels_raw/           X-AnyLabeling 的 json（+ _skip.txt）
├── dataset_all/          所有数据集
│   ├── dataset/          ① 自动生成（旧视频 46 张）
│   ├── dataset_mix/      旧 + 新视频混合（110 train / 29 val）
│   └── _dataset_v2/      对照实验（36 / 10）
├── newvideo/             新视频的帧 + 标注（labels_json 可用 X-AnyLabeling 改）
└── runs/                 best.pt、追踪视频、CSV
```

---

## 五、已知坑

| 现象 | 原因 / 处理 |
|---|---|
| 图片没写出来 | 本目录含中文，`cv2.imwrite` 会静默失败 → 脚本内部已改用 `imencode + tofile` |
| 视频没生成 | `cv2.VideoWriter` 同样不支持中文路径 → 先写 `C:\yolo_runs`，跑完自动拷回 `runs/` |
| 训练报 `CUDA out of memory` | `--batch 8` 或 `--imgsz 512` |
| 验证 mAP 异常高 | 桥是静态目标，相邻帧几乎一样；本脚本已按时间切分缓解，但别指望 mAP 有多可信，最终看视频里的实际表现 |
| 一张有框的图都没有 | `labels_raw/` 里 json 没放对，或文件名不匹配 |
| 桥在画面里太大、框超出画面 | 正常，YOLO 允许框被边界截断 |

---

## 六、和雷达对齐时要用到的信息（下一步）

```
视频时间轴：用 PTS（5_detect.py 输出的 time_s / wallclock 就是 PTS），不要用 帧号/15
  —— 该文件有 5 处 PTS 跳变、累计约 15.5 s，按帧号算会越算越偏
雷达 timestamp 是 epoch（UTC），+8 h 即北京时间
雷达起录 16:05:49.05，比视频晚 6.0 s
```

后续需要相机内参 + 雷达→相机外参，才能把点云投到画面上验证"一一对应"。

---

## 七、检测入口：`5_detect.py`（任意视频）

前四步跑完、`runs/best.pt` 就绪后，换任意视频都用这一个入口。
**输入/输出路径就在文件最前面**（`5_detect.py` 第 40 行左右）：

```python
INPUT_VIDEO = r"E:\xxx\video.mp4"      # 输入视频
OUTPUT_DIR  = r"E:\xxx\out"            # 输出目录（自动创建）
OUTPUT_NAME = ""                       # 输出文件名前缀，空=用视频文件名
```

改完直接跑（不带参数也行）：

```powershell
# ① 体检：每 30 帧抽一帧，报告检出率和每 30 秒的覆盖情况（不出大视频）
python 5_detect.py --check

# ② 正式跑：带框视频 + 逐帧 CSV
python 5_detect.py --start-time "2023-12-06 16:05:43"
```

不想改文件时，命令行可覆盖：`--source`、`--out-dir`。

- 输出：`runs/detect_<名字>.mp4`、`runs/detect_<名字>.csv`；
  体检输出 `runs/check_<名字>.csv` + `runs/check_<名字>/*.jpg` 抽样截图。
- 时间基准用视频 PTS（`CAP_PROP_POS_MSEC`），不是帧号/fps，能扛时间戳跳变。
- `--start-time` 是"视频第 0 帧的墙钟时间"；不传则 `wallclock` 列留空（对雷达时必须传）。
- `--check` 结论：**≥70%** 基本可直接用；**30–70%** 补标 50–150 帧微调；**<30%** 按新场景重新标注训练。
- 其它常用参数：`--conf 0.3`、`--max-frames 500`（试跑）、`--no-video`、`--imgsz 960`。

> 权重默认 `runs/best.pt`（`config.WEIGHTS`）。模型是单场景微调（46 张、一座桥），
> 换桥/换路线先跑 `--check`，别直接拿 mAP 当泛化能力。

---

## 八、新视频适配：K...153751Z（石拱桥）

这条视频里是石拱桥，旧模型（只在钢桁架桥那 46 张上训过）几乎认不出：
10380 帧只有 60 个框，基本集中在 552 s 那 1 秒。

处理流程：

| 步骤 | 产物 |
|---|---|
| 抽帧 | `newvideo/frames/`（93 张：66 张桥可见 + 27 张无桥负样本） |
| 标注 | `newvideo/labels_json/`（X-AnyLabeling 可直接打开改；关键帧手标 + 中间帧线性插值） |
| 混合数据集 | `dataset_all/dataset_mix/`（旧 46 + 新 93 → 110 train / 29 val，117 个框） |
| 训练 | `C:\yolo_runs\mix`（150 轮，mAP50 0.938 / mAP50-95 0.598） |
| 权重 | `runs/best.pt`（旧的备份为 `runs/best_oldvideo.pt`） |

效果（每 30 帧抽 1 帧统计）：

- 旧视频：**124/152 帧检出（81.6%）**
- 新视频：98/346 帧（28.3%，因为全片大部分时间画面里没有桥）；
  桥进入视野后 **420–570 s 段 100% 检出**，570–600 s 33%，330–420 s 20–60%。

全片输出：`running/detect_K...mp4` / `.csv`（3010 个框、2880 帧有框、18 条轨迹）。

> 新视频的标签是“关键帧粗标 + 插值”，定位精度一般；要更准就用 X-AnyLabeling
> 打开 `newvideo/labels_json` 修一遍，再跑 `newvideo/build_labels.py` 重建 dataset_mix、`3_train.py` 重训。
