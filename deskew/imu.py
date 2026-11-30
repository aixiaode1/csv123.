#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【deskew】IMU 预积分点云去畸变（运动补偿）。

问题在哪：
    Livox Mid-360L 是逐点扫描的：一帧 100 ms 内扫完一遍 360°×59°（非重复
    花瓣轨迹），帧内每个点的时间从 0 走到 100 ms。船在摇，所以帧内首尾的点是
    在两个不同姿态下测出来的（0.2°/窗 的船摇，100 ms 内在 70 m 处就是
    ≈0.9 m 的位置差）。把一帧的点直接叠加 = 混用不同时刻的传感器坐标系，
    点云拖影、扭曲——这就是运动畸变（类似相机的果冻效应）。

做了什么（Forster 式 IMU 预积分，只在 IMU 自己的 200 Hz 网格上积一次）：
    1. 把点流切成补偿窗（默认 = 框架周期 0.1 s = Mid-360L 一帧），每窗取一个
       参考时刻 t_ref（默认窗起始）；
    2. 用陀螺把「窗起始 → 窗内每个 IMU 时刻」的相对旋转 ΔR 积成四元数链
       （这就是预积分：只积两时刻之间的增量，不绑全局位姿）；
    3. 逐点查表：点时刻 t_k 落在哪两个 IMU 样本之间 → 插值出 ΔR(t_ref→t_k)；
    4. p' = ΔR·p_k，把点搬到 t_ref 那一刻的传感器系（--trans 再叠加
       ∫∫(ΔR·a − g)dt 的平移项）→ 整窗点云「好像同一瞬间扫出来的」。

坐标系与约定（读代码前先看这一段）：
    · 所有坐标都在**传感器本体坐标系**（body frame，下称「体系」）下：x 朝雷达
      正前、y 朝左、z 朝上（右手系）。CSV 里的 azimuth = atan2(y, x)、
      elevation = atan2(z, √(x²+y²)) 正是这套定义的极坐标写法
    · 四元数按 Hamilton 约定写成 (w, x, y, z)；q_rot(q, v) 是**主动旋转**
      q·v·q⁻¹，作用是把 v 从「t 时刻的体系」搬到「t_lo 时刻的体系」
    · ΔR 是两时刻之间的**相对旋转**（窗起始系 ← t 时刻系），不是全局姿态；
      所以整条链从单位四元数 (1,0,0,0) 出发，与 IMU 的绝对 yaw/roll/pitch 无关
    · 外参（IMU ↔ 激光头）取单位阵：Mid-360L 内置 IMU 出厂已标定、同壳体；
      平移项也不含杆臂项 ω×r（把两个传感器当成几乎共点）
    · 时间：两流同为 epoch 秒、同一时基；补偿窗默认 0.1 s，但窗格原点不是
      按整 0.1 s 对齐，而是取「保留段第一个点」的时刻（t_keep0），逐窗顺延

数据流（每一步落到磁盘上的东西）：
    radar.csv ─┐
               ├─→ convert() ─→ <名>_radar_deskew.csv（15 列点）
    imu.csv  ──┘       └────→ <名>_radar_deskew_windows.csv（7 列逐窗统计）
    两份输出的表头分别是下面的 FIELDS / WIN_FIELDS 常量，列顺序不可随意改
    （_read_xyz 与后续画图脚本都按下标取值）。

输入：LIDAR\\<名>_radar.csv + IMU\\<名>_imu.csv（同名自动配对；两流来自同一
      台 Livox Mid-360L、同一时基，时间同为 epoch 秒；文件名沿用 *_radar.csv）
输出：deskew\\data\\<名>_radar_deskew.csv
          15 列与输入一致；x/y/z 为补偿后坐标，range/azimuth/elevation 按
          新 x/y/z 重算（保持自洽），timestamp = 窗口参考时刻（整窗同一时刻）
      deskew\\data\\<名>_radar_deskew_windows.csv
          逐窗统计（旋转角、点位移），画对比图 / 分析用

用法（优先级：命令行参数 > 文件顶部「输入输出入口」常量 > 自动配对）：
    方式一【手动入口】：改本文件顶部 DEFAULT_INPUT / DEFAULT_IMU / DEFAULT_OUTPUT
        三个常量后直接运行（PyCharm 右键 Run 走的就是这条路；留空 "" 走自动规则）。
        DEFAULT_OUTPUT 可以填完整 CSV 路径，也可以只填目录（自动补文件名）。
    方式二【命令行】：
        python "deskew\\imu.py"                                     # 常量留空时自动配对最新一对
        python "deskew\\imu.py" -i "LIDAR\\6666_radar.csv" --start 20 --duration 15
        python "deskew\\imu.py" -i "LIDAR\\99999_radar.csv" --ref mid    # 参考时刻=窗中点
        python "deskew\\imu.py" -i "LIDAR\\6666_radar.csv" --trans       # 追加平移补偿
        python "deskew\\imu.py" --selftest                             # 合成数据回归测试

假设与限制：
    · 激光与 IMU 同壳体：Mid-360L 内置 IMU 与激光头出厂已标定（外参 ≈ 单位阵），
      两流同一时基（同一 lvx / rosbag），时间同为 epoch 秒
    · 点时间：export_radar.py 现在按包头 64 位纳秒时钟**逐点**写时间戳
      （同一包 96 点按 5 µs 等分，pcap 抖动已消除），所以 t_k 是真实逐点时刻，
      不再需要"行序近似"。旧 CSV（整包共用一个时间戳）仍兼容，误差 ≤ 一包
      480 µs，0.1 s 窗下可忽略
    · 平移项速度初值取 0、重力取窗内均值 → 匀速/匀加速平移补不了（没有速度
      观测，IMU-only 的本质限制），能补的是波浪类振荡平移
    · 陀螺偏置不建模；Mid-360L 内置 IMU 零偏约 0.004 rad/s（≈0.23°/s），
      实测确需扣除时用 --gyro-bias
    · yaw 无磁力计不影响：旋转预积分只需要陀螺
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
import os
import sys
import tempfile
import time

# ================= 输入输出入口（手动改这里） =================
# 处理哪份数据、结果放哪，直接改下面三个常量（留空 "" 走自动规则）。
# 优先级：命令行 -i / --imu / -o > 这三个常量 > 自动配对。
DEFAULT_INPUT = r"E:\pycharm project\pacp——csv\raw_data\LIDAR\6666_radar.csv"    # 输入·雷达点云 CSV。例：r"E:\pycharm project\pacp——csv\LIDAR\6666_radar.csv"
DEFAULT_IMU = r"E:\pycharm project\pacp——csv\raw_data\IMU\6666_imu.csv"      # 输入·IMU CSV。留空 = 按输入名配对 IMU\<名>_imu.csv
DEFAULT_OUTPUT = r"E:\pycharm project\pacp——csv\deskew\data"   # 输出·可以是完整 CSV 路径，也可以只填
                       # 目录（自动补 <名>_radar_deskew.csv）。留空 = deskew\data\
                       # （逐窗统计自动写成同名的 _windows.csv）

# ---------------- 派生路径（一般不用动） ----------------
_HERE = os.path.dirname(os.path.abspath(__file__))   # 本脚本所在目录：...\deskew
PROJECT_ROOT = os.path.dirname(_HERE)                # 工程根目录：...\pacp——csv
LIDAR_DIR = os.path.join(PROJECT_ROOT, "raw_data", "LIDAR")   # 雷达 CSV 目录（自动配对时扫这里）
IMU_DIR = os.path.join(PROJECT_ROOT, "raw_data", "IMU")       # IMU CSV 目录（同名 <名>_imu.csv）
OUTPUT_DIR = os.path.join(_HERE, "data")     # 输出：*_radar_deskew.csv 等
                                             # （deskew\data\，不存在会自动创建）

# Windows 控制台默认 GBK，末尾打印 ✅ 会抛 UnicodeEncodeError；这里改成 UTF-8 + 替换
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ============ 设备规格（Livox Mid-360L，改这里即可） ============
SENSOR = "Livox Mid-360L"   # 打印/日志用的设备名（内置 IMU + 非重复花瓣扫描）
FRAME_S = 0.1            # 帧周期（秒）：10 Hz 模式；开 20 Hz 模式时改 0.05
IMU_HZ = 200             # 内置 IMU 采样率（Hz）
POINT_RATE = 200000      # 点频（点/秒）出厂规格；转 CSV 后实测约 5 万/秒
MAX_RANGE = 70.0         # 最大量程（米）：40 m@10% 反射率，极限 70 m
FOV_V = (-7.0, 52.0)     # 垂直视场（度）；水平 360°
WINDOW_S = FRAME_S       # 去畸变窗 = 一帧：一帧内的点才算「同时刻」（--window 的默认值）

# 输入/输出 CSV 的列定义：顺序即列序，下游脚本按下标取值，不要重排
FIELDS = ["timestamp", "range", "doppler", "azimuth", "elevation", "power",
          "x", "y", "z", "comp_height", "comp_velocity", "u", "v",
          "label", "instance"]        # 雷达点云 15 列（与 export_radar.py 一致）
WIN_FIELDS = ["window", "t_start", "t_ref", "points", "rot_deg",
              "disp_mean_m", "disp_max_m"]   # 逐窗统计 7 列：窗号/窗起/参考时刻/点数/旋转角/位移均值/位移最大

HIST_BIN = 0.005          # 点位移直方图粒度：5 mm
HIST_N = 1000             # 覆盖到 5 m

# ================= 四元数工具（纯标准库，Hamilton 约定） =================
# 统一约定：q = (w, x, y, z)，w 为实部，单位四元数 ↔ 一个旋转矩阵；
# q 与 −q 表示同一个旋转（双覆盖）。全部用 float 元组，无第三方依赖。


def q_mul(a, b):
    """四元数乘法（Hamilton 积）a ⊗ b，表示旋转的复合。

    参数：a, b —— (w, x, y, z) 四元数，不要求已归一化
    返回：(w, x, y, z)，对应「先施加 b、再施加 a」的旋转
    数学：标量部 aw·bw − a_v·b_v；向量部 aw·b_v + bw·a_v + a_v×b_v。
          预积分递推正是靠它把增量 q_exp(ω·dt) **右乘**到链上——右乘 =
          在「当前体系」里叠加小旋转（body-frame 递推），所以不需要任何
          全局姿态，也就不用管 IMU 的绝对朝向。
    """
    # 展开成 4×4 反对称形式，逐项手写（比 numpy 快，且避免依赖）
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def q_conj(q):
    """四元数共轭：向量部取反。

    参数：q —— (w, x, y, z)
    返回：(w, −x, −y, −z)
    数学：单位四元数下 q* = q⁻¹，对应旋转矩阵的转置 R(q*) = R(q)ᵀ，
          即「反向旋转」。去畸变里 qc = q_conj(q_ref) 就是用来把已经搬到
          t_ref 系的点再转回窗起始系（ref=start 时 q_ref 退化为单位四元数，
          qc 也就等于单位四元数，这一步相当于空转）。
    """
    return (q[0], -q[1], -q[2], -q[3])


def q_norm(q):
    """四元数归一化（投影回单位球面）。

    参数：q —— (w, x, y, z)，任意模长
    返回：模长为 1 的 (w, x, y, z)；模长 < 1e-12（数值退化）时返回单位四元数
    数学：q / ‖q‖。四元数只有单位化后才表示纯旋转，长链连乘后累积的缩放
          误差靠它清掉；退化保护是为了不让 0/0 变成 NaN 污染整窗点云。
    """
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def q_exp(rx, ry, rz):
    """旋转向量（rad）→ 单位四元数，即指数映射 exp: so(3) → SO(3)。

    参数：rx, ry, rz —— 旋转向量（轴 × 角）的三个分量，单位 rad；
                       实际调用时传入的就是 ω·dt（角速度 × 采样间隔）
    返回：(w, x, y, z) 单位四元数
    数学：θ = ‖r‖，q = (cos(θ/2), sin(θ/2)·r/θ)；θ → 0 时取一阶近似
          (1, r/2)，避免 sin(θ/2)/θ 在 0 附近除零丢精度。预积分每个 IMU
          区间用它把「角速度 × dt」这个小转动变成四元数增量。
    """
    th = math.sqrt(rx * rx + ry * ry + rz * rz)
    if th < 1e-12:
        # 小角度近似：q ≈ (1, r/2)，误差 O(θ²)
        return (1.0, 0.5 * rx, 0.5 * ry, 0.5 * rz)
    s = math.sin(0.5 * th) / th
    return (math.cos(0.5 * th), rx * s, ry * s, rz * s)


def q_rot(q, v):
    """用四元数 q 旋转三维向量 v（主动旋转 q·v·q⁻¹ 的展开式）。

    参数：q —— (w, x, y, z) 单位四元数；v —— (vx, vy, vz) 三维向量
    返回：旋转后的 (vx', vy', vz')
    数学：t = 2·(q_v × v)，v' = v + w·t + q_v × t —— 这是 Rodrigues 公式的
          四元数形式，只用两次叉积，免去显式构造 3×3 旋转矩阵；q 必须是
          单位四元数（本文件所有传入值都经过 q_norm 或 q_exp 保证）。
          语义上：把 v 从「q 描述的那个时刻的体系」转到参考体系。
    """
    w, x, y, z = q
    vx, vy, vz = v
    # t = 2·(q_v × v)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    # v' = v + w·t + q_v × t
    return (vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx))


def q_nlerp(a, b, s):
    """两个四元数之间的归一化线性插值（nlerp），用于逐点查表。

    参数：a, b —— 区间两端的单位四元数（a 是 t[i]、b 是 t[i+1] 上的 ΔR）
          s   —— 插值权重 ∈ [0, 1]，即 (t_k − t_i) / (t_{i+1} − t_i)
    返回：归一化后的 (w, x, y, z)
    数学：先看内积 d = a·b；d < 0 说明两四元数落在超球的两侧（q 与 −q 是
          同一旋转），把 b 整体取反走**短弧**，否则插值会绕远路、出现
          角度反向跳变。之后按 (1−s)·a + s·b 线性混合再归一化。
          与 slerp 相比角速度略不均匀，但 IMU 间隔只有 5 ms、窗内转角极小，
          差异远低于 0.1 mm 的落盘量化，却省掉两次三角函数。
    """
    d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    if d < 0.0:
        # 半球对齐：取 −b，保证走短弧
        b = (-b[0], -b[1], -b[2], -b[3])
    return q_norm((a[0] + (b[0] - a[0]) * s,
                   a[1] + (b[1] - a[1]) * s,
                   a[2] + (b[2] - a[2]) * s,
                   a[3] + (b[3] - a[3]) * s))


def q_angle(q):
    """四元数对应的旋转角（rad），小角度下也精确。

    参数：q —— (w, x, y, z) 四元数
    返回：旋转角 ∈ [0, π]，单位 rad
    数学：θ = 2·atan2(‖q_v‖, |w|)。用 atan2 而不是 2·acos(w)，是因为
          acos 在 θ→0 处导数发散（小角度误差被放大）；取 |w| 则保证 q 与
          −q 给出同一个角。convert() 用它统计每窗旋转了多少度。
    """
    return 2.0 * math.atan2(
        math.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), abs(q[0]))


# ================= IMU 表：加载与插值 =================
# 思路：整份 IMU CSV 只读一次、解析成三条等长 list 常驻内存，之后所有补偿窗
# 共享这张表；窗内取样靠 bisect 二分定位，不做全表扫描（点云动辄上百万点）。


class ImuData:
    """IMU 表：t（epoch 秒）、w（陀螺 rad/s）、a（加速度 m/s²），均按时间升序。

    属性（四条都由构造函数直接持有，长度必须一致）：
        t    —— 采样时刻，epoch 秒，严格递增
        w    —— 角速度三元组 (wx, wy, wz)，单位 rad/s，已扣零偏前/后的原始值
        a    —— 线加速度三元组 (ax, ay, az)，单位 m/s²，**含重力**（不预先扣除）
        gaps —— 断流计数：相邻间隔 > max(10×中位间隔, 0.05 s) 的段数，仅用于告警

    为什么加速度不预先扣重力：重力在「窗起始体系」里的方向与绝对姿态有关，
    没有姿态观测就只能用窗内均值近似（见 integrate_window），故留到那里处理。
    """

    def __init__(self, t, w, a, gaps):
        """直接持有调用方传入的三条 list（不拷贝，调用方保证三者等长）。"""
        self.t, self.w, self.a, self.gaps = t, w, a, gaps

    @classmethod
    def load(cls, path):
        """从 export_imu.py 的 13 列 CSV 读入 IMU 表。

        参数：path —— IMU CSV 路径（UTF-8，允许带 BOM）
        返回：ImuData 实例
        行为：
          · 按**表头名**定位 timestamp / angular_velocity_{x,y,z} /
            linear_acceleration_{x,y,z}，列顺序可变；缺列直接抛 ValueError
          · 列数不够或数值解析失败的行计入 bad 并跳过，不中断整表
          · 时间戳非严格递增（重复、乱序）的样本丢弃，保证后续 bisect 的前置条件
          · 有效样本 < 2 条时抛 ValueError（少于两点无法构成预积分链）
          · 末尾统计 gaps：以中位采样间隔为基准，数出 > max(10×中位, 50 ms)
            的断流段数；断流本身不插值修补，只在 convert 里打印告警
        """
        t, w, a = [], [], []
        bad = 0
        with open(path, encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            head = next(reader, None)
            if head is None:
                raise ValueError("IMU 表是空的: %s" % path)
            # 按列名定位，容忍 export_imu.py 调整列顺序
            try:
                it = head.index("timestamp")
                iw = [head.index("angular_velocity_%s" % k) for k in "xyz"]
                ia = [head.index("linear_acceleration_%s" % k) for k in "xyz"]
            except ValueError as exc:
                raise ValueError("IMU 表头缺列（%s），需要 export_imu.py 的 13 列格式" % exc)
            need = max(iw + ia + [it])
            last = None
            for row in reader:
                if len(row) <= need:
                    bad += 1
                    continue          # 短行：列数不足，跳过并计数
                try:
                    ts = float(row[it])
                    wv = (float(row[iw[0]]), float(row[iw[1]]), float(row[iw[2]]))
                    av = (float(row[ia[0]]), float(row[ia[1]]), float(row[ia[2]]))
                except ValueError:
                    bad += 1
                    continue          # 非数值（空串/NaN 文本等）：跳过并计数
                if last is not None and ts <= last:
                    continue                      # 重复/乱序样本：丢弃
                t.append(ts)
                w.append(wv)
                a.append(av)
                last = ts
        if len(t) < 2:
            raise ValueError("IMU 有效样本不足 2 条（%d 条，坏行 %d），没法预积分"
                             % (len(t), bad))
        # —— 断流统计：中位间隔的 10 倍（且至少 50 ms）算一处断流 ——
        gaps = 0
        if len(t) > 10:
            dts = sorted(t[i + 1] - t[i] for i in range(len(t) - 1))
            med = dts[len(dts) // 2]          # 中位数，抗个别毛刺
            gaps = sum(1 for i in range(len(t) - 1)
                       if t[i + 1] - t[i] > max(10.0 * med, 0.05))
        return cls(t, w, a, gaps)

    def span(self):
        """返回 IMU 覆盖的时间区间 (首样本时刻, 末样本时刻)，epoch 秒。"""
        return self.t[0], self.t[-1]

    def _bracket(self, tv):
        """定位 tv 落在哪两个相邻样本之间，并给出归一化位置。

        参数：tv —— 查询时刻（epoch 秒）
        返回：(j, s)
              j —— 左端点下标，钳在 [0, n−2]，保证 j+1 合法
              s —— (tv − t[j]) / (t[j+1] − t[j])，钳在 [0, 1]
        数学：s 就是线性插值的权重；tv 越出表头表尾时被钳成端点值（端点保持），
              dt ≤ 0 时直接取 s = 0 防除零。
        """
        j = bisect.bisect_right(self.t, tv) - 1
        j = min(max(j, 0), len(self.t) - 2)
        dt = self.t[j + 1] - self.t[j]
        s = 0.0 if dt <= 0 else (tv - self.t[j]) / dt
        return j, min(max(s, 0.0), 1.0)

    def omega_at(self, tv):
        """角速度的三分量线性插值。

        参数：tv —— 查询时刻（epoch 秒）
        返回：(wx, wy, wz)，单位 rad/s
        数学：w(tv) ≈ (1−s)·w[j] + s·w[j+1]。200 Hz 采样（5 ms 一点），
              窗内最多 20 个样本，线性插值引入的误差远小于陀螺零偏本身。
        """
        j, s = self._bracket(tv)
        w0, w1 = self.w[j], self.w[j + 1]
        return (w0[0] + (w1[0] - w0[0]) * s,
                w0[1] + (w1[1] - w0[1]) * s,
                w0[2] + (w1[2] - w0[2]) * s)

    def accel_at(self, tv):
        """线加速度的三分量线性插值。

        参数：tv —— 查询时刻（epoch 秒）
        返回：(ax, ay, az)，单位 m/s²，含重力
        说明：只有开启 --trans 时才被调用（旋转预积分完全不需要加速度计）。
        """
        j, s = self._bracket(tv)
        a0, a1 = self.a[j], self.a[j + 1]
        return (a0[0] + (a1[0] - a0[0]) * s,
                a0[1] + (a1[1] - a0[1]) * s,
                a0[2] + (a1[2] - a0[2]) * s)


# ================= 预积分 =================
# Forster 式预积分：只在 IMU 自己的 200 Hz 网格上积一次，得到一个「相对旋转/
# 相对位移」的节点表；之后每个点只是查表 + 插值，不再逐点做积分。


def integrate_window(imu, t_lo, t_hi, with_trans, bias=(0.0, 0.0, 0.0)):
    """在 [t_lo, t_hi] 上把 IMU 预积分成可查表的节点序列。

    参数：imu       —— ImuData 实例（已加载的整段 IMU 表）
          t_lo      —— 窗起始时刻（epoch 秒），也是整条链的**参考原点**：
                       ΔR(t_lo→t_lo) = 单位四元数、位移 = 0
          t_hi      —— 窗内最后一个点的时间；窗口不必等到 t_lo+window，
                       只积到「实际有点的最晚时刻」为止，省算力
          with_trans—— 是否同时积分平移项（对应命令行 --trans）
          bias      —— 要扣掉的陀螺零偏 (wx, wy, wz)，单位 rad/s

    返回 (times, quats, disps)：
        times —— 节点时刻列表，起点 t_lo、终点 t_hi，严格递增
        quats —— 与 times 等长的四元数列表，
                 quats[i] = ΔR(t_lo → times[i])，quats[0] 恒为单位四元数
        disps —— with_trans=False 时是 None；否则与 times 等长，
                 disps[i] = t_lo 起的位移 ∫∫(ΔR·a − g)dt（速度初值取 0，
                 g 取窗内 (ΔR·a) 的均值 ≈ 重力 + 加速度计偏置）

    节点构造：t_lo + 区间内的**真实 IMU 样本** + t_hi。首尾若不是采样点，
    用虚拟端点（ω/a 由 omega_at/accel_at 线性插值补齐）接上，保证查表时
    times 首尾正好卡在窗口边界，不会外插。

    数学：旋转按 body-frame 递推 q_{i+1} = q_i ⊗ exp(ω_mid·dt)（右乘，即
    「在 t_i 时刻的体系里再转一个小角度」）；平移则把每点的加速度先转到
    t_lo 系（乘 ΔR_i）、扣掉重力估计，再做梯形速度 + 位置二次积分。
    """
    if t_hi <= t_lo:
        t_hi = t_lo + 1e-9          # 空窗/单点窗：给个极小正区间防除零
    # 找 t_lo / t_hi 各自左侧的样本下标（用于确定要拷进来的节点范围）
    j0 = min(max(bisect.bisect_right(imu.t, t_lo) - 1, 0), len(imu.t) - 1)
    j1 = min(max(bisect.bisect_right(imu.t, t_hi) - 1, 0), len(imu.t) - 1)

    def w_at(tv):
        """取 tv 时刻的角速度并扣除陀螺零偏 bias。"""
        v = imu.omega_at(tv)
        return (v[0] - bias[0], v[1] - bias[1], v[2] - bias[2])

    # —— 建节点表：起点 t_lo（插值）→ 区间内真实样本 → 终点 t_hi（插值） ——
    times = [t_lo]
    omegas = [w_at(t_lo)]
    accels = [imu.accel_at(t_lo)] if with_trans else None
    for j in range(j0 + 1, j1 + 1):
        times.append(imu.t[j])
        omegas.append((imu.w[j][0] - bias[0], imu.w[j][1] - bias[1],
                       imu.w[j][2] - bias[2]))
        if with_trans:
            accels.append(imu.a[j])
    if times[-1] < t_hi - 1e-12:
        # t_hi 不是采样点：补一个虚拟端点，把窗口尾巴接上
        times.append(t_hi)
        omegas.append(w_at(t_hi))
        if with_trans:
            accels.append(imu.accel_at(t_hi))

    # —— 旋转预积分：梯形中点 ω，q_{i+1} = q_i ⊗ exp(ω_mid·dt) ——
    # ω_mid 取区间两端角速度的算术平均（梯形法），再乘 dt 得到旋转向量；
    # 右乘保证每次都相对「当前体系」叠加，因此与全局姿态无关。
    quats = [(1.0, 0.0, 0.0, 0.0)]
    for i in range(len(times) - 1):
        dt = times[i + 1] - times[i]
        w0, w1 = omegas[i], omegas[i + 1]
        quats.append(q_norm(q_mul(
            quats[i],
            q_exp(0.5 * (w0[0] + w1[0]) * dt,
                  0.5 * (w0[1] + w1[1]) * dt,
                  0.5 * (w0[2] + w1[2]) * dt))))

    # —— 平移预积分：a 转到窗起始系、扣重力（窗内均值），二次积分 ——
    disps = None
    if with_trans:
        # 1) 用 ΔR_i 把每点的加速度搬到 t_lo 体系（这样重力方向才是恒定的）
        framed = [q_rot(quats[i], accels[i]) for i in range(len(times))]
        n = len(framed)
        # 2) 重力估计：窗内均值。船摇周期 ≫ 窗长时，均值 ≈ 重力 + 加速度计偏置
        g = (sum(f[0] for f in framed) / n,
             sum(f[1] for f in framed) / n,
             sum(f[2] for f in framed) / n)
        # 3) 二次积分：先梯形更新速度，再用旧速度 + 半个加速度更新位置
        disps = [(0.0, 0.0, 0.0)]
        vx = vy = vz = 0.0           # 速度初值取 0（没有速度观测）
        for i in range(n - 1):
            dt = times[i + 1] - times[i]
            a0, a1 = framed[i], framed[i + 1]
            am = (0.5 * (a0[0] + a1[0]) - g[0],
                  0.5 * (a0[1] + a1[1]) - g[1],
                  0.5 * (a0[2] + a1[2]) - g[2])
            # Δp = v·dt + ½·a_mid·dt²（v 是区间起点速度）
            disps.append((disps[-1][0] + vx * dt + 0.5 * am[0] * dt * dt,
                          disps[-1][1] + vy * dt + 0.5 * am[1] * dt * dt,
                          disps[-1][2] + vz * dt + 0.5 * am[2] * dt * dt))
            # v ← v + a_mid·dt（梯形法，等价于两端加速度的平均）
            vx += am[0] * dt
            vy += am[1] * dt
            vz += am[2] * dt
    return times, quats, disps


def _state_at(times, quats, disps, tv):
    """查表 + 插值：返回 tv 时刻的 (ΔR(t_lo→tv), 位移)。

    参数：times, quats, disps —— integrate_window 返回的节点表（disps 可为 None）
          tv —— 点的时间戳（epoch 秒），通常落在两个 IMU 样本之间
    返回：(q, d)
          q —— (w, x, y, z)，ΔR(t_lo → tv)；tv 钳到节点范围后做 nlerp 插值
          d —— 位移三元组；disps 为 None 时恒为 (0, 0, 0)
    数学：先在 times 上二分定位所在区间 [t_i, t_{i+1}]，算权重
          s = (tv − t_i)/dt，四元数用 nlerp（短弧 + 归一化），位移用线性插值。
          时间超出节点范围时**钳位**（端点保持），不做外插——外插在窗边界
          容易放大噪声。
    """
    tv = min(max(tv, times[0]), times[-1])          # 钳到节点范围，禁外插
    i = bisect.bisect_right(times, tv) - 1
    i = min(max(i, 0), len(times) - 2)              # 保证 i+1 合法
    dt = times[i + 1] - times[i]
    s = 0.0 if dt <= 0 else (tv - times[i]) / dt
    s = min(max(s, 0.0), 1.0)                       # 归一化权重
    # 四元数：nlerp（短弧对齐 + 归一化），比 slerp 便宜且精度足够
    q = q_nlerp(quats[i], quats[i + 1], s)
    if disps is None:
        return q, (0.0, 0.0, 0.0)                   # 只做旋转补偿
    d0, d1 = disps[i], disps[i + 1]
    # 位移：分量线性插值
    return q, (d0[0] + (d1[0] - d0[0]) * s,
               d0[1] + (d1[1] - d0[1]) * s,
               d0[2] + (d1[2] - d0[2]) * s)


# ================= 主流程 =================


class _Win:
    """一个补偿窗的临时容器：窗号 + 窗起始时刻 + 落进该窗的原始行。

    用 __slots__ 而不是 dict：一帧上万个点、逐点 append 到这个结构里，
    省内存也省属性查找。rows 里存的是**原始 CSV 的字符串片段**（dop/pw/
    其它列原样透传），只有 x/y/z 被转成 float 参与计算。
    """

    __slots__ = ("m", "t_start", "rows")

    def __init__(self, m, t_start):
        """m —— 窗号（从 t_keep0 起的整数窗序号）；t_start —— 该窗起始时刻。"""
        self.m, self.t_start, self.rows = m, t_start, []


def convert(radar_csv, imu_csv, out_csv, windows_csv=None,
            window=WINDOW_S, ref_mode="start", with_trans=False,
            gyro_bias=(0.0, 0.0, 0.0), start=0.0, duration=0.0,
            max_points=0, verbose=True):
    """读 radar + imu 两份 CSV，输出去畸变后的 radar CSV 与逐窗统计 CSV。

    参数：radar_csv   —— 输入雷达点云 CSV（15 列，timestamp 为逐点 epoch 秒）
          imu_csv     —— 输入 IMU CSV（13 列，200 Hz，与雷达同一时基）
          out_csv     —— 输出去畸变点云 CSV 的完整路径（存在则覆盖）
          windows_csv —— 逐窗统计 CSV 路径；None 表示不写
          window      —— 补偿窗长度（秒），默认 0.1 s = Mid-360L 一帧
          ref_mode    —— 窗口参考时刻取法：
                         "start" 窗起始 t_lo（默认，离 t_lo 近的点几乎不动）
                         "mid"   窗中点 t_lo + window/2（位移对称、最大偏差减半）
                         "end"   窗末尾 t_lo + window
                         补偿的目标就是让整窗点云都「站在」这一时刻的体系里
          with_trans  —— 是否叠加平移补偿（--trans：需对加速度二次积分）
          gyro_bias   —— 陀螺零偏 (wx, wy, wz)，单位 rad/s，积分前扣除
          start       —— 跳过文件开头 N 秒（基准是文件首点时间，非绝对时刻）
          duration    —— 只处理 N 秒（0.0 表示全部）
          max_points  —— 最多输出多少个点（0 表示不限，试跑用）
          verbose     —— 是否打印进度与统计摘要
    返回：dict 摘要 {"points", "windows", "disp_mean_m", "disp_max_m", "uncovered"}

    逐窗流程（每个窗在 flush 里处理一次）：
        1. 定参考时刻 t_ref（按 ref_mode 在窗内三选一）
        2. 在 [t_lo, 窗内最晚点时刻] 上做一次 IMU 预积分，得到节点表
        3. 每个点查表得 ΔR(t_lo→t_k)，转到 t_lo 系，再转回 t_ref 系
           （ref=start 时第二步是空转，省不掉但代价极低）
        4. 按新 x/y/z 重算 range/azimuth/elevation，时间戳统一写成 t_ref
    写文件是流式的：读到新窗就 flush 上一窗，内存里只留一窗，百万点也能跑。
    """
    t_begin = time.perf_counter()
    if window <= 0:
        raise ValueError("补偿窗 --window 必须 > 0")
    imu = ImuData.load(imu_csv)          # 整段 IMU 只读一次，各窗共享
    imu_lo, imu_hi = imu.span()          # IMU 覆盖区间，用于判断「无覆盖窗」

    # —— 全局统计量（跨窗累加，最后打摘要） ——
    hist = [0] * HIST_N                  # 点位移直方图，用于算 p95
    n_pts = 0                            # 实际输出点数
    sum_d = 0.0                          # 位移总和（求均值）
    max_d = 0.0                          # 位移最大值
    uncovered = 0                        # 时间落在 IMU 覆盖之外的点数
    win_stats = []                      # (rot_deg, t_lo, n, mean, max)
    out_rows = 0                         # 已写出的行数（--max-points 用）
    bad = 0                              # 坏行（列数不足/数值解析失败）
    skipped = 0                          # --start 跳过的点数

    # —— CSV 输出：表头先写，之后逐窗流式追加 ——
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    ofh = open(out_csv, "w", newline="", encoding="utf-8-sig")
    owriter = csv.writer(ofh)
    owriter.writerow(FIELDS)
    wfh = None
    if windows_csv:
        os.makedirs(os.path.dirname(windows_csv) or ".", exist_ok=True)
        wfh = open(windows_csv, "w", newline="", encoding="utf-8-sig")
        wwriter = csv.writer(wfh)
        wwriter.writerow(WIN_FIELDS)

    _rot, _state = q_rot, _state_at          # 热循环局部别名
                                             # （避免每点做一次全局名查找）

    def flush(win):
        """处理并写出一整窗（补偿 + 落盘 + 统计）。

        参数：win —— _Win 实例（窗号、窗起始、原始行）；None 或空窗直接返回
        返回：None（结果都写进文件与闭包外层统计变量）
        说明：t_ref 由 ref_mode 决定；rot_deg 是该窗里点「离参考时刻最远」
              的那个点对应的转角（窗首/窗尾各算一次取大），用来衡量这一窗
              被拉回了多少度。
        """
        # nonlocal：这些统计量定义在 convert 作用域，flush 里累加
        nonlocal n_pts, sum_d, max_d, uncovered, out_rows
        if win is None or not win.rows:
            return
        t_lo = win.t_start
        t_hi = max(r[0] for r in win.rows)   # 窗内最晚点时刻（不必等到窗尾）
        # —— 窗口参考时刻三选一：start / mid / end ——
        if ref_mode == "mid":
            t_ref = t_lo + 0.5 * window
        elif ref_mode == "end":
            t_ref = t_lo + window
        else:
            t_ref = t_lo
        # 完全没有 IMU 覆盖的窗：不补偿（保持原坐标、保留原时间戳）
        if t_hi < imu_lo - 0.5 or t_lo > imu_hi + 0.5:
            times = quats = disps = None
        else:
            times, quats, disps = integrate_window(
                imu, t_lo, t_hi, with_trans, gyro_bias)
        if times is None:
            # 无覆盖：参考状态取恒等，qc 也取恒等 → 后面的旋转变成空转
            q_ref = (1.0, 0.0, 0.0, 0.0)
            d_ref = (0.0, 0.0, 0.0)
            qc = q_ref
            rot_deg = 0.0
        else:
            # 参考时刻的相对状态，以及它的逆（把 t_ref 系转回 t_lo 系）
            q_ref, d_ref = _state(times, quats, disps, t_ref)
            qc = q_conj(q_ref)
            # 窗内最大偏离：R_refᵀ·R_k 的转角，取窗首/窗尾两者较大值
            rot_deg = math.degrees(max(q_angle(q_mul(qc, quats[0])),
                                       q_angle(q_mul(qc, quats[-1]))))
        # —— 逐点补偿（热循环，尽量少做重复计算） ——
        wsum = 0.0
        wmax = 0.0
        wn = 0
        for (ts, x, y, z, dop, pw, ch, cv, u, v, lab, inst) in win.rows:
            if ts < imu_lo or ts > imu_hi:
                uncovered += 1       # 记录：该点时间在 IMU 覆盖之外
            if times is None:
                px, py, pz = x, y, z
                ts_out = ts          # 无 IMU 覆盖：原样保留（含原时间戳）
            else:
                # 1) 查表：t_k 时刻相对窗起始的旋转与位移
                q_k, d_k = _state(times, quats, disps, ts)
                # 2) 点云旋转：把点从 t_k 系搬到 t_lo 系
                vx, vy, vz = _rot(q_k, (x, y, z))
                if with_trans:
                    # 3) 平移项：位移相对参考时刻的增量（d_k − d_ref）
                    vx += d_k[0] - d_ref[0]
                    vy += d_k[1] - d_ref[1]
                    vz += d_k[2] - d_ref[2]
                # 4) 再从 t_lo 系转到 t_ref 系（ref=start 时为恒等，白算一次）
                px, py, pz = _rot(qc, (vx, vy, vz))
                ts_out = t_ref       # 整窗统一时间戳 = 参考时刻
            # —— CSV 读写：range/azimuth/elevation 一律按新坐标重算，保持自洽 ——
            owriter.writerow([
                "%.6f" % ts_out,
                "%.4f" % math.sqrt(px * px + py * py + pz * pz),
                dop,
                "%.6f" % math.atan2(py, px),
                "%.6f" % math.atan2(pz, math.hypot(px, py)),
                pw,
                "%.4f" % px, "%.4f" % py, "%.4f" % pz,
                ch, cv, u, v, lab, inst,
            ])
            # —— 窗口统计：单点位移 |Δp|（补偿前后同一点的距离） ——
            d = math.sqrt((px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2)
            hist[min(int(d / HIST_BIN), HIST_N - 1)] += 1   # 直方图分箱，溢出归末箱
            n_pts += 1
            sum_d += d
            if d > max_d:
                max_d = d
            wsum += d
            if d > wmax:
                wmax = d
            wn += 1
            out_rows += 1
        # —— 逐窗统计落盘：窗号/窗起/参考时刻/点数/旋转角/位移均值/位移最大 ——
        if wfh is not None:
            wwriter.writerow([win.m, "%.6f" % t_lo, "%.6f" % t_ref, wn,
                              "%.4f" % rot_deg,
                              "%.6f" % (wsum / wn if wn else 0.0),
                              "%.6f" % wmax])
        win_stats.append((rot_deg, t_lo, wn, wsum / wn if wn else 0.0, wmax))

    # —— 读雷达 CSV：流式解析，凑够一窗就 flush ——
    pending = None
    t_first = None        # 文件首点时间（--start 基准）
    t_keep0 = None        # 保留段首点时间（--duration 基准 + 窗格原点）
    t_last = None         # 最后一个保留点的时间（打印数据跨度用）
    try:
        with open(radar_csv, encoding="utf-8-sig", newline="") as fh:
            next(fh, None)                       # 表头
            for line in fh:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 15:
                    bad += 1
                    continue
                try:
                    ts = float(parts[0])
                except ValueError:
                    bad += 1
                    continue
                if t_first is None:
                    t_first = ts
                # --start：相对文件首点跳过前 N 秒
                if ts < t_first + start:
                    skipped += 1
                    continue
                if t_keep0 is None:
                    t_keep0 = ts     # 第一条保留下来的点 → 窗格原点
                try:
                    x = float(parts[6])
                    y = float(parts[7])
                    z = float(parts[8])
                except ValueError:
                    bad += 1
                    continue
                # 窗号：从 t_keep0 起按 window 整除（浮点用 // 而非 round）
                m = int((ts - t_keep0) // window)
                if pending is not None and m != pending.m:
                    flush(pending)       # 跨窗：把上一窗结算掉再开新窗
                    pending = None
                if pending is None:
                    # 窗起始时刻用 t_keep0 + m·window，保证窗格与数据严格对齐
                    pending = _Win(m, t_keep0 + m * window)
                pending.rows.append((ts, x, y, z,
                                     parts[2], parts[5], parts[9], parts[10],
                                     parts[11], parts[12], parts[13], parts[14]))
                t_last = ts
                if max_points and out_rows >= max_points:
                    break                # 试跑：已输出足够多点，提前收工
                if duration and ts - t_keep0 > duration:
                    break                # --duration：超出指定时长就停
    finally:
        # 无论正常结束还是异常，最后一窗都要结算、两个文件句柄都要关
        try:
            flush(pending)
        finally:
            ofh.close()
            if wfh is not None:
                wfh.close()

    if verbose:
        secs = time.perf_counter() - t_begin

        def pct(p):
            """从直方图读分位数：返回该分位对应的位移（米）。"""
            if n_pts == 0:
                return 0.0
            target = p * n_pts
            cum = 0
            # 线性扫箱累加计数，第一个累计 ≥ target 的箱即所求
            for i, c in enumerate(hist):
                cum += c
                if cum >= target:
                    return (i + 0.5) * HIST_BIN   # 取箱中点，避免半箱偏差
            return HIST_N * HIST_BIN

        # span：实际处理的数据时长（不是文件总时长）
        span = (t_last - t_keep0) if (t_last is not None and t_keep0 is not None) else 0.0
        print("去畸变完成：%d 个点 / %d 个补偿窗（%.2f s 数据），耗时 %.1f 秒"
              % (n_pts, len(win_stats), span, secs))
        print("  IMU %d 条，覆盖 [%.3f, %.3f]；点时间在覆盖外的有 %d 个"
              % (len(imu.t), imu_lo, imu_hi, uncovered))
        if imu.gaps:
            print("  注意：IMU 有 %d 处 >10× 中位间隔的断流（按端点保持积分）" % imu.gaps)
        if win_stats:
            # 每窗旋转角的均值 + 转角最大的那一窗（max 按元组字典序取，先比 rot_deg）
            rots = [w[0] for w in win_stats]
            top = max(win_stats)
            print("  每窗旋转角：均值 %.4f°，最大 %.4f°（t=%.3f，该窗位移均值 %.2f cm）"
                  % (sum(rots) / len(rots), top[0], top[1], top[3] * 100))
        if n_pts:
            # 米 → 厘米统一乘 100
            print("  点位移 |Δp|：均值 %.2f cm，p95 ≈ %.2f cm，最大 %.2f cm"
                  % (sum_d / n_pts * 100, pct(0.95) * 100, max_d * 100))
        print("  跳过前段 %d 点（--start %.1f s），坏行 %d" % (skipped, start, bad))
        print("  输出: %s (%.1f MB)" % (out_csv, os.path.getsize(out_csv) / 1024 / 1024))
        if windows_csv:
            print("        %s" % windows_csv)
    # 返回摘要（selftest 与调用方都只关心这几个数）
    return {"points": n_pts, "windows": len(win_stats),
            "disp_mean_m": sum_d / n_pts if n_pts else 0.0,
            "disp_max_m": max_d, "uncovered": uncovered}


# ================= 合成数据回归测试 =================
# 思路：自己造一份「真值已知」的运动 + 静止场景点，跑完整条 convert 链路，
# 再看补偿结果能不能回到真值。这是唯一能发现符号/坐标系写反的手段。


def _write_imu_csv(path, t0, dur, omega_fn, accel_fn):
    """按解析运动生成一份 13 列 IMU CSV（供 selftest 用）。

    参数：path     —— 输出路径
          t0       —— 起始 epoch 秒（和雷达 CSV 对齐）
          dur      —— 生成时长（秒），末尾多写 11 ms 防止窗口尾部缺样本
          omega_fn —— t（相对 t0 的秒数）→ 角速度三元组 (wx, wy, wz)，rad/s
          accel_fn —— t → 线加速度三元组，m/s²（含重力 g）
    返回：None（直接落盘）
    说明：采样固定 5 ms（= 200 Hz），与真实设备一致；pitch/roll/yaw 与磁场
          三列留空，因为 ImuData.load 只按列名取时间/角速度/线加速度。
    """
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "pitch", "roll", "yaw",
                    "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
                    "linear_acceleration_x", "linear_acceleration_y",
                    "linear_acceleration_z",
                    "magnetic_field_x", "magnetic_field_y", "magnetic_field_z"])
        t = 0.0
        # +0.011 s：多写两个样本，保证 [t0, t0+dur] 两端都有 IMU 可插值
        while t <= dur + 0.011:
            ts = t0 + t
            wv = omega_fn(t)
            av = accel_fn(t)
            w.writerow(["%.6f" % ts, "", "", "",
                        "%.9f" % wv[0], "%.9f" % wv[1], "%.9f" % wv[2],
                        "%.9f" % av[0], "%.9f" % av[1], "%.9f" % av[2],
                        "", "", ""])
            t += 0.005


def _write_radar_csv(path, t0, pts):
    """pts: [(t_k, x, y, z), ...]，按 WaterScenes 15 列落盘。

    参数：path —— 输出路径；t0 —— 起始 epoch 秒
          pts  —— [(相对时间, x, y, z)]，即「t_k 时刻传感器测到的点」
    返回：None
    说明：range/azimuth/elevation 按 x/y/z 反算（与真实导出脚本同一套公式），
          其余列填占位：power=0、label=-1、instance=0。
    """
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for (tk, x, y, z) in pts:
            w.writerow(["%.6f" % (t0 + tk),
                        "%.4f" % math.sqrt(x * x + y * y + z * z), "",
                        "%.6f" % math.atan2(y, x),
                        "%.6f" % math.atan2(z, math.hypot(x, y)),
                        0, "%.4f" % x, "%.4f" % y, "%.4f" % z,
                        "", "", "", "", -1, 0])


def _read_xyz(path):
    """从结果 CSV 里读出 (x, y, z) 列表（跳过表头，按列下标 6/7/8 取值）。

    参数：path —— 输出点云 CSV 路径
    返回：[(x, y, z), ...]，float 三元组
    说明：只读坐标，用于和解析真值逐点比对。
    """
    out = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        r = csv.reader(fh)
        next(r, None)
        for row in r:
            out.append((float(row[6]), float(row[7]), float(row[8])))
    return out


def _math_check():
    """全精度校验（不过 CSV，不受 %.4f 落盘量化影响）：
    integrate_window / _state_at 的结果与解析解直接对比。

    返回：bool —— 两项都过阈值才为 True
    ① 旋转：常值 ω=(0,0,0.25) rad/s，则 ΔR(t_lo→t) 应严格等于 R_z(0.25·t)，
       把同一向量 p 分别用两条路径旋转后比欧氏距离；既查节点，也查节点之间
       的插值路径（t 取 3.7 ms 步长，故意错开 5 ms 采样网格）。
    ② 平移：ω=0、a_x = 2·sin(πt)，则位移解析解为
       x(t) = 2t/π − 2·sin(πt)/π²（窗内加速度均值为 0，等于重力估计恰好
       把重力扣干净），只比 x 分量。
    """
    ok_all = True

    def rz(theta, v):
        """绕 z 轴转 theta 的解析解（参考实现，用来当标准答案）。"""
        c, s = math.cos(theta), math.sin(theta)
        return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])

    # —— 旋转：常值 ω=(0,0,0.25)，ΔR(t_lo→t) 应= R_z(0.25t) ——
    w = 0.25
    t_imu = [i * 0.005 for i in range(401)]           # 0 ~ 2.0 s
    imu = ImuData([100.0 + t for t in t_imu],
                  [(0.0, 0.0, w)] * len(t_imu),
                  [(0.0, 0.0, 9.80665)] * len(t_imu), 0)
    p = (15.0, 8.0, 1.0)                              # 任意测试向量（15 m 远处）
    times, quats, _ = integrate_window(imu, 100.0, 102.0, False)
    err = 0.0
    for i in range(len(times)):
        got = q_rot(quats[i], p)                      # 预积分链给出的旋转
        exp = rz(w * (times[i] - 100.0), p)           # 解析解
        err = max(err, math.sqrt(sum((g - e) ** 2 for g, e in zip(got, exp))))
    # 非节点时刻的插值路径：t 取 3.7 ms 步长，逼出 nlerp 的误差
    t_probe = 0.0037
    while t_probe < 2.0:
        q, _ = _state_at(times, quats, None, 100.0 + t_probe)
        got = q_rot(q, p)
        exp = rz(w * t_probe, p)
        err = max(err, math.sqrt(sum((g - e) ** 2 for g, e in zip(got, exp))))
        t_probe += 0.0037
    ok = err < 1e-9                                   # 阈值：1e-9 rad·m
    ok_all = ok_all and ok
    print("  [%s] %-28s 最大误差 %.2e rad·m（阈值 1e-09）"
          % ("通过" if ok else "失败", "旋转预积分 vs 解析解", err))

    # —— 平移：ω=0，a=(2sin(πt),0,g)，位移应= 2t/π − 2sin(πt)/π² ——
    #    解析推导：a_x(t)=2sin(πt) 两次积分、v(0)=0、x(0)=0 →
    #    x(t) = 2t/π − 2sin(πt)/π²；z 方向只有重力，被窗内均值扣掉后应≈0
    imu2 = ImuData([100.0 + t for t in t_imu],
                   [(0.0, 0.0, 0.0)] * len(t_imu),
                   [(2.0 * math.sin(math.pi * t), 0.0, 9.80665) for t in t_imu],
                   0)
    times, _, disps = integrate_window(imu2, 100.0, 102.0, True)
    err = 0.0
    for i in range(len(times)):
        t = times[i] - 100.0
        exp = 2.0 * t / math.pi - 2.0 * math.sin(math.pi * t) / math.pi ** 2
        err = max(err, abs(disps[i][0] - exp))
    ok = err < 1e-4                                   # 阈值：0.1 mm
    ok_all = ok_all and ok
    print("  [%s] %-28s 最大误差 %.2e m（阈值 1e-04）"
          % ("通过" if ok else "失败", "平移预积分 vs 解析解", err))
    return ok_all


def selftest():
    """合成数据回归测试：已知真实运动 + 静止场景点 → 验证补偿回真实位置。

    返回：bool —— 全部用例通过为 True（main 用它决定退出码 0/1）
    分两层：
      ① 数学层 _math_check：预积分/插值结果直接对解析解，不落盘、无量化；
      ② 端到端：造 IMU CSV + 雷达 CSV → 跑真 convert() → 读回输出比对，
         这条链路会经过 %.4f 落盘量化（0.1 mm），所以阈值放宽到 3e-4 m。
    场景点 world 是「世界系里静止的四个点」：若补偿正确，无论 t_k 取哪一刻，
    补偿后都应回到它们在参考时刻系下的位置。
    """
    print("自检（① 数学分：预积分 vs 解析解　② 端到端：合成 CSV → 补偿结果）")
    ok_all = _math_check()
    # 每次自检用一个独立临时目录，跑完不清理（便于失败时看中间 CSV）
    tmp = tempfile.mkdtemp(prefix="deskew_selftest_")
    imu_csv = os.path.join(tmp, "imu.csv")
    radar_csv = os.path.join(tmp, "radar.csv")
    out_csv = os.path.join(tmp, "out.csv")
    win_csv = os.path.join(tmp, "win.csv")

    T0 = 100.0                       # 用 100 s 起的 epoch 秒，模拟真实数据
    W = 2.0                          # 测试窗放大到 2 s，运动可观测
    G = 9.80665                      # 标准重力加速度
    world = [(15.0, 8.0, 1.0), (-12.0, 16.0, -0.5), (0.0, -20.0, 2.0), (25.0, -5.0, 0.0)]
    ok_all = True                    # 端到端用例的通过标记（注意：此处会重置
                                     # _math_check 的结果，属既有逻辑，未改动）

    def run_case(name, omega_fn, accel_fn, expected_fn, with_trans,
                 ref_mode="start", tol=1e-6):
        """跑一个端到端用例并打印结果。

        参数：name       —— 用例名（打印用）
              omega_fn   —— t → 真实角速度 (rad/s)
              accel_fn   —— t → 真实比力 (m/s²)，z 分量含 +g
              expected_fn—— (t, p_world) → 该时刻传感器「测到」的点坐标，
                            即世界点经真实运动变换到体系后的坐标
              with_trans —— 是否开平移补偿
              ref_mode   —— 窗口参考时刻（start/mid/end）
              tol        —— 通过的误差阈值（米）
        返回：bool
        做法：把 expected_fn 在 t_k 上采样成雷达 CSV；真值则是**同一个**点
              在参考时刻 t_ref 下的坐标——补偿正确时应逐点重合。
        """
        nonlocal ok_all
        _write_imu_csv(imu_csv, T0, W, omega_fn, accel_fn)
        # 采样点故意不对齐 IMU 网格（3.7 ms ≠ 5 ms），逼出插值路径
        pts = []
        tk = 0.0
        while tk <= W:
            for pw in world:
                pts.append((tk,) + expected_fn(tk, pw))
            tk += 0.0037
        _write_radar_csv(radar_csv, T0, pts)
        convert(radar_csv, imu_csv, out_csv, win_csv, window=W,
                ref_mode=ref_mode, with_trans=with_trans, verbose=False)
        got = _read_xyz(out_csv)
        # 期望：补偿后应回到「参考时刻系下的真实位置」
        exp = []
        tk = 0.0
        t_ref = T0 + (0.5 * W if ref_mode == "mid" else W if ref_mode == "end" else 0.0)
        while tk <= W:
            for pw in world:
                exp.append(expected_fn(t_ref - T0, pw))
            tk += 0.0037
        err = max(math.sqrt((g[0] - e[0]) ** 2 + (g[1] - e[1]) ** 2 + (g[2] - e[2]) ** 2)
                  for g, e in zip(got, exp))
        ok = err < tol
        ok_all = ok_all and ok
        print("  [%s] %-28s 最大误差 %.2e m（阈值 %.0e）%s"
              % ("通过" if ok else "失败", name, err, tol, "" if ok else "  ← 检查！"))
        return ok

    print("自检（合成端到端：补偿后应回到参考时刻系下的真实位置）")

    # A. 纯旋转：ω=(0,0,0.25) rad/s，测得 p_k = R_z(ωt)ᵀ·p_w → 应回 p_w
    #    阈值 3e-4：data x/y/z 按 %.4f 落盘（量化 0.1 mm），全精度看上面 _math_check
    wA = 0.25
    cA = lambda t, pw: (math.cos(wA * t) * pw[0] + math.sin(wA * t) * pw[1],
                        -math.sin(wA * t) * pw[0] + math.cos(wA * t) * pw[1],
                        pw[2])
    # cA 就是 R_z(ωt)ᵀ：转置旋转 = 把世界点搬进「已经转过 ωt 的体系」
    run_case("纯旋转 ωz=0.25, ref=start", lambda t: (0.0, 0.0, wA),
             lambda t: (0.0, 0.0, G), cA, with_trans=False, tol=3e-4)
    run_case("纯旋转 ωz=0.25, ref=mid", lambda t: (0.0, 0.0, wA),
             lambda t: (0.0, 0.0, G), cA, with_trans=False, ref_mode="mid",
             tol=3e-4)

    # B. 纯平移（振荡）：ω=0，a_W = 2·sin(πt) m/s²（窗内均值=0），
    #    平台位移 x(t) = 2t/π − 2sin(πt)/π²，测得 p_k = p_w − x(t) → 应回 p_w
    def xB(t):
        """振荡平移的解析位移（a = 2sin(πt)，初速 0、初位 0）。"""
        return 2.0 * t / math.pi - 2.0 * math.sin(math.pi * t) / math.pi ** 2
    # cB 把世界点减去平台位移：传感器看到的点 = 世界点 − 平台平移
    cB = lambda t, pw: (pw[0] - xB(t), pw[1], pw[2])
    run_case("振荡平移 a=2sin(πt), --trans", lambda t: (0.0, 0.0, 0.0),
             lambda t: (2.0 * math.sin(math.pi * t), 0.0, G), cB,
             with_trans=True, tol=3e-4)

    # C. 静止：应原样不动
    #    阈值 1e-9：这组运动量全零，任何非零输出都说明链路里混进了偏置/漂移
    run_case("静止（应零位移）", lambda t: (0.0, 0.0, 0.0),
             lambda t: (0.0, 0.0, G), lambda t, pw: pw,
             with_trans=True, tol=1e-9)

    print("自检%s" % ("全部通过 ✅" if ok_all else "存在失败项 ❌"))
    return ok_all


# ================= 命令行 =================


def default_radar():
    """LIDAR\\ 里最新的、能在 IMU\\ 配到同名 _imu.csv 的 *_radar.csv。

    返回：完整路径字符串；LIDAR\\ 不存在或没有配对成功时返回 None
    规则：按 mtime 取最新的一份（同一批采集里最新的一对通常才是当前要跑的），
          配对要求 IMU\\<名>_imu.csv 真实存在——所以没有 IMU 的抓包会被跳过。
    """
    best = None
    try:
        names = os.listdir(LIDAR_DIR)
    except OSError:
        return None               # 目录不存在/无权限：交给上层报错
    for name in names:
        if not name.endswith("_radar.csv"):
            continue
        stem = name[:-len("_radar.csv")]
        if os.path.isfile(os.path.join(IMU_DIR, stem + "_imu.csv")):
            path = os.path.join(LIDAR_DIR, name)
            m = os.path.getmtime(path)
            if best is None or m > best[0]:
                best = (m, path)  # 记住 (修改时间, 路径) 里最新的一个
    return best[1] if best else None


def pair_imu(radar_csv):
    """由雷达 CSV 名推出配对的 IMU CSV 路径。

    参数：radar_csv —— 雷达 CSV 路径（任意目录）
    返回：IMU_DIR\\<名>_imu.csv（不保证文件存在，上层会 isfile 检查）
    规则：去掉 <名>_radar.csv 里的 _radar 后缀，再拼 _imu.csv。
    """
    stem = os.path.splitext(os.path.basename(radar_csv))[0]
    if stem.endswith("_radar"):
        stem = stem[:-len("_radar")]
    return os.path.join(IMU_DIR, stem + "_imu.csv")


def _parse_bias(text):
    """argparse 类型函数：把 "wx,wy,wz" 解析成三元组（rad/s）。

    参数：text —— 形如 "0.001,-0.002,0.01" 的逗号分隔字符串
    返回：(wx, wy, wz) float 元组
    异常：parse 失败或个数不是 3 → argparse.ArgumentTypeError（直接给出用法提示）
    """
    try:
        vals = [float(v) for v in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("格式：wx,wy,wz（rad/s），如 0.001,-0.002,0.01")
    if len(vals) != 3:
        raise argparse.ArgumentTypeError("需要 3 个数：wx,wy,wz（rad/s）")
    return tuple(vals)


def _resolve_out(path, stem):
    """输出参数既可以是完整 CSV 路径，也可以是目录（目录则自动补文件名）。

    参数：path —— 用户给的 -o/常量值，可为 None/""/目录/带分隔符的前缀/文件名
          stem —— 输入雷达文件名去掉扩展名的部分
    返回：最终输出 CSV 的完整路径
    判定：空 → OUTPUT_DIR\\<stem>_deskew.csv；已存在目录或以 \\ / 结尾 →
          <path>\\<stem>_deskew.csv；其它情况当成完整文件路径原样使用。
    """
    if not path:
        return os.path.join(OUTPUT_DIR, stem + "_deskew.csv")
    if os.path.isdir(path) or path.endswith(("\\", "/")):
        return os.path.join(path, stem + "_deskew.csv")
    return path


def main(argv=None):
    """命令行入口：解析参数 → 定输入输出 → 调 convert()。

    参数：argv —— 参数列表（None 表示取 sys.argv[1:]，方便测试时注入）
    返回：进程退出码
          0 = 成功（或 selftest 全部通过）
          1 = 处理失败 / selftest 有失败项
          2 = 找不到输入（雷达或 IMU），属于用法错误
    """
    ap = argparse.ArgumentParser(
        description="IMU 预积分点云去畸变（旋转补偿 + 可选平移补偿）")
    ap.add_argument("--selftest", action="store_true",
                    help="跑合成数据回归测试后退出")
    ap.add_argument("-i", "--input", default=None,
                    help="雷达点云 CSV。优先级：本参数 > 顶部常量 DEFAULT_INPUT > 自动配对最新")
    ap.add_argument("--imu", default=None,
                    help="IMU CSV。优先级：本参数 > 顶部常量 DEFAULT_IMU > 按输入名配对")
    ap.add_argument("-o", "--output", default=None,
                    help="输出 CSV 路径或目录。优先级：本参数 > 顶部常量 DEFAULT_OUTPUT > %s\\<名>_radar_deskew.csv" % OUTPUT_DIR)
    ap.add_argument("--window", type=float, default=WINDOW_S, metavar="SEC",
                    help="补偿窗长度（秒），默认 0.1")
    ap.add_argument("--ref", choices=("start", "mid", "end"), default="start",
                    help="参考时刻取窗的哪一端，默认 start")
    ap.add_argument("--trans", action="store_true",
                    help="追加平移补偿（加速度二次积分，速度初值 0，只补振荡项）")
    ap.add_argument("--gyro-bias", type=_parse_bias, default=(0.0, 0.0, 0.0),
                    metavar="WX,WY,WZ",
                    help="扣除的陀螺偏置 rad/s（可用静止段均值估计），默认 0,0,0")
    ap.add_argument("--start", type=float, default=0.0, metavar="SEC",
                    help="跳过前 N 秒（相对文件首点）")
    ap.add_argument("--duration", type=float, default=0.0, metavar="SEC",
                    help="只处理 N 秒")
    ap.add_argument("--max-points", type=int, default=0,
                    help="最多输出多少点（试跑用）")
    args = ap.parse_args(argv)

    # selftest 短路：不读任何真实数据，跑完直接给退出码
    if args.selftest:
        return 0 if selftest() else 1

    # —— 三级优先级定输入：命令行 > 顶部常量 > 目录自动配对 ——
    radar = args.input or DEFAULT_INPUT or default_radar()
    if not radar:
        print("LIDAR\\ 里没有能配到 IMU\\<名>_imu.csv 的 *_radar.csv；也可以在文件顶部「输入输出入口」里直接填 DEFAULT_INPUT", file=sys.stderr)
        return 2
    if not os.path.isfile(radar):
        print("找不到雷达输入: %s" % radar, file=sys.stderr)
        return 2
    imu = args.imu or DEFAULT_IMU or pair_imu(radar)
    if not os.path.isfile(imu):
        print("找不到配对 IMU: %s" % imu, file=sys.stderr)
        print("（规则：<名>_radar.csv ↔ IMU\\<名>_imu.csv；"
              "设备 B 的 w18 抓包没有 IMU 流，做不了去畸变）", file=sys.stderr)
        return 2

    # —— 输出路径：主 CSV 由 _resolve_out 规整，逐窗统计固定加 _windows 后缀 ——
    stem = os.path.splitext(os.path.basename(radar))[0]
    out = _resolve_out(args.output or DEFAULT_OUTPUT, stem)
    win = os.path.splitext(out)[0] + "_windows.csv"

    print("输入雷达:", radar)
    print("输入 IMU :", imu)
    print("参数    : 窗=%.3f s, ref=%s, 平移补偿=%s, 偏置=%s"
          % (args.window, args.ref, "开" if args.trans else "关",
             ",".join("%.6f" % v for v in args.gyro_bias)))
    # 真正的处理全在 convert 里；异常收敛成一行提示 + 退出码 1
    try:
        convert(radar, imu, out, windows_csv=win, window=args.window,
                ref_mode=args.ref, with_trans=args.trans,
                gyro_bias=args.gyro_bias, start=args.start,
                duration=args.duration, max_points=args.max_points)
    except Exception as exc:
        print("去畸变失败: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # 用 SystemExit 把 main() 的返回值变成进程退出码（0/1/2）
    raise SystemExit(main())
