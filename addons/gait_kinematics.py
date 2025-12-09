
# -*- coding: utf-8 -*-
"""
gait_kinematics.py
==================
把“2号仓库（OpenPose-for-2D-Gait-Analysis）里**关节角度 + 步态事件(HS/TO)**的核心功能
补齐到“1号项目（gaitanalyzer）”。本模块**不强制依赖 OpenPose**，既可以直接消费
MediaPipe 的 2D 关键点，也**可选**读取 OpenPose 的 BODY_25 JSON，计算：
- 双侧髋/膝/踝的**二维关节角度**（单位：度），
- **步态事件**：Heel-Strike(足跟着地, HS) 与 Toe-Off(足尖离地, TO)，
- 基于事件的**时域指标**：步频、步时、步态相（支撑/摆动）占比等。

⚙️ 设计要点
-----------
1) **角度计算**（与2号仓库一致的思路）：
   - 膝关节：大腿(hip->knee) 与 小腿(ankle->knee) 的夹角，取“屈曲为正”，即 `180-内角`。
   - 髋关节：以“躯干向上向量（双肩中点->髋）”与“大腿（膝->髋）”夹角近似髋屈。
   - 踝关节：小腿（膝->踝）与足部（趾尖->足跟）的夹角，换算为“背屈为正”。
   注：均为**二维近似**，用于演示/筛查/教学，与 3D 实验室金标相比存在系统误差。

2) **事件检测（HS/TO）**：
   借鉴 O'Connor(2007)“足部速度法(Foot Velocity Algorithm)”与 Zeni(2008) 等
   纯运动学检测的思路，用**踝点速度 + 足部高度分位**构造“接触状态机”，
   状态从“摆动→支撑”判定为 HS，“支撑→摆动”为 TO。
   - 速度阈值：使用踝点速度的**分位数自适应**（例如 p20）。
   - 高度阈值：使用(足跟/趾尖)的 y 坐标**高分位**（例如 p80，图像坐标 y 向下）。
   - 优点：对**单相机2D**更鲁棒，不依赖地面坐标标定；适合居家/走廊视频。
   文献：O'Connor 2007；Zeni 2008；近期综述（详见主程序中的引用）。

3) **输入与集成**：
   - `kinematics_from_mediapipe_series(times, landmarks, fps)` 直接对接 1号项目已提取的 MP 关键点；
   - `kinematics_from_openpose_json(json_dir, fps)` 可选对接 2号仓库产出的 JSON。

作者：ChatGPT（中文注释）
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd

# ---------- MediaPipe Pose 关键点索引（33 点） ----------
# 参考：Google AI Edge / MediaPipe Pose Landmarker 文档
# 左侧
L_SHOULDER, L_HIP, L_KNEE, L_ANKLE, L_HEEL, L_FOOT_INDEX = 11, 23, 25, 27, 29, 31
# 右侧
R_SHOULDER, R_HIP, R_KNEE, R_ANKLE, R_HEEL, R_FOOT_INDEX = 12, 24, 26, 28, 30, 32

# ---------- OpenPose BODY_25 索引（可选） ----------
# 常见映射：0 Nose, 1 Neck, 2 RShoulder, 3 RElbow, 4 RWrist,
# 5 LShoulder, 6 LElbow, 7 LWrist, 8 MidHip, 9 RHip, 10 RKnee, 11 RAnkle,
# 12 LHip, 13 LKnee, 14 LAnkle, 15 REye, 16 LEye, 17 REar, 18 LEar,
# 19 LBigToe, 20 LSmallToe, 21 LHeel, 22 RBigToe, 23 RSmallToe, 24 RHeel
OP_R_HIP, OP_R_KNEE, OP_R_ANKLE, OP_R_HEEL, OP_R_BIGTOE = 9, 10, 11, 24, 22
OP_L_HIP, OP_L_KNEE, OP_L_ANKLE, OP_L_HEEL, OP_L_BIGTOE = 12, 13, 14, 21, 19
OP_L_SHOULDER, OP_R_SHOULDER = 5, 2

SMALL = 1e-9

@dataclass
class Event:
    """步态事件"""
    frame: int
    t: float
    side: str   # 'L' or 'R'
    type: str   # 'HS' or 'TO'

# ---------------- 工具函数 ----------------
def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """返回两向量的内角（度数）"""
    num = float(np.dot(v1, v2))
    den = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + SMALL
    v = max(-1.0, min(1.0, num / den))
    return math.degrees(math.acos(v))

def _moving_average(x: np.ndarray, k: int) -> np.ndarray:
    """简单滑动平均"""
    k = max(1, int(k))
    if k == 1:
        return x.copy()
    kernel = np.ones(k, dtype=float) / k
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode='edge')
    return np.convolve(xp, kernel, mode='valid')

def _interp_nans(arr: np.ndarray) -> np.ndarray:
    """对 NaN 做线性插值（首尾用最近值外推）"""
    x = arr.astype(float).copy()
    n = len(x)
    idx = np.arange(n)
    mask = ~np.isnan(x)
    if mask.any():
        x[~mask] = np.interp(idx[~mask], idx[mask], x[mask])
    else:
        x[:] = 0.0
    return x

# ---------------- 角度序列计算（基于 MediaPipe） ----------------
def _get_point_mp(lmk: np.ndarray, idx: int, vis_thresh: float=0.3) -> Optional[np.ndarray]:
    """从 MediaPipe 单帧 33x( x,y,visibility ) 中取点；可见性不足返回 None"""
    if lmk is None or len(lmk) < idx+1:
        return None
    p = lmk[idx]
    if p[2] < vis_thresh:
        return None
    return p  # (x,y,vis) 归一化到 [0,1]

def _angle_series_mp(lmks: List[np.ndarray], side: str, smooth_win: int) -> Dict[str, np.ndarray]:
    """
    计算单侧 髋/膝/踝 的二维角度（度）。
    side: 'L' 或 'R'
    """
    if side == 'L':
        SHOULDER, HIP, KNEE, ANKLE, HEEL, TOE = L_SHOULDER, L_HIP, L_KNEE, L_ANKLE, L_HEEL, L_FOOT_INDEX
    else:
        SHOULDER, HIP, KNEE, ANKLE, HEEL, TOE = R_SHOULDER, R_HIP, R_KNEE, R_ANKLE, R_HEEL, R_FOOT_INDEX

    hip_list, knee_list, ankle_list = [], [], []

    for lmk in lmks:
        if lmk is None:
            hip_list.append(np.nan); knee_list.append(np.nan); ankle_list.append(np.nan); continue

        p_shoulder = _get_point_mp(lmk, SHOULDER)
        p_hip = _get_point_mp(lmk, HIP)
        p_knee = _get_point_mp(lmk, KNEE)
        p_ankle = _get_point_mp(lmk, ANKLE)
        p_heel = _get_point_mp(lmk, HEEL)
        p_toe = _get_point_mp(lmk, TOE)

        # 膝屈曲：180-内角（大腿 vs 小腿）
        if p_hip is not None and p_knee is not None and p_ankle is not None:
            v_thigh = (p_hip[:2] - p_knee[:2])
            v_shank = (p_ankle[:2] - p_knee[:2])
            knee_raw = _angle_between(v_thigh, v_shank)  # 180=完全伸直
            knee_flex = 180.0 - knee_raw                 # 屈曲为正
        else:
            knee_flex = np.nan

        # 髋屈：躯干向上向量（肩->髋） 与 大腿（膝->髋）
        if p_shoulder is not None and p_hip is not None and p_knee is not None:
            v_trunk = (p_shoulder[:2] - p_hip[:2])       # 近似躯干方向（图像坐标）
            v_thigh = (p_knee[:2] - p_hip[:2])
            hip_flex = _angle_between(v_trunk, v_thigh)
        else:
            hip_flex = np.nan

        # 踝背屈：小腿（膝->踝） vs 足部（趾->跟）
        if p_knee is not None and p_ankle is not None and p_heel is not None and p_toe is not None:
            v_shank = (p_knee[:2] - p_ankle[:2])
            v_foot = (p_toe[:2] - p_heel[:2])
            ankle_raw = _angle_between(v_shank, v_foot)
            ankle_dorsi = 180.0 - ankle_raw              # 背屈近似为正
        else:
            ankle_dorsi = np.nan

        hip_list.append(hip_flex)
        knee_list.append(knee_flex)
        ankle_list.append(ankle_dorsi)

    hip_arr = _interp_nans(np.array(hip_list, float))
    knee_arr = _interp_nans(np.array(knee_list, float))
    ankle_arr = _interp_nans(np.array(ankle_list, float))

    if smooth_win > 1:
        hip_arr = _moving_average(hip_arr, smooth_win)
        knee_arr = _moving_average(knee_arr, smooth_win)
        ankle_arr = _moving_average(ankle_arr, smooth_win)

    return {'hip': hip_arr, 'knee': knee_arr, 'ankle': ankle_arr}

# ---------------- 角度序列计算（基于 OpenPose JSON，可选） ----------------
def _angle_series_openpose(frames_xyc: List[np.ndarray], side: str, smooth_win: int) -> Dict[str, np.ndarray]:
    """
    输入每帧 BODY_25 的 (25,3) 数组（x,y,conf），计算单侧髋/膝/踝角度；
    仅用于你真要直接复用 2号的 JSON 结果时。
    """
    if side == 'L':
        SHOULDER, HIP, KNEE, ANKLE, HEEL, TOE = OP_L_SHOULDER, OP_L_HIP, OP_L_KNEE, OP_L_ANKLE, OP_L_HEEL, OP_L_BIGTOE
    else:
        SHOULDER, HIP, KNEE, ANKLE, HEEL, TOE = OP_R_SHOULDER, OP_R_HIP, OP_R_KNEE, OP_R_ANKLE, OP_R_HEEL, OP_R_BIGTOE

    def _getp(frame, idx, conf_th=0.2):
        if frame is None or len(frame) < idx+1: return None
        p = frame[idx]
        return p if p[2] >= conf_th else None

    hip_list, knee_list, ankle_list = [], [], []
    for f in frames_xyc:
        ps = _getp(f, SHOULDER); ph = _getp(f, HIP); pk = _getp(f, KNEE); pa = _getp(f, ANKLE); phe = _getp(f, HEEL); pto = _getp(f, TOE)
        # 膝
        if ph is not None and pk is not None and pa is not None:
            v_thigh = (ph[:2] - pk[:2]); v_shank = (pa[:2] - pk[:2])
            knee_flex = 180.0 - _angle_between(v_thigh, v_shank)
        else:
            knee_flex = np.nan
        # 髋
        if ps is not None and ph is not None and pk is not None:
            v_trunk = (ps[:2] - ph[:2]); v_thigh = (pk[:2] - ph[:2])
            hip_flex = _angle_between(v_trunk, v_thigh)
        else:
            hip_flex = np.nan
        # 踝
        if pk is not None and pa is not None and phe is not None and pto is not None:
            v_shank = (pk[:2] - pa[:2]); v_foot = (pto[:2] - phe[:2])
            ankle_dorsi = 180.0 - _angle_between(v_shank, v_foot)
        else:
            ankle_dorsi = np.nan

        hip_list.append(hip_flex); knee_list.append(knee_flex); ankle_list.append(ankle_dorsi)

    hip_arr = _interp_nans(np.array(hip_list, float))
    knee_arr = _interp_nans(np.array(knee_list, float))
    ankle_arr = _interp_nans(np.array(ankle_list, float))
    if smooth_win > 1:
        hip_arr = _moving_average(hip_arr, smooth_win); knee_arr = _moving_average(knee_arr, smooth_win); ankle_arr = _moving_average(ankle_arr, smooth_win)
    return {'hip': hip_arr, 'knee': knee_arr, 'ankle': ankle_arr}

# ---------------- 事件检测（统一逻辑） ----------------
def _foot_speed(times: np.ndarray, lmks_xy: np.ndarray, fps: float) -> np.ndarray:
    """利用踝点坐标求速度幅值；lmks_xy: (N,2)"""
    x = _interp_nans(lmks_xy[:,0]); y = _interp_nans(lmks_xy[:,1])
    vx = np.gradient(x) * fps; vy = np.gradient(y) * fps
    return np.sqrt(vx*vx + vy*vy)

def _ankle_series(lmks: List[np.ndarray], ankle_idx: int) -> np.ndarray:
    """取出踝点的 (x,y) 序列，缺失插值；适配 MediaPipe 格式"""
    xy = []
    for lmk in lmks:
        if lmk is None or len(lmk) < ankle_idx+1 or lmk[ankle_idx,2] < 0.3:
            xy.append([np.nan, np.nan])
        else:
            xy.append(lmk[ankle_idx,:2])
    xy = np.asarray(xy, float)
    # 插值
    for c in (0,1):
        xy[:,c] = _interp_nans(xy[:,c])
    return xy

def _foot_height_series(lmks: List[np.ndarray], heel_idx: int, toe_idx: int) -> np.ndarray:
    """足部高度（y 越大越接近图像底部）——取 跟/趾 的平均 y"""
    ylist = []
    for lmk in lmks:
        if lmk is None:
            ylist.append(np.nan); continue
        yh = lmk[heel_idx,1] if len(lmk)>heel_idx and lmk[heel_idx,2]>=0.3 else np.nan
        yt = lmk[toe_idx,1]  if len(lmk)>toe_idx  and lmk[toe_idx,2]>=0.3 else np.nan
        y = np.nanmean([yh, yt])
        ylist.append(y)
    yarr = _interp_nans(np.array(ylist, float))
    return yarr

def _detect_events(times: np.ndarray, lmks: List[np.ndarray], side: str, fps: float,
                   speed_q: float=0.20, height_q: float=0.80, smooth_win: int=5) -> Tuple[List[Event], np.ndarray]:
    """
    用“踝点速度 + 足部高度”的自适应阈值构造接触状态：
      - 速度 < 分位阈值 且 高度 > 分位阈值  => 支撑(接触)
      - 支撑→摆动 为 TO； 摆动→支撑 为 HS
    返回：(事件列表, 接触状态0/1)
    """
    if side=='L':
        ankle_idx, heel_idx, toe_idx = L_ANKLE, L_HEEL, L_FOOT_INDEX
    else:
        ankle_idx, heel_idx, toe_idx = R_ANKLE, R_HEEL, R_FOOT_INDEX

    xy = _ankle_series(lmks, ankle_idx)
    speed = _foot_speed(times, xy, fps)
    height = _foot_height_series(lmks, heel_idx, toe_idx)

    if smooth_win>1:
        speed = _moving_average(speed, smooth_win)
        height = _moving_average(height, smooth_win)

    v_th = np.nanquantile(speed, speed_q)
    h_th = np.nanquantile(height, height_q)

    contact = (speed < v_th) & (height > h_th)
    contact = contact.astype(int)

    events: List[Event] = []
    prev = contact[0]
    for i in range(1, len(contact)):
        cur = contact[i]
        if prev==0 and cur==1:
            events.append(Event(i, times[i], side, 'HS'))  # Swing -> Stance
        elif prev==1 and cur==0:
            events.append(Event(i, times[i], side, 'TO'))  # Stance -> Swing
        prev = cur

    return events, contact

# ---------------- 汇总指标 ----------------
def _summary_from_events(events: List[Event]) -> Dict[str, float]:
    """基于 HS/TO 粗略估计步频、步时、支撑/摆动比等（单人）"""
    df = pd.DataFrame([e.__dict__ for e in events])
    out = {}
    if df.empty:
        return out
    # 只用同侧 HS 估计步时
    res = {}
    for side in ['L','R']:
        hs = df[(df['side']==side) & (df['type']=='HS')]['t'].sort_values().values
        if len(hs) >= 2:
            stride_times = np.diff(hs)  # 相邻 HS 间隔 ~ 步态周期（同侧）
            res[side] = {
                'stride_time_mean': float(np.mean(stride_times)),
                'stride_time_std':  float(np.std(stride_times)),
                'cadence':          float(60.0 / np.mean(stride_times)) if np.mean(stride_times)>SMALL else np.nan
            }
    out.update({f'{k}_{m}':v for k,d in res.items() for m,v in d.items()})
    return out


# ---------------- 额外指标：足部角度 / 内外翻 / 对称性指数 ----------------
def _foot_pitch_angle(lmks: List[np.ndarray], heel_idx: int, toe_idx: int) -> np.ndarray:
    """
    足部俯仰角（矢状面代理）：线段(趾->跟) 与 水平轴 的夹角（度）。
    定义：抬脚（趾高于跟）为正；图像 y 轴向下，故使用 -dy。
    适用：侧向视角。
    """
    ang = []
    for lmk in lmks:
        if lmk is None or np.isnan(lmk).all():
            ang.append(np.nan); continue
        okh = (len(lmk)>heel_idx and lmk[heel_idx,2]>=0.3)
        okt = (len(lmk)>toe_idx  and lmk[toe_idx,2] >=0.3)
        if not (okh and okt):
            ang.append(np.nan); continue
        hx, hy = lmk[heel_idx,:2]
        tx, ty = lmk[toe_idx,:2]
        dx, dy = (tx-hx), (ty-hy)
        a = math.degrees(math.atan2(-dy, dx))  # 水平为0°，抬脚（趾高）为正
        ang.append(a)
    return _interp_nans(np.array(ang, float))

def _rearfoot_eversion_proxy(lmks: List[np.ndarray], side: str) -> np.ndarray:
    """
    后足内外翻角（近似，正面/后面视角时才有意义）：线段(踝->跟) 与 竖直方向 的夹角（度）。
    约定（图像 x 向右）：
      - 左脚：外翻（向外/向左）为正；
      - 右脚：外翻（向外/向右）为正。
    若为侧向视角，此指标无意义，返回 NaN。
    """
    if side=='L':
        ankle_idx, heel_idx = L_ANKLE, L_HEEL
        sign_dir = -1.0  # 向左为外侧 -> x变小 -> 负方向 -> 乘 -1 得到外翻为正
    else:
        ankle_idx, heel_idx = R_ANKLE, R_HEEL
        sign_dir = +1.0  # 向右为外侧 -> x变大 -> 正方向

    ang = []
    for lmk in lmks:
        if lmk is None or np.isnan(lmk).all():
            ang.append(np.nan); continue
        oka = (len(lmk)>ankle_idx and lmk[ankle_idx,2]>=0.3)
        okh = (len(lmk)>heel_idx  and lmk[heel_idx,2] >=0.3)
        if not (oka and okh):
            ang.append(np.nan); continue
        ax, ay = lmk[ankle_idx,:2]
        hx, hy = lmk[heel_idx,:2]
        v = np.array([hx-ax, hy-ay], float)
        # 与竖直方向(0,-1)的夹角，正负号按外侧方向设置
        angle_from_vertical = math.degrees(math.atan2(v[0], -v[1]))  # 近似：x分量/(-y分量)
        ang.append(sign_dir * angle_from_vertical)
    return _interp_nans(np.array(ang, float))

def _compute_spatiotemporal_and_symmetry(times: np.ndarray,
                                         events: List[Event],
                                         contactL: np.ndarray,
                                         contactR: np.ndarray,
                                         lmks: List[np.ndarray]) -> Tuple[pd.DataFrame, dict]:
    """
    计算：步时/步长(相对)/支撑/摆动时间等时空参数；并给出对称性指数：
      - Robinson 对称性指数 SI(%) = |L - R| / (0.5*(L + R)) * 100
      - Gait Asymmetry GA = |ln(L/R)|
    参考：Robinson et al., 1987；Patterson et al., 2010。
    """
    df_ev = pd.DataFrame([e.__dict__ for e in events]).sort_values('t')
    if df_ev.empty:
        return pd.DataFrame(), {}

    def _pairs_step_times(df_ev):
        """步时：某脚 HS 到 对侧 HS 的时间间隔"""
        steps = {'L': [], 'R': []}
        for i, r in df_ev.iterrows():
            if r['type']!='HS': continue
            cur_side = r['side']
            opp_side = 'R' if cur_side=='L' else 'L'
            # 找到之后最近一次对侧 HS
            nxt = df_ev[(df_ev['t']>r['t']) & (df_ev['type']=='HS') & (df_ev['side']==opp_side)]
            if len(nxt)>0:
                steps[cur_side].append(float(nxt.iloc[0]['t'] - r['t']))
        return steps

    def _stance_swing_times(df_ev, contact, side):
        """基于 HS/TO 配对估计每个周期的支撑/摆动时间"""
        hs_times = df_ev[(df_ev['side']==side)&(df_ev['type']=='HS')]['t'].values
        to_times = df_ev[(df_ev['side']==side)&(df_ev['type']=='TO')]['t'].values
        # 配对：每个 HS 找到之后最近 TO
        stance = []
        swing = []
        for t_hs in hs_times:
            t_to = to_times[to_times>t_hs]
            if len(t_to)==0: continue
            t_to = t_to[0]
            stance.append(float(t_to - t_hs))
            # 摆动 = 下一次 HS - 当前 TO
            t_hs_next = hs_times[hs_times>t_to]
            if len(t_hs_next)>0:
                swing.append(float(t_hs_next[0] - t_to))
        return stance, swing

    steps = _pairs_step_times(df_ev)
    stanceL, swingL = _stance_swing_times(df_ev, contactL, 'L')
    stanceR, swingR = _stance_swing_times(df_ev, contactR, 'R')

    # 相对步长（像素归一化）：使用对侧 HS 时踝点的水平位移差
    def _ankle_x_at_time(tq, ankle_idx):
        # 取最近帧
        i = int(np.argmin(np.abs(times - tq)))
        lmk = lmks[i]
        if lmk is None or len(lmk)<=ankle_idx or lmk[ankle_idx,2]<0.3:
            return np.nan
        return float(lmk[ankle_idx,0])  # 归一化 x

    step_len_rel = {'L': [], 'R': []}
    for i, r in df_ev.iterrows():
        if r['type']!='HS': continue
        cur_side = r['side']; opp_side = 'R' if cur_side=='L' else 'L'
        nxt = df_ev[(df_ev['t']>r['t']) & (df_ev['type']=='HS') & (df_ev['side']==opp_side)]
        if len(nxt)==0: continue
        t1 = r['t']; t2 = float(nxt.iloc[0]['t'])
        x1 = _ankle_x_at_time(t1, L_ANKLE if cur_side=='L' else R_ANKLE)
        x2 = _ankle_x_at_time(t2, L_ANKLE if opp_side=='L' else R_ANKLE)
        step_len_rel[cur_side].append(abs(x2 - x1))

    def SI(a, b):
        if len(a)==0 or len(b)==0: return np.nan
        L = float(np.nanmean(a)); R = float(np.nanmean(b))
        den = 0.5*(L+R)
        return abs(L-R)/den*100.0 if den>SMALL else np.nan

    def GA(a, b):
        if len(a)==0 or len(b)==0: return np.nan
        L = float(np.nanmean(a)); R = float(np.nanmean(b))
        return abs(math.log((L+SMALL)/(R+SMALL)))

    out_rows = []
    # 汇总均值（可扩展为逐步列表）
    metrics = {
        '步时_左均值(s)': np.nanmean(steps['L']) if steps['L'] else np.nan,
        '步时_右均值(s)': np.nanmean(steps['R']) if steps['R'] else np.nan,
        '支撑时间_左均值(s)': np.nanmean(stanceL) if stanceL else np.nan,
        '支撑时间_右均值(s)': np.nanmean(stanceR) if stanceR else np.nan,
        '摆动时间_左均值(s)': np.nanmean(swingL) if swingL else np.nan,
        '摆动时间_右均值(s)': np.nanmean(swingR) if swingR else np.nan,
        '相对步长_左均值(归一化)': np.nanmean(step_len_rel['L']) if step_len_rel['L'] else np.nan,
        '相对步长_右均值(归一化)': np.nanmean(step_len_rel['R']) if step_len_rel['R'] else np.nan,
        'SI_步时(%)': SI(steps['L'], steps['R']),
        'SI_支撑时间(%)': SI(stanceL, stanceR),
        'SI_摆动时间(%)': SI(swingL, swingR),
        'SI_相对步长(%)': SI(step_len_rel['L'], step_len_rel['R']),
        'GA_步时': GA(steps['L'], steps['R']),
        'GA_支撑时间': GA(stanceL, stanceR),
        'GA_摆动时间': GA(swingL, swingR),
        'GA_相对步长': GA(step_len_rel['L'], step_len_rel['R']),
    }
    spatiotemporal_df = pd.DataFrame([metrics])
    return spatiotemporal_df, metrics

# ---------------- 对外主函数 ----------------
def kinematics_from_mediapipe_series(times: List[float], landmarks: List[np.ndarray], fps: float,
                                     smooth_win: int=5, view: str='sagittal') -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str,float], pd.DataFrame]:
    """
    参数
    ----
    times: 每帧时间戳（秒）
    landmarks: 每帧 33x3 的 MediaPipe Pose 关键点（x,y,visibility），归一化坐标
    fps: 帧率
    返回
    ----
    angles_df : 列 = ['t','左髋','左膝','左踝','右髋','右膝','右踝','左足俯仰','右足俯仰','左后足内外翻(近似)','右后足内外翻(近似)']
    events_df : 列 = ['t','frame','侧别','事件']，事件∈{HS,TO}
    summary   : 字典，包含步态节律等概要
    spatiotemporal_df : 含步时/支撑/摆动/相对步长 + SI/GA 对称性指数
    """
    t = np.asarray(times, float)

    left = _angle_series_mp(landmarks, 'L', smooth_win)
    right = _angle_series_mp(landmarks, 'R', smooth_win)

    # 足部俯仰角（侧向视角有效），内外翻（正面/后面视角有效，侧向时返回 NaN）
    left_pitch = _foot_pitch_angle(landmarks, L_HEEL, L_FOOT_INDEX) if view=='sagittal' else np.full(len(t), np.nan)
    right_pitch = _foot_pitch_angle(landmarks, R_HEEL, R_FOOT_INDEX) if view=='sagittal' else np.full(len(t), np.nan)
    left_evert = _rearfoot_eversion_proxy(landmarks, 'L') if view in ('frontal','posterior') else np.full(len(t), np.nan)
    right_evert = _rearfoot_eversion_proxy(landmarks, 'R') if view in ('frontal','posterior') else np.full(len(t), np.nan)

    angles_df = pd.DataFrame({
        't': t,
        '左髋': left['hip'], '左膝': left['knee'], '左踝': left['ankle'],
        '右髋': right['hip'],'右膝': right['knee'],'右踝': right['ankle'],
        '左足俯仰': left_pitch, '右足俯仰': right_pitch,
        '左后足内外翻(近似)': left_evert, '右后足内外翻(近似)': right_evert,
    })

    evL, contactL = _detect_events(t, landmarks, 'L', fps, smooth_win=smooth_win)
    evR, contactR = _detect_events(t, landmarks, 'R', fps, smooth_win=smooth_win)
    events = evL + evR
    events_df = pd.DataFrame([{'t':e.t,'frame':e.frame,'侧别':'左' if e.side=='L' else '右','事件':e.type} for e in events]).sort_values('t')

    # 步态时空 + 对称性
    spatiotemporal_df, symm_dict = _compute_spatiotemporal_and_symmetry(t, events, contactL, contactR, landmarks)

    summary = _summary_from_events(events)
    summary.update({f'汇总_{k}': v for k,v in symm_dict.items()})

    return angles_df, events_df, summary, spatiotemporal_df

def kinematics_from_openpose_json(json_dir: str, fps: float, smooth_win: int=5, view: str='sagittal') -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str,float], pd.DataFrame]:
    """
    （可选）读取 OpenPose BODY_25 导出的单人 JSON 文件夹，计算关节角度与事件。
    注意：为兼容单人场景，本函数取每帧 people[0]，多人的情形需要自行筛选目标人员。
    """
    import json, os, glob
    files = sorted(glob.glob(os.path.join(json_dir, '*.json')))
    frames = []
    for fp in files:
        with open(fp, 'r', encoding='utf-8') as f:
            jd = json.load(f)
        people = jd.get('people', [])
        if not people:
            frames.append(None); continue
        pose = people[0].get('pose_keypoints_2d', [])
        if len(pose) < 25*3:
            frames.append(None); continue
        arr = np.array(pose, dtype=float).reshape(-1, 3)  # (25,3)
        frames.append(arr)
    t = np.arange(len(frames), dtype=float)/float(fps)

    left = _angle_series_openpose(frames, 'L', smooth_win)
    right = _angle_series_openpose(frames, 'R', smooth_win)
    # 足部俯仰（侧向）/ 内外翻（正面/后面）
    left_pitch = _foot_pitch_angle(lmks, 29, 31) if view=='sagittal' else np.full(len(t), np.nan)
    right_pitch = _foot_pitch_angle(lmks, 30, 32) if view=='sagittal' else np.full(len(t), np.nan)
    left_evert = _rearfoot_eversion_proxy(lmks, 'L') if view in ('frontal','posterior') else np.full(len(t), np.nan)
    right_evert = _rearfoot_eversion_proxy(lmks, 'R') if view in ('frontal','posterior') else np.full(len(t), np.nan)

    angles_df = pd.DataFrame({
        't': t,
        '左髋': left['hip'], '左膝': left['knee'], '左踝': left['ankle'],
        '右髋': right['hip'],'右膝': right['knee'],'右踝': right['ankle'],
        '左足俯仰': left_pitch, '右足俯仰': right_pitch,
        '左后足内外翻(近似)': left_evert, '右后足内外翻(近似)': right_evert,
    })

    # 事件：用 OpenPose 的踝/跟/趾索引做同样的检测逻辑
    # 为复用 _detect_events，这里临时把 BODY_25 装换成“伪 MediaPipe”格式所需的少量点
    # 仅用到的索引：踝/跟/趾
    lmks = []
    for arr in frames:
        if arr is None:
            lmks.append(None); continue
        # 构造 33x3 的占位数组，仅填充踝/跟/趾位置（其余 NaN）
        tmp = np.zeros((33,3), dtype=float); tmp[:] = np.nan
        # 左
        if arr[14,2]>0: tmp[27,:2] = arr[14,:2]; tmp[27,2]=arr[14,2]   # L_ANKLE -> MP 27
        if arr[21,2]>0: tmp[29,:2] = arr[21,:2]; tmp[29,2]=arr[21,2]   # L_HEEL  -> MP 29
        if arr[19,2]>0: tmp[31,:2] = arr[19,:2]; tmp[31,2]=arr[19,2]   # L_BIGTOE-> MP 31
        # 右
        if arr[11,2]>0: tmp[28,:2] = arr[11,:2]; tmp[28,2]=arr[11,2]   # R_ANKLE -> MP 28
        if arr[24,2]>0: tmp[30,:2] = arr[24,:2]; tmp[30,2]=arr[24,2]   # R_HEEL  -> MP 30
        if arr[22,2]>0: tmp[32,:2] = arr[22,:2]; tmp[32,2]=arr[22,2]   # R_BIGTOE-> MP 32
        lmks.append(tmp)

    evL, _ = _detect_events(t, lmks, 'L', fps, smooth_win=smooth_win)
    evR, _ = _detect_events(t, lmks, 'R', fps, smooth_win=smooth_win)
    events = evL + evR
    events_df = pd.DataFrame([{'t':e.t,'frame':e.frame,'侧别':'左' if e.side=='L' else '右','事件':e.type} for e in events]).sort_values('t')
    spatiotemporal_df, symm_dict = _compute_spatiotemporal_and_symmetry(t, events, None, None, lmks)
    summary = _summary_from_events(events)
    summary.update({f'汇总_{k}': v for k,v in symm_dict.items()})
    return angles_df, events_df, summary, spatiotemporal_df
