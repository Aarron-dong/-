# -*- coding: utf-8 -*-
"""
main.py（增强版，中文注释）
功能：
- 维持 1 号项目的主流程（MediaPipe 步态标注、曲线、CSV）
- 删除 LLM 相关内容
- 作者信息改为 “Aarron-东”
- 新增：二维关节角度 + 步态事件（调用 addons/ 模块；标题去掉括号说明）
- 新增：多视角联合分析（正面/侧面/后面分别上传，自动汇总关键指标）
- 新增：一键导出中文报告（PDF / Word），附自动生成的图表与 HS/TO 附近多视角对比图
- 修复：macOS 中文字体在 Matplotlib 中不显示（设置中文字体候选；关闭 unicode_minus 为 False）
"""

import os
import sys
import uuid
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import cv2

# ---- 确保可以导入同级目录下的 addons 包（避免运行目录不同导致的导入失败）----
APP_DIR = Path(__file__).parent.resolve()
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# ---- macOS 中文字体设置（优先 PingFang SC；并避免负号显示为方块）----
# 资料：Matplotlib 可通过 rcParams 指定中文字体；macOS 自带 PingFang SC；并设置 axes.unicode_minus=False。 
# 参考：官方/社区经验。 
try:
    cjk_candidates = [
        "PingFang SC", "Hiragino Sans GB", "Heiti SC", "Songti SC", "STHeiti",
        "Noto Sans CJK SC", "Arial Unicode MS", "SimHei"
    ]
    matplotlib.rcParams["font.sans-serif"] = cjk_candidates + matplotlib.rcParams.get("font.sans-serif", [])
    matplotlib.rcParams["axes.unicode_minus"] = False
except Exception:
    pass
# 说明：在 macOS 下，指定中文字体或安装思源字体可显著减少乱码问题。:contentReference[oaicite:3]{index=3}

# ---- 项目路径 ----
IMG_DIR = APP_DIR / "images"
ICON_PATH = IMG_DIR / "logo.png"
INPUT_DIR = APP_DIR / "input_videos"
REPORT_DIR = APP_DIR / "reports"
for d in [INPUT_DIR, REPORT_DIR]:
    d.mkdir(exist_ok=True, parents=True)

# ---- 导入 1 号项目内算法模块 ----
from gait_analysis import GaitAnalysis

# ---- 导入 “2 号功能补齐”模块（中文输出）----
from addons.gait_kinematics import kinematics_from_mediapipe_series
from addons.kinematics_ui import show_kinematics_section, show_symmetry_panel

# ================================================================
# 工具函数：MediaPipe 关键点提取（供单视角与多视角调用）
# ================================================================
def extract_mediapipe_landmarks(video_path: str) -> Tuple[List[float], List[np.ndarray], float]:
    """
    用 MediaPipe Pose 提取每帧 33x3 关键点（x,y,visibility），返回：
    times（秒）、lmks（每帧 33x3）、fps（帧率）
    """
    try:
        import mediapipe as mp
    except Exception:
        st.error("缺少 mediapipe，请先安装： pip install mediapipe")
        raise

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    times: List[float] = []
    lmks: List[np.ndarray] = []

    mp_pose = mp.solutions.pose
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(img_rgb)

            if res.pose_landmarks:
                arr = np.zeros((33, 3), dtype=float)
                for i, lm in enumerate(res.pose_landmarks.landmark):
                    x = float(lm.x); y = float(lm.y)
                    vis = float(getattr(lm, "visibility", 1.0))
                    arr[i] = [x, y, vis]
            else:
                arr = np.full((33, 3), np.nan, dtype=float)

            lmks.append(arr)
            times.append(frame_idx / fps)
            frame_idx += 1

    cap.release()
    return times, lmks, float(fps)

# ================================================================
# 工具函数：绘图保存、事件帧截图、报告生成（PDF/Word）
# ================================================================
def save_angle_plot(angles_df: pd.DataFrame, events_df: pd.DataFrame, out_path: Path, title: str = "关节角度曲线（含事件）"):
    """将角度曲线保存为 PNG 文件（用于报告插图）"""
    fig, ax = plt.subplots(figsize=(10, 5))
    cols = [c for c in ['左髋','左膝','左踝','右髋','右膝','右踝','左足俯仰','右足俯仰','左后足内外翻(近似)','右后足内外翻(近似)'] if c in angles_df.columns]
    for col in cols:
        ax.plot(angles_df['t'], angles_df[col], label=col)
    if events_df is not None and len(events_df) > 0:
        for _, r in events_df.iterrows():
            ax.axvline(r['t'], linestyle='--', linewidth=1, alpha=0.4)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("角度 (°)")
    ax.set_title(title)
    ax.grid(True, linestyle=':', alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)

def extract_event_snapshots(video_path: str, events_df: pd.DataFrame, out_path: Path, label: str):
    """
    从视频中截取 HS/TO 附近帧，拼成对比图（PNG）。
    做法：
      - 取左右各一次 HS 与 TO（若存在），在对应帧附近 ±3 帧也抓取；
      - 使用 OpenCV 逐帧 seek（CAP_PROP_POS_FRAMES）并写图像；
    注意：部分编码器 seek 可能跳到关键帧附近，属正常现象。:contentReference[oaicite:4]{index=4}
    """
    if events_df is None or events_df.empty:
        return None
    cap = cv2.VideoCapture(video_path)
    frames_to_grab = []
    for side in ['左','右']:
        for ev in ['HS','TO']:
            rows = events_df[(events_df['侧别']==side) & (events_df['事件']==ev)]
            if len(rows) > 0:
                f = int(rows.iloc[0]['frame'])
                frames_to_grab += [f-3, f, f+3]

    imgs = []
    for f in frames_to_grab:
        if f < 0: 
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)  # 定位到指定帧（可能落在关键帧附近）
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        scale = 640.0 / max(h, w)
        frame = cv2.resize(frame, (int(w*scale), int(h*scale)))
        cv2.putText(frame, f"{label}-帧{f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        imgs.append(frame)
    cap.release()
    if not imgs:
        return None
    # 拼接：每行 3 张
    rows = []
    for i in range(0, len(imgs), 3):
        row = cv2.hconcat(imgs[i:i+3])
        rows.append(row)
    mosaic = cv2.vconcat(rows) if len(rows) > 1 else rows[0]
    cv2.imwrite(str(out_path), mosaic)
    return out_path

def generate_word_report(title: str,
                         author: str,
                         summary_text: List[str],
                         figures: List[Path],
                         out_path: Path):
    """用 python-docx 生成 Word 报告（中文）"""
    try:
        from docx import Document
        from docx.shared import Inches
    except Exception:
        st.error("缺少 python-docx，请先安装： pip install python-docx")
        return None

    doc = Document()
    doc.add_heading(title, 0)
    doc.add_paragraph(f"作者：{author}")
    doc.add_paragraph("摘要：")
    for line in summary_text:
        doc.add_paragraph(line, style='List Bullet')

    for fig in figures:
        if fig and fig.exists():
            doc.add_paragraph("")
            doc.add_picture(str(fig), width=Inches(6.0))
            doc.add_paragraph(fig.stem)

    doc.save(str(out_path))
    return out_path
# python-docx 官方文档/示例。 :contentReference[oaicite:5]{index=5}

def generate_pdf_report(title: str,
                        author: str,
                        summary_text: List[str],
                        figures: List[Path],
                        out_path: Path):
    """用 fpdf2 生成 PDF 报告（中文）"""
    try:
        from fpdf import FPDF
    except Exception:
        st.error("缺少 fpdf2，请先安装： pip install fpdf2")
        return None

    pdf = FPDF()
    pdf.add_page()
    pdf.add_font('Helvetica', '', '', uni=True)  # 使用内置字体（基础足够）
    pdf.set_font('Helvetica', size=16)
    pdf.cell(0, 10, txt=title, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font('Helvetica', size=12)
    pdf.cell(0, 8, txt=f"作者：{author}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, txt="摘要：", new_x="LMARGIN", new_y="NEXT")
    for line in summary_text:
        pdf.multi_cell(0, 6, txt=f"• {line}")

    for fig in figures:
        if fig and fig.exists():
            pdf.ln(4)
            pdf.image(str(fig), w=180)  # 约 6.8 inch 宽
            pdf.ln(2)
            pdf.cell(0, 6, txt=fig.stem, new_x="LMARGIN", new_y="NEXT")

    pdf.output(str(out_path))
    return out_path
# fpdf2 文档与示例。 :contentReference[oaicite:6]{index=6}

# ================================================================
# Streamlit App
# ================================================================
class StreamlitApp:
    def __init__(self):
        # 页面设置
        page_icon = str(ICON_PATH) if ICON_PATH.exists() else "🦵"
        st.set_page_config(
            page_title="Gait Analyzer",
            page_icon=page_icon,
            initial_sidebar_state="collapsed",
        )

        st.title("Gait Analyzer")
        st.sidebar.title("Gait Analyzer")
        st.sidebar.write("作者：Aarron-东")
        st.sidebar.markdown("---")

        # LOGO
        if ICON_PATH.exists():
            image = Image.open(ICON_PATH)
            st.image(image)
        st.caption("在本地完成步态视频分析与数据可视化。")

        # ================== 单视角：上传并分析 ==================
        st.header("视频上传（建议：单人、全身、侧向行走）")
        view_map = {"侧向（矢状面）": "sagittal", "正面（额状面）": "frontal", "正后（背面）": "posterior"}
        view_label = st.selectbox("选择拍摄视角（用于确定可计算的指标）", list(view_map.keys()), index=0)
        view = view_map[view_label]

        uploaded_file = st.file_uploader("选择一段步态视频（mp4/mov/m4v）", type=["mp4", "mov", "m4v"])

        if uploaded_file is not None:
            # 保存视频
            input_video_filename = f"{uuid.uuid4().hex}.mp4"
            input_path = INPUT_DIR / input_video_filename
            with open(input_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # 1) 原有 1 号流程（标注视频 + 结果）
            gait_analysis = GaitAnalysis(str(input_path))
            output_video, df, result, plt_mod = gait_analysis.process_video()

            st.header("标注后的视频")
            st.video(str(output_video))

            st.header("曲线图：左右腿的距离、峰值与谷值")
            st.subheader("左腿")
            st.pyplot(plt_mod.figure(1), clear_figure=True)
            st.subheader("右腿")
            st.pyplot(plt_mod.figure(2), clear_figure=True)

            st.header("步态数据（可下载 CSV）")
            st.dataframe(df, use_container_width=True)
            @st.cache_data
            def _csv_bytes(_df): return _df.to_csv(index=False).encode("utf-8")
            st.download_button("下载步态数据（CSV）", data=_csv_bytes(df), file_name="gait_analysis.csv", mime="text/csv")

            # 2) 新增：二维关节角度 + 步态事件（中文输出）
            st.header("二维关节角度 + 步态事件")
            with st.status("正在提取关键点并计算角度/事件…", expanded=False):
                times, lmks, fps = extract_mediapipe_landmarks(str(input_path))
                angles_df, events_df, summary, spatiotemporal_df = kinematics_from_mediapipe_series(
                    times, lmks, fps=fps, smooth_win=5, view=view
                )
            show_kinematics_section(angles_df, events_df, summary)
            show_symmetry_panel(spatiotemporal_df)

            # 保存到会话状态，供“联合分析/生成报告”使用
            st.session_state['single'] = {
                'path': str(input_path),
                'angles_df': angles_df,
                'events_df': events_df,
                'spatio_df': spatiotemporal_df,
                'summary': summary,
                'view': view
            }

        st.markdown("---")

        # ================== 多视角联合分析（正/侧/后） ==================
        st.header("多视角联合分析（正面 / 侧面 / 后面）")
        st.caption("分别上传不同视角的视频，系统会自动选用最合适的指标并汇总结论。")

        colF, colS, colP = st.columns(3)
        with colF:
            file_frontal = st.file_uploader("上传正面视频", type=["mp4","mov","m4v"], key="frontal")
        with colS:
            file_sagittal = st.file_uploader("上传侧面视频", type=["mp4","mov","m4v"], key="sagittal")
        with colP:
            file_posterior = st.file_uploader("上传后面视频", type=["mp4","mov","m4v"], key="posterior")

        def _analyze_uploaded(uploader, view_name):
            if uploader is None:
                return None
            fname = f"{uuid.uuid4().hex}.mp4"
            fpath = INPUT_DIR / fname
            with open(fpath, "wb") as f:
                f.write(uploader.getbuffer())
            times, lmks, fps = extract_mediapipe_landmarks(str(fpath))
            return {
                'path': str(fpath),
                'view': view_name,
                'results': kinematics_from_mediapipe_series(times, lmks, fps=fps, smooth_win=5, view=view_name)
            }

        res_frontal   = _analyze_uploaded(file_frontal, "frontal")
        res_sagittal  = _analyze_uploaded(file_sagittal, "sagittal")
        res_posterior = _analyze_uploaded(file_posterior, "posterior")

        if any(x is not None for x in [res_frontal, res_sagittal, res_posterior]):
            st.subheader("联合结果（自动择优的关键指标）")
            final_notes = []

            # 时空/对称性：优先侧视
            spatio_df = None
            pick = res_sagittal or res_frontal or res_posterior
            if pick:
                _, _, _, spatio_df = pick['results']
            if spatio_df is not None and not spatio_df.empty:
                st.markdown("**时空参数/对称性（优先侧视）**")
                st.dataframe(spatio_df, use_container_width=True)

            # 足部俯仰（侧视）
            if res_sagittal:
                ang_df, _, _, _ = res_sagittal['results']
                cols = [c for c in ["左足俯仰","右足俯仰"] if c in ang_df.columns]
                if cols:
                    pitch_mean = ang_df[cols].mean().to_dict()
                    final_notes.append("侧视足部俯仰（°）： " + "，".join([f"{k} {v:.2f}" for k,v in pitch_mean.items()]))

            # 后足内外翻（正/后视）
            ev_df = None
            for res in [res_frontal, res_posterior]:
                if res:
                    ang_df, _, _, _ = res['results']
                    cols = [c for c in ["左后足内外翻(近似)","右后足内外翻(近似)"] if c in ang_df.columns]
                    if cols:
                        ev_df = ang_df[cols]; break
            if ev_df is not None:
                ev_mean = ev_df.mean().to_dict()
                final_notes.append("额状面后足内外翻（°）： " + "，".join([f"{k} {v:.2f}" for k,v in ev_mean.items()]))

            if final_notes:
                st.markdown("**综合要点**")
                st.markdown("\n".join([f"- {t}" for t in final_notes]))
            else:
                st.info("已分析上传视频，但未提取到可汇总的关键指标。请确认画面包含完整下肢且清晰。")

            # 缓存到会话，供报告使用
            st.session_state['multi'] = {
                'frontal': res_frontal, 'sagittal': res_sagittal, 'posterior': res_posterior,
                'notes': final_notes, 'spatio_df': spatio_df
            }

        st.markdown("---")

        # ================== 一键生成中文报告（PDF / Word） ==================
        st.header("一键生成中文报告（PDF / Word）")
        st.caption("报告包含：关键指标摘要、角度曲线图、HS/TO 附近多视角对比图（若可用）。")

        if st.button("生成报告"):
            figures: List[Path] = []
            summary_lines: List[str] = []

            # 汇总“单视角”结果（若存在）
            if 'single' in st.session_state:
                s = st.session_state['single']
                angles_df = s['angles_df']; events_df = s['events_df']; spatio_df = s['spatio_df']
                # 保存曲线图
                fig1 = REPORT_DIR / "角度曲线_单视角.png"
                save_angle_plot(angles_df, events_df, fig1, title="关节角度曲线（单视角）")
                figures.append(fig1)
                # 截图对比
                snap1 = REPORT_DIR / "事件对比_单视角.png"
                extract_event_snapshots(s['path'], events_df, snap1, label="单视角")
                if snap1.exists(): figures.append(snap1)
                # 摘要
                if spatio_df is not None and not spatio_df.empty:
                    for k, v in spatio_df.iloc[0].to_dict().items():
                        try: summary_lines.append(f"{k}：{v:.3f}")
                        except Exception: summary_lines.append(f"{k}：{v}")

            # 汇总“多视角”结果（若存在）
            if 'multi' in st.session_state:
                m = st.session_state['multi']
                for name, res in [('正面', 'frontal'), ('侧面', 'sagittal'), ('后面', 'posterior')]:
                    item = m.get(res)
                    if not item: 
                        continue
                    ang_df, ev_df, _, _ = item['results']
                    # 角度图
                    figp = REPORT_DIR / f"角度曲线_{name}.png"
                    save_angle_plot(ang_df, ev_df, figp, title=f"关节角度曲线（{name}）")
                    figures.append(figp)
                    # 事件对比图
                    snapp = REPORT_DIR / f"事件对比_{name}.png"
                    extract_event_snapshots(item['path'], ev_df, snapp, label=name)
                    if snapp.exists(): figures.append(snapp)
                # 综合要点
                if m.get('notes'):
                    summary_lines.extend(m['notes'])
                # 时空/对称性
                sp = m.get('spatio_df')
                if sp is not None and not sp.empty:
                    for k, v in sp.iloc[0].to_dict().items():
                        try: summary_lines.append(f"{k}：{v:.3f}")
                        except Exception: summary_lines.append(f"{k}：{v}")

            # 生成 DOCX 与 PDF
            docx_path = REPORT_DIR / f"步态分析报告_{uuid.uuid4().hex[:8]}.docx"
            pdf_path  = REPORT_DIR / f"步态分析报告_{uuid.uuid4().hex[:8]}.pdf"

            title = "步态分析报告"
            author = "Aarron-东"

            generate_word_report(title, author, summary_lines, figures, docx_path)
            generate_pdf_report(title, author, summary_lines, figures, pdf_path)

            # 提供下载（Streamlit 官方推荐用法）
            st.success("报告已生成。")
            if docx_path.exists():
                with open(docx_path, "rb") as f:
                    st.download_button("下载 Word 报告（.docx）", f, file_name=docx_path.name, mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            if pdf_path.exists():
                with open(pdf_path, "rb") as f:
                    st.download_button("下载 PDF 报告（.pdf）", f, file_name=pdf_path.name, mime="application/pdf")
        # st.download_button 用法。 :contentReference[oaicite:7]{index=7}


if __name__ == "__main__":
    app = StreamlitApp()
