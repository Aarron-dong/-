# -*- coding: utf-8 -*-
"""
kinematics_ui.py
================
Streamlit 可视化与导出组件（中文）：
- 顶部：左侧显示角度曲线（不会被图例遮挡），右上角显示“图解/项目名称”说明；
- 下方：节律汇总与 CSV 下载；
- 另提供“时空参数 + 对称性指数（SI/GA）”面板。
"""
import io
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import streamlit as st

# ---- 适配 macOS 中文字体显示（优先用系统自带 PingFang SC），并避免负号变方块 ----
# 依据：Matplotlib 官方关于字体家族/Unicode minus 的配置；macOS 系统字体含 PingFang SC。
# 参考：Matplotlib 文档 rcParams、Unicode minus；Apple / ChineseMac 对 PingFang 的说明。
# 这段代码在无对应字体时会自动回退到其他可用字体。
try:
    _cjk_candidates = [
        "PingFang SC",         # macOS 系统中文（简体）
        "Hiragino Sans GB",
        "Heiti SC",
        "Songti SC",
        "STHeiti",
        "Noto Sans CJK SC",    # Google 思源黑体（若已安装）
        "Arial Unicode MS",
        "SimHei",              # Windows 常见中文黑体，可作为兜底
    ]
    matplotlib.rcParams["font.sans-serif"] = _cjk_candidates + matplotlib.rcParams.get("font.sans-serif", [])
    matplotlib.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

def _plot_angles_with_events(df: pd.DataFrame, events: pd.DataFrame, title: str="关节角度曲线"):
    """绘制角度-时间曲线；不叠加图内图例，避免遮挡曲线。"""
    fig, ax = plt.subplots(figsize=(10, 5))
    # 只画存在的列
    for col in ['左髋','左膝','左踝','右髋','右膝','右踝','左足俯仰','右足俯仰','左后足内外翻(近似)','右后足内外翻(近似)']:
        if col in df.columns:
            ax.plot(df['t'], df[col], label=col)
    # 事件：以淡色竖线标注，不配文字以免遮挡
    if events is not None and len(events) > 0 and 't' in events.columns:
        for _, r in events.iterrows():
            ax.axvline(r['t'], linestyle='--', linewidth=1, alpha=0.4)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("角度 (°)")
    ax.set_title(title)
    ax.grid(True, linestyle=':', alpha=0.3)
    st.pyplot(fig)

def show_kinematics_section(angles_df: pd.DataFrame, events_df: pd.DataFrame, summary: dict):
    """角度曲线 + 事件 + CSV 下载（中文布局）"""
    # 标题去掉括号内容
    st.subheader("二维关节角度 + 步态事件")
    # 顶部两列：左图、右上角说明框（不遮挡图）
    col_plot, col_legend = st.columns([4, 1], vertical_alignment="top")
    with col_plot:
        _plot_angles_with_events(angles_df, events_df, title="关节角度曲线（含步态事件标记线）")
    with col_legend:
        st.markdown("#### 图解 / 项目名称")
        st.markdown("""
- 左髋 / 右髋（近似髋屈）  
- 左膝 / 右膝（屈曲为正）  
- 左踝 / 右踝（背屈为正）  
- 左足俯仰 / 右足俯仰（侧向可用）  
- 左后足内外翻 / 右后足内外翻（正/后视可用）  
- 竖虚线：HS/TO 事件位置  
""")
    # 下方信息区：节律汇总 + CSV 下载
    st.markdown("#### 概要与导出")
    if summary:
        pretty = []
        for k, v in summary.items():
            try:
                pretty.append(f"- {k}：{v:.3f}")
            except Exception:
                pretty.append(f"- {k}：{v}")
        st.markdown("\n".join(pretty))
    # CSV 下载按钮放在下面
    st.download_button("下载关节角度（CSV）",
                       data=angles_df.to_csv(index=False).encode('utf-8'),
                       file_name="关节角度_二维.csv", mime="text/csv")
    st.download_button("下载步态事件（CSV）",
                       data=events_df.to_csv(index=False).encode('utf-8'),
                       file_name="步态事件_HS_TO.csv", mime="text/csv")

def show_symmetry_panel(spatiotemporal_df: pd.DataFrame):
    """时空参数 + 对称性指数（SI/GA）"""
    st.subheader("时空参数与对称性指数（SI/GA）")
    if spatiotemporal_df is None or spatiotemporal_df.empty:
        st.info("未能计算出有效的时空/对称性指标（步态事件过少或关键点缺失）。")
        return
    st.dataframe(spatiotemporal_df, use_container_width=True)
    st.download_button("下载时空参数与对称性指数（CSV）",
                       data=spatiotemporal_df.to_csv(index=False).encode('utf-8'),
                       file_name="时空参数_对称性指数.csv", mime="text/csv")
