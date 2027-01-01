"""Gradio WebUI for MoreMTQE (reference-free COMET + MetricX dual-metric QE)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import gradio as gr
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from moremtqe.config import (
    DEFAULT_COMET_MODEL,
    DEFAULT_EXCELLENT_METRICX_THRESHOLD,
    DEFAULT_EXCELLENT_PASS_THRESHOLD,
    DEFAULT_METRICX_MODEL,
    DEFAULT_METRICX_THRESHOLD,
    DEFAULT_PASS_THRESHOLD,
    get_settings,
    resolve_path,
)
from moremtqe.formatting import format_to_json
from moremtqe.pipeline import process_similarity_and_scores
from moremtqe.scoring import analyze_scores

_STATUS_COLORS = {
    "EXCELLENT": "blue",
    "QUALIFIED": "green",
    "WARNING": "orange",
    "FAIL": "red",
}


def _data_file(file_name: str = "outputINFO.json") -> Path:
    """Resolve an input file against the data dir, cwd, then project root."""
    candidate = get_settings().data_dir / file_name
    if candidate.exists():
        return candidate
    return resolve_path(file_name)


def load_data(file_name: str = "outputINFO.json") -> list[dict[str, Any]]:
    with open(_data_file(file_name), encoding="utf-8") as file:
        data = json.load(file)
    return data["translations"]


def _analyze_loaded(
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    metricx_threshold: float = DEFAULT_METRICX_THRESHOLD,
    excellent_pass_threshold: float = DEFAULT_EXCELLENT_PASS_THRESHOLD,
    excellent_metricx_threshold: float = DEFAULT_EXCELLENT_METRICX_THRESHOLD,
) -> dict[str, Any]:
    data = load_data()
    return analyze_scores(
        data,
        pass_threshold=pass_threshold,
        metricx_threshold=metricx_threshold,
        excellent_pass_threshold=excellent_pass_threshold,
        excellent_metricx_threshold=excellent_metricx_threshold,
        include_items=True,
    )


def get_failed_data(
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    metricx_threshold: float = DEFAULT_METRICX_THRESHOLD,
    excellent_pass_threshold: float = DEFAULT_EXCELLENT_PASS_THRESHOLD,
    excellent_metricx_threshold: float = DEFAULT_EXCELLENT_METRICX_THRESHOLD,
) -> str:
    analysis = _analyze_loaded(
        pass_threshold,
        metricx_threshold,
        excellent_pass_threshold,
        excellent_metricx_threshold,
    )
    qualified_thresholds = analysis["thresholds"]["qualified"]
    excellent_thresholds = analysis["thresholds"]["excellent"]
    comet_threshold = qualified_thresholds["pass_threshold"]
    metricx_limit = qualified_thresholds["metricx_threshold"]
    excellent_comet = excellent_thresholds["pass_threshold"]
    excellent_metricx = excellent_thresholds["metricx_threshold"]
    items = analysis.get("items", [])
    non_passed = [item for item in items if item.get("status") in ("WARNING", "FAIL")]
    qualified_only_count = max(analysis["qualified_count"] - analysis["excellent_count"], 0)

    summary = (
        "<p style='color: #333; padding: 8px 0;'>"
        f"共 {analysis['count']} 条：EXCELLENT {analysis['excellent_count']}，"
        f"QUALIFIED {qualified_only_count}，"
        f"WARNING {analysis['warning_count']}，FAIL {analysis['failed_count']} "
        f"（qualified: COMET >= {comet_threshold:.2f} 且 MetricX >= {metricx_limit:.2f}；"
        f"excellent: COMET >= {excellent_comet:.2f} 且 MetricX >= {excellent_metricx:.2f}）"
        "</p>"
    )
    if not analysis.get("metricx_enabled", True):
        summary += (
            "<p style='color: #b45309;'>当前结果文件是旧版仅 COMET 数据，缺少 score-MetricX；"
            "请重新运行评估以获得双模型判定。</p>"
        )

    if not non_passed:
        if analysis["count"] and analysis["excellent_count"] == analysis["count"]:
            detail = (
                f"所有数据点均为 EXCELLENT（COMET >= {excellent_comet:.2f} 且 "
                f"MetricX >= {excellent_metricx:.2f}）"
            )
        elif analysis["count"]:
            detail = (
                f"所有数据点均达到 QUALIFIED 及以上（无 WARNING/FAIL；qualified: "
                f"COMET >= {comet_threshold:.2f} 且 MetricX >= {metricx_limit:.2f}）"
            )
        else:
            detail = "暂无数据"
        return (
            summary
            + "<p style='text-align: center; color: #666; padding: 20px;'>"
            f"{detail}</p>"
        )

    rows = []
    for item in non_passed:
        metricx_value = item.get("score-MetricX")
        metricx_text = f"{metricx_value:.4f}" if metricx_value is not None else "—"
        qualified_status = item.get("qualified", {}).get("status", "—")
        excellent_status = item.get("excellent", {}).get("status", "—")
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('num')))}</td>"
            f"<td>{html.escape(str(item.get('status')))}</td>"
            f"<td>{html.escape(str(qualified_status))}</td>"
            f"<td>{html.escape(str(excellent_status))}</td>"
            f"<td>{item['score-COMET']:.4f}</td>"
            f"<td>{metricx_text}</td>"
            f"<td>{html.escape(str(item.get('message', '')))}</td>"
            "</tr>"
        )
    return f"""
    <style>
    table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
    th {{ background-color: #f2f2f2; color: #333; }}
    tr:nth-child(even) {{ background-color: #f9f9f9; }}
    tr:hover {{ background-color: #f5f5f5; }}
    </style>
    {summary}
    <table>
        <tr><th>行号</th><th>综合状态</th><th>qualified</th><th>excellent</th><th>COMET 得分</th><th>MetricX 得分</th><th>说明</th></tr>
        {"".join(rows)}
    </table>
    """


def create_chart(
    bar_spacing: float,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    metricx_threshold: float = DEFAULT_METRICX_THRESHOLD,
    excellent_pass_threshold: float = DEFAULT_EXCELLENT_PASS_THRESHOLD,
    excellent_metricx_threshold: float = DEFAULT_EXCELLENT_METRICX_THRESHOLD,
) -> go.Figure:
    analysis = _analyze_loaded(
        pass_threshold,
        metricx_threshold,
        excellent_pass_threshold,
        excellent_metricx_threshold,
    )
    items = analysis.get("items", [])
    nums = [item["num"] for item in items]
    comet_scores = [item["score-COMET"] for item in items]
    statuses = [item.get("status", "QUALIFIED") for item in items]
    colors = [_STATUS_COLORS.get(status, "gray") for status in statuses]
    qualified_thresholds = analysis["thresholds"]["qualified"]
    excellent_thresholds = analysis["thresholds"]["excellent"]
    comet_threshold = qualified_thresholds["pass_threshold"]
    metricx_limit = qualified_thresholds["metricx_threshold"]
    excellent_comet = excellent_thresholds["pass_threshold"]
    excellent_metricx = excellent_thresholds["metricx_threshold"]
    metricx_enabled = analysis.get("metricx_enabled", True)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=(
            "COMET (range 0-1, typical 0.65-0.95, higher is better) — "
            "EXCELLENT: blue / QUALIFIED: green / WARNING: orange / FAIL: red",
            "MetricX normalized score S_M = 1 - M/25 (range 0-1, typical 0.68-1.0, higher is better) — "
            "EXCELLENT: blue / QUALIFIED: green / WARNING: orange / FAIL: red",
        ),
        vertical_spacing=0.16,
    )

    fig.add_trace(
        go.Bar(
            x=nums,
            y=comet_scores,
            name="COMET Score",
            marker=dict(color=colors),
            width=bar_spacing,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=nums,
            y=comet_scores,
            mode="lines+markers",
            name="COMET Score Line",
            line=dict(color="rgba(255,165,0,0.8)", dash="dash"),
            marker=dict(size=7),
        ),
        row=1,
        col=1,
    )

    mean_score = analysis["mean_score"]
    lower_bound = analysis["lower_bound"]
    upper_bound = analysis["upper_bound"]
    if nums:
        for value, color, label in (
            (comet_threshold, "red", "COMET Qualified Threshold"),
            (excellent_comet, "darkred", "COMET Excellent Threshold"),
            (mean_score, "purple", "COMET Mean"),
            (lower_bound, "gray", "COMET Mean - Std"),
            (upper_bound, "gray", "COMET Mean + Std"),
        ):
            fig.add_shape(
                type="line",
                x0=min(nums),
                x1=max(nums),
                y0=value,
                y1=value,
                line=dict(color=color, dash="dash"),
                name=label,
                row=1,
                col=1,
            )

    if metricx_enabled:
        metricx_scores = [item["score-MetricX"] for item in items]
        fig.add_trace(
            go.Bar(
                x=nums,
                y=metricx_scores,
                name="MetricX Score (higher is better)",
                marker=dict(color=colors),
                width=bar_spacing,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=nums,
                y=metricx_scores,
                mode="lines+markers",
                name="MetricX Score Line",
                line=dict(color="rgba(128,0,128,0.8)", dash="dash"),
                marker=dict(size=7),
            ),
            row=2,
            col=1,
        )
        if nums:
            for value, color, label in (
                (metricx_limit, "red", "MetricX Qualified Threshold"),
                (excellent_metricx, "darkred", "MetricX Excellent Threshold"),
            ):
                fig.add_shape(
                    type="line",
                    x0=min(nums),
                    x1=max(nums),
                    y0=value,
                    y1=value,
                    line=dict(color=color, dash="dash"),
                    name=label,
                    row=2,
                    col=1,
                )
    else:
        fig.add_annotation(
            text="旧版结果缺少 score-MetricX，请重新运行评估",
            xref="x2 domain",
            yref="y2 domain",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color="#b45309", size=14),
            row=2,
            col=1,
        )

    fig.update_layout(
        title="Interactive COMET + MetricX Scores Chart",
        xaxis_title="Translation Number",
        xaxis2_title="Translation Number",
        yaxis_title="COMET Score",
        yaxis2_title="MetricX Normalized Score",
        legend_title="Legend",
        template="plotly_white",
        height=750,
    )
    return fig


def display_chart(
    bar_spacing: float,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    metricx_threshold: float = DEFAULT_METRICX_THRESHOLD,
    excellent_pass_threshold: float = DEFAULT_EXCELLENT_PASS_THRESHOLD,
    excellent_metricx_threshold: float = DEFAULT_EXCELLENT_METRICX_THRESHOLD,
):
    return (
        create_chart(
            bar_spacing,
            pass_threshold,
            metricx_threshold,
            excellent_pass_threshold,
            excellent_metricx_threshold,
        ),
        get_failed_data(
            pass_threshold,
            metricx_threshold,
            excellent_pass_threshold,
            excellent_metricx_threshold,
        ),
    )


def build_demo() -> gr.Blocks:
    settings = get_settings()
    comet_default = settings.comet_model if Path(settings.comet_model).exists() else DEFAULT_COMET_MODEL
    metricx_default = (
        settings.metricx_model
        if Path(settings.metricx_model).exists()
        else DEFAULT_METRICX_MODEL
    )

    with gr.Blocks() as demo:
        with gr.Tab("翻译得分统计(读取outputINFO.json文件)"):
            with gr.Column():
                pass_threshold_slider = gr.Slider(
                    0, 1, step=0.05, value=DEFAULT_PASS_THRESHOLD,
                    label="COMET Qualified Threshold: score-COMET >= 阈值才达到合格（默认0.75，即75%，调试用）",
                )
                metricx_threshold_slider = gr.Slider(
                    0, 1, step=0.05, value=DEFAULT_METRICX_THRESHOLD,
                    label="MetricX Qualified Threshold: score-MetricX >= 阈值才达到合格（默认0.80，越高越好；S_M = 1 - M/25，等价原始误差 M <= 5.0）",
                )
                excellent_pass_threshold_slider = gr.Slider(
                    0, 1, step=0.05, value=DEFAULT_EXCELLENT_PASS_THRESHOLD,
                    label="COMET Excellent Threshold: score-COMET >= 阈值才达到优秀（默认0.85，即85%）",
                )
                excellent_metricx_threshold_slider = gr.Slider(
                    0, 1, step=0.05, value=DEFAULT_EXCELLENT_METRICX_THRESHOLD,
                    label="MetricX Excellent Threshold: score-MetricX >= 阈值才达到优秀（默认0.90，越高越好；S_M = 1 - M/25，等价原始误差 M <= 2.5）",
                )
                bar_spacing_slider = gr.Slider(
                    0.1, 1, step=0.1, value=0.4,
                    label="Bar Spacing: 柱状图粗细调节，但您的所有数据均存储于outputINFO.json文件中，这里只是显示和统计",
                )
            with gr.Column():
                gr.Textbox(
                    label="更多机器翻译质量评估-MoreMTQE-TIPs",
                    value=(
                        "1、每次同时判定两套阈值：qualified（合格）= COMET score-COMET >= 0.75 且 MetricX score-MetricX >= 0.80；"
                        "excellent（优秀）= COMET >= 0.85 且 MetricX >= 0.90。\n"
                        "2、每套阈值都使用独立双模型判定：两项都通过为 PASS；仅一项未通过为 WARNING；两项都未通过为 FAIL。"
                        "综合状态：excellent 通过为 EXCELLENT；否则 qualified 通过为 QUALIFIED；否则沿用 qualified 的 WARNING / FAIL。\n"
                        "3、COMET 量程 0-1，常用范围 0.65-0.95（越高越好）；MetricX 归一化为 S_M = 1 - M/25（M 为原始误差分数），量程 0-1，常用范围 0.68-1.0（越高越好）。不做加权平均。\n"
                        "4、阈值参数仅为调试后门，默认阈值一般保持不变；最终得分仅供参考，请结合人工复核。\n"
                        "5、模型权重与分词器默认下载到工程目录 models/（优先国内镜像 hf-mirror.com），也可运行 `uv run moremtqe download` 预先下载。"
                    ),
                )
                generate_button = gr.Button("Generate Chart")
            with gr.Row():
                chart_output = gr.Plot(label="Interactive Chart")
            with gr.Row():
                table_output = gr.HTML(label="未通过/警告的数据点")
            generate_button.click(
                display_chart,
                inputs=[
                    bar_spacing_slider,
                    pass_threshold_slider,
                    metricx_threshold_slider,
                    excellent_pass_threshold_slider,
                    excellent_metricx_threshold_slider,
                ],
                outputs=[chart_output, table_output],
            )

        with gr.Tab("翻译得分计算(生成outputINFO.json文件)"):
            with gr.Row():
                with gr.Column():
                    gr.Textbox(
                        label="提示信息",
                        value=(
                            "请确保输入文件格式正确，原文命名为Origin.txt，译文命名为Translation.txt，"
                            "放在项目目录下\n按顺序运行后将生成outputINFO.json 文件（包含 COMET 与 MetricX 评分）。"
                        ),
                    )
                    run_button_1 = gr.Button("1、格式化 Origin.txt / Translation.txt 为 json")
                    json_file_input = gr.Textbox(label="JSON File Path: 输入json文件的路径。", value="formatted_translations.json", interactive=True)
                    output_file_input = gr.Textbox(label="Output File Path: 输出json文件的路径", value="outputINFO.json", interactive=True)
                    model_directory_input = gr.Textbox(label="COMET Model Directory: COMET模型的路径。", value=str(comet_default), interactive=True)
                    metricx_model_directory_input = gr.Textbox(
                        label="MetricX Model Directory: MetricX模型目录或HF仓库ID（首次运行会自动下载约2.5GB到工程目录 models/，优先国内镜像）。",
                        value=str(metricx_default),
                        interactive=True,
                    )
                    run_button_2 = gr.Button("2、运行 COMET + MetricX 评分并输出outputINFO.json文件")
                with gr.Column():
                    terminal_output = gr.Textbox(label="终端输出信息", lines=20)

            def run_format() -> str:
                try:
                    data = format_to_json("Origin.txt", "Translation.txt", output_file="formatted_translations.json")
                    return f"JSON file has been created successfully: formatted_translations.json\ncount={len(data['translations'])}"
                except Exception as exc:  # noqa: BLE001
                    return f"发生错误：{exc}"

            run_button_1.click(fn=run_format, inputs=[], outputs=terminal_output)
            run_button_2.click(
                fn=lambda json_file_path, output_file_path, model_directory, metricx_model_directory: process_similarity_and_scores(
                    json_file_path,
                    output_file_path,
                    model_directory,
                    metricx_model_directory,
                ),
                inputs=[
                    json_file_input,
                    output_file_input,
                    model_directory_input,
                    metricx_model_directory_input,
                ],
                outputs=terminal_output,
            )

        with gr.Tab("outputINFO.json文件查阅"):
            content_textbox = gr.Textbox(label="JSON内容显示区域", value="", lines=10, max_lines=20)
            with gr.Row():
                clear_btn = gr.Button("清空文本框")
                read_json_btn = gr.Button("读取outputINFO.json")

            def clear_textbox() -> str:
                return ""

            def read_json_content() -> str:
                try:
                    with open(_data_file("outputINFO.json"), encoding="utf-8") as file:
                        data = json.load(file)
                    return json.dumps(data, ensure_ascii=False, indent=2)
                except Exception as exc:  # noqa: BLE001
                    return f"读取文件时发生错误: {exc}"

            clear_btn.click(fn=clear_textbox, outputs=content_textbox)
            read_json_btn.click(fn=read_json_content, outputs=content_textbox)

        with gr.Tab("Information"):
            gr.Textbox(
                label="提示信息",
                value=(
                    "MoreMTQE 是一个用于评估机器翻译质量的工具，需提供一一对应的原文（Origin.txt）和译文（Translation.txt）\n"
                    "当前使用无参考双模型：COMET（wmt22-cometkiwi-da，量程 0-1，常用 0.65-0.95，越高越好）与 "
                    "MetricX-24（google/metricx-24-hybrid-large-v2p6-bfloat16，归一化 S_M = 1 - M/25，量程 0-1，常用 0.68-1.0，越高越好）\n"
                    "每次同时判定两套阈值（均采用独立双模型判定）：qualified = COMET >= 0.75 且 MetricX >= 0.80；"
                    "excellent = COMET >= 0.85 且 MetricX >= 0.90\n"
                    "综合状态：excellent 通过为 EXCELLENT；qualified 通过但未达 excellent 为 QUALIFIED；"
                    "qualified 仅一项通过为 WARNING；两项都未通过为 FAIL；不做加权平均\n"
                    "阈值参数仅为调试后门，默认 qualified 0.75/0.80、excellent 0.85/0.90 一般保持不变；最终得分仅供参考，请结合人工复核\n"
                    "模型权重与分词器默认下载到工程目录 models/（优先国内镜像 hf-mirror.com），也可运行 uv run moremtqe download 预先下载\n"
                    "在终端界面Ctrl+C可以关闭gradio服务"
                ),
                lines=7,
            )
            schematic = resolve_path("docs/images/schematic.png")
            if schematic.exists():
                gr.Image(str(schematic), label="MoreMTQE-v1.1流程图")
            venn = resolve_path("docs/images/Venn.png")
            if venn.exists():
                gr.Image(str(venn), label="翻译标注点结果与实际翻译可能性维恩图")
    return demo


def launch_ui(server_name: str = "127.0.0.1", server_port: int = 7860, share: bool = False) -> None:
    import sys

    from moremtqe.setup import ensure_runtime_for_scoring

    ensure_runtime_for_scoring(stream=sys.stderr)
    demo = build_demo()
    demo.launch(server_name=server_name, server_port=server_port, share=share)


def main() -> None:
    launch_ui()
