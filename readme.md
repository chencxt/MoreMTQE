<p align="center">
  <img src="docs/images/moremtqe-logo.svg" alt="MoreMTQE logo: reference-free MT quality estimation, MCP ready" width="460">
</p>

# MoreMTQE：更易用的机器翻译质量评估（Machine Translation Quality Estimation）方案

<p align="center">
  <strong>🤖 AI Agent 友好 · 🔌 可直接对接 MCP 服务接口 · 💾 8G 内存机器即可运行</strong><br>
  <sub>🚀 无参考机器翻译 QE · 🎯 COMETKiwi + MetricX-24 双模型独立判定 · 🧩 CLI / MCP / WebUI / Python API</sub>
</p>

> 🤖 **AI Agent 友好，可直接对接 MCP 服务接口！**
>
> 💾 **8G 内存机器即可运行！** 自动检测并选择可用加速器，无可用 GPU 时自动回退 CPU。
>
> MoreMTQE 内置完整的 **MCP（Model Context Protocol）服务端**，提供 8 个可直接调用的工具；默认以 **Streamable HTTP** 监听 `0.0.0.0:13579`，**本机 `127.0.0.1` 与局域网可同时访问**（stdio 仅作为旧客户端兼容模式保留）。CLI 与 MCP 共用同一套操作和 JSON 返回结构，可直接接入 AI Agent、自动化流水线或人工工作流。

MoreMTQE 使用 **无参考双模型** 进行机器翻译质量估计（QE），不需要参考译文：

- **COMETKiwi**：`Unbabel/wmt22-cometkiwi-da`，输出 `score-COMET`（翻译准确度/质量分数，量程 0～1，常用 0.65～0.95；越高越好）
- **MetricX-24**：`google/metricx-24-hybrid-large-v2p6-bfloat16`，评估翻译错误率，输出归一化后的 `score-MetricX`（原始误差分数 `M` 按 `S_M = 1 - M/25` 归一化，量程 0～1，常用 0.68～1.0；越高越好）

两个模型独立判定（Dual-Metric Gating），不做加权平均，每次同时判定两套阈值：

| 档位 | `score-COMET` | `score-MetricX`（归一化） | 等价 MetricX 原始误差 `M` |
| --- | --- | --- | --- |
| qualified（合格） | `>= 0.75` | `>= 0.80` | `<= 5.0` |
| excellent（优秀） | `>= 0.85` | `>= 0.90` | `<= 2.5` |

- 每套阈值对独立判定：两项都通过 → `PASS`；仅一项未通过 → `WARNING`（`failed_metrics` 标明失败项）；两项都未通过 → `FAIL`。
- 单句综合状态：excellent `PASS` → `EXCELLENT`；否则 qualified `PASS` → `QUALIFIED`；否则沿用 qualified 的 `WARNING` / `FAIL`。
- 阈值仅作调试后门，默认值一般保持不变；两个指标的阈值均支持 `0～1` 或 `0～100` 百分比写法。

## 🖼️ 实际评估案例

<p align="center">
  <img src="docs/images/2027-01-01_215219.png" alt="MoreMTQE 实际评估截图：通过 CLI 对两个译文进行 COMET 与 MetricX 双模型评估并选出更优译文" width="900">
</p>

<p align="center">
  <sub>📸 实测截图：调用本工程 CLI 对两个候选译文进行 COMET + MetricX 双模型评估，并依据指标选出更优译文；CLI 与 MCP 使用同一套评分与判定逻辑。</sub>
</p>

## 📊 评分与判定说明

### 指标与数学模型

- **COMETKiwi**：参考无关的翻译质量估计模型，`score-COMET` 越高越好，量程 0～1，常用 0.65～0.95。
- **MetricX-24**：模型直接输出原始误差回归分数 `M`（模型裁剪范围 0～25，越低越好）；本项目统一按 `S_M = 1 - M/25` 归一化为 `score-MetricX`（越高越好，量程 0～1，常用 0.68～1.0），并在返回元数据中保留 `normalization: "1 - M/25"`。
- 除双模型判定外，结果还保留 COMET 辅助标记 `below_interval`（`score-COMET < 平均值 - 总体标准差`），用于发现相对低分句。

<p align="center">
  <img src="docs/images/eval-score-model-normalized.png" alt="归一化后的双阈值判定区域：横轴 COMETKiwi、纵轴 MetricX 归一化分数，标出 qualified 与 excellent 两对阈值" width="780">
</p>

<p align="center">
  <sub>📐 归一化双阈值判定区域：横轴 <code>score-COMET</code>、纵轴 <code>score-MetricX</code>（<code>S_M = 1 - M/25</code>，均为越高越好）；分别标出 qualified（C≥0.75、S_M≥0.80）与 excellent（C≥0.85、S_M≥0.90）两对阈值，右侧副轴为等价原始误差 M。</sub>
</p>

- 每套阈值对都独立记录通过/未通过项，单句结果同时保留 `qualified` 与 `excellent` 子对象，并附带英文 `interpretation` 字段解释判定档位。
- ⚠️ 最终得分与判定**仅供参考**：`WARNING` / `FAIL` 只表示存在问题的概率较高，不代表译文一定有错；`EXCELLENT` / `QUALIFIED` 也不代表完全没有问题，请结合人工检查综合判断。

## 🧭 项目结构

```text
.
├── src/moremtqe/
│   ├── setup.py                # 统一环境配置：PyTorch 后端、模型下载、设备选择
│   ├── config.py               # 默认阈值、模型路径与环境变量
│   ├── formatting.py           # Origin/Translation 文本 -> JSON
│   ├── comet_metric.py         # COMETKiwi 无参考评分
│   ├── metricx_metric.py       # MetricX-24 无参考评分与 S_M=1-M/25 归一化
│   ├── metricx_modeling.py     # MetricX-24 MT5ForRegression 模型头
│   ├── scoring.py              # 双模型独立判定（qualified/excellent）与统计
│   ├── pipeline.py             # 端到端评估流程
│   ├── service.py              # CLI 与 MCP 共用的统一操作与返回结构
│   ├── cli.py                  # 命令行入口 (moremtqe)
│   ├── mcp_server.py           # MCP 服务端 (moremtqe-mcp，默认 Streamable HTTP)
│   └── webui.py                # Gradio WebUI
├── scripts/
│   ├── windows/start.ps1       # Windows 一键启动
│   ├── unix/start.sh           # Linux / macOS 一键启动
│   └── compat/                 # 旧入口兼容层
├── docs/images/                # README 图片与示意图
├── examples/example.json       # 示例输入 JSON
├── tests/                      # pytest 单元测试
├── Origin.txt / Translation.txt
└── outputINFO.json             # 默认评估输出示例
```

## 🚀 快速开始

### ⚙️ 环境与模型自动配置

在仓库根目录执行：

```bash
uv sync --inexact --no-install-package torch
python -m moremtqe.setup
```

`moremtqe.setup` 会自动完成：

- 检测操作系统、Python、显卡/驱动/计算能力，选择并安装合适的最新版 PyTorch 后端（NVIDIA CUDA、AMD ROCm、Intel XPU、Apple MPS 或 CPU 回退）；
- 先尝试官方源，失败后自动切换国内镜像（PyPI 镜像与 PyTorch wheel 镜像）；网络失败或中途取消时保留原有可用环境；
- 将 PyTorch 安装到工程目录的独立目录 `.moremtqe/torch/backends/<id>`，自检通过后清理项目 `.venv` 中残留的 `torch` 和旧后端；
- 检查并自动下载缺失的 COMET、MetricX 模型权重与分词器到工程目录 `models/`。

常用管理命令：

```bash
python -m moremtqe.setup --status                  # 查看 PyTorch 与模型状态（JSON）
python -m moremtqe.setup --force                   # 重新检测并安装推荐 PyTorch 后端
python -m moremtqe.setup --profile cpu             # 指定 CPU 后端
python -m moremtqe.setup --torch-version 2.14.1    # 指定 PyTorch 版本（默认最新可用）
python -m moremtqe.setup --skip-models             # 本次不检查/下载模型
python -m moremtqe.setup --non-interactive         # 跳过询问，自动选择推荐项
```

> 首次配置后建议使用 `uv run --no-sync moremtqe ...` 或 `.venv` 内的 Python 运行，避免 `uv run` 同步时又把 CPU 版 `torch` 装回 `.venv`。

### 🪟 Windows 一键启动

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1
```

脚本会引导选择 uv 安装目录，写入当前用户的 uv 相关环境变量，同步依赖后调用 `moremtqe.setup`，最后启动 WebUI。旧的 `START_Windows.bat` 已淘汰。

```powershell
# 直接指定 uv 安装/数据根目录并启动 WebUI
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -UvHome D:\Tools\uv

# 仅配置 uv 环境 / 仅本次会话生效 / 高级配置
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -ConfigureOnly
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -NoPersist
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -TorchProfile cpu
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -SkipModels -SkipSetup
```

### 🐧 Linux / macOS 一键启动

```bash
bash scripts/unix/start.sh
```

脚本会配置 uv（官方安装失败时自动切换镜像）、同步依赖、调用 `moremtqe.setup` 配置 PyTorch 与模型，然后启动 WebUI。

```bash
bash scripts/unix/start.sh --uv-home ~/.local/share/uv
bash scripts/unix/start.sh --non-interactive
bash scripts/unix/start.sh --torch-profile cpu
bash scripts/unix/start.sh --skip-models --skip-setup
```

### 🔧 常用运行命令

```bash
# 下载模型（默认优先 hf-mirror.com，失败自动回退 huggingface.co）
uv run moremtqe download
uv run moremtqe download --models comet,metricx    # all | comet | metricx | tokenizer
uv run moremtqe download --no-mirror

# 格式化 Origin.txt + Translation.txt -> formatted_translations.json
uv run moremtqe format

# 端到端 COMET + MetricX 评估（默认输出 outputINFO.json，stdout 为统一 JSON）
uv run moremtqe evaluate
uv run moremtqe evaluate --input examples/example.json --output outputINFO.json
uv run moremtqe evaluate --origin Origin.txt --translation Translation.txt
uv run moremtqe evaluate --origin-text "你好" --translation-text "Hello"

# 单独指标评分 / 分析已有结果
uv run moremtqe score-comet --input examples/example.json
uv run moremtqe score-metricx --input examples/example.json
uv run moremtqe analyze --input outputINFO.json
uv run moremtqe read-results --input outputINFO.json

# 启动 Gradio WebUI（默认 http://127.0.0.1:7860）/ MCP HTTP 服务（默认 0.0.0.0:13579）/ 查看配置
uv run moremtqe ui
uv run moremtqe mcp
uv run moremtqe info
```

所有 CLI 数据命令都在 stdout 输出**纯 JSON**，字段与对应 MCP 工具一致；错误和运行日志走 stderr，便于 `json.loads(stdout)` 直接解析。

### 📦 模型文件

模型权重与分词器默认下载到工程目录 `models/`（不是 C 盘 `~/.cache/huggingface`），全部支持环境变量覆盖：

| 内容 | 模型 | 默认目录 | 环境变量 |
| --- | --- | --- | --- |
| COMET | `Unbabel/wmt22-cometkiwi-da` | `./models/wmt22-cometkiwi-da` | `MOREMTQE_COMET_MODEL` |
| MetricX | `google/metricx-24-hybrid-large-v2p6-bfloat16` | `./models/metricx-24-hybrid-large-v2p6-bfloat16` | `MOREMTQE_METRICX_MODEL` |
| MetricX 分词器 | `google/mt5-xl`（仅分词器文件，约 4MB） | `./models/mt5-xl` | `MOREMTQE_METRICX_TOKENIZER` |

- 下载默认优先 `https://hf-mirror.com`，失败自动回退 `https://huggingface.co`；可用 `--endpoint` / `MOREMTQE_DOWNLOAD_ENDPOINT` / `HF_ENDPOINT` 指定端点。
- 首次评估缺少模型文件时也会自动下载到 `models/`。

## 🔌 CLI / MCP 统一接口

CLI 与 MCP 共用 `src/moremtqe/service.py` 的同一套操作和 JSON 返回结构；CLI 还提供与 MCP 同名的隐藏别名（下划线或连字符形式）。

| MCP 工具 | CLI 命令 | 作用 | 需模型 |
| --- | --- | --- | --- |
| `moremtqe_info` | `moremtqe info` | 查看版本、默认阈值、模型路径、元数据与工具列表 | 否 |
| `download_models` | `moremtqe download` | 下载模型到工程目录 `models/` | 否（需联网） |
| `format_translations` | `moremtqe format` | 原文/译文文本或文件转 MoreMTQE JSON | 否 |
| `evaluate_translations` | `moremtqe evaluate` | 端到端 COMET + MetricX 评估与双档判定 | 是 |
| `score_comet` | `moremtqe score-comet` | 单独计算 COMET | 是 |
| `score_metricx` | `moremtqe score-metricx` | 单独计算归一化 MetricX | 是 |
| `analyze_scores` | `moremtqe analyze` | 对已有评分做双档判定与统计 | 否 |
| `read_results` | `moremtqe read-results` | 读取 `outputINFO.json` 等结果文件 | 否 |

- 输入来源均支持：内联 `translations`、内联 `origin_text` + `translation_text`、文本文件 `origin_file` + `translation_file`、JSON 输入文件 `input_file`（CLI 对应 `--translations-json` / `--origin-text` + `--translation-text` / `--origin` + `--translation` / `--input`）。
- 阈值参数同名：`pass_threshold`、`metricx_threshold`、`excellent_pass_threshold`、`excellent_metricx_threshold`；CLI 也保留旧参数 `--pass-threshold` / `--metricx-threshold`。
- `evaluate_translations` 支持 `include_items`（CLI：`--include-items/--no-items`）；默认不写文件，传 `output_file` 才落盘。

## 🤖 MCP 服务

服务端启动时不加载模型，首次调用评分工具时才懒加载并缓存 COMET / MetricX（进程内复用）。

### 🚚 传输方式

默认使用 **Streamable HTTP**，监听 `0.0.0.0:13579`，同一个服务同时接受本机 `127.0.0.1` 与局域网地址访问：

```bash
# 默认：Streamable HTTP，本机与局域网同时可访问
uv run moremtqe mcp
uv run moremtqe-mcp

# 仅本机访问 / 修改端口
uv run moremtqe mcp --host 127.0.0.1 --port 13579

# 兼容旧客户端：本地 stdio（非默认）
uv run moremtqe mcp --transport stdio
```

- 本机端点：`http://127.0.0.1:13579/mcp`
- 局域网端点：`http://<本机局域网IP>:13579/mcp`
- 也支持 `--transport sse`；局域网访问需在系统防火墙放行对应 TCP 端口（默认 `13579`）。
- 服务默认无鉴权，请仅在可信局域网中使用，或改用 `--host 127.0.0.1` 限制为本机访问。

客户端配置示例（默认 Streamable HTTP）：

```json
{
  "mcpServers": {
    "moremtqe": {
      "url": "http://127.0.0.1:13579/mcp"
    }
  }
}
```

局域网客户端将 `url` 改为 `http://<主机局域网IP>:13579/mcp`。旧客户端如需本地 stdio 兼容模式：

```json
{
  "mcpServers": {
    "moremtqe": {
      "command": "uv",
      "args": [
        "--directory",
        "F:/CodeWorkspace/Python/MoreMTQE",
        "run",
        "moremtqe-mcp",
        "--transport",
        "stdio"
      ]
    }
  }
}
```

调用示例：

```json
{
  "translations": [
    {"original": "Hello, world!", "translation": "你好，世界！"}
  ],
  "pass_threshold": 0.75,
  "metricx_threshold": 0.80,
  "excellent_pass_threshold": 0.85,
  "excellent_metricx_threshold": 0.90
}
```

返回主要字段：`metric`、`mode`、`count`、`thresholds`、`metrics`、各档计数、`output_file`、`analysis`（含每条 `status`、`qualified`、`excellent`、`interpretation`）以及可选的 `translations`。

- `evaluate_translations` 每条结果包含 `score-COMET`、`score-MetricX` 与英文 `interpretation`：
  - `EXCELLENT`：`Great job! Translation meets the excellent thresholds.`
  - `QUALIFIED`：`Not bad - translation meets the qualified thresholds.`
  - `WARNING` / `FAIL`：提示低分只表示问题概率较高，并非确认错误。
- 默认模型目录相对仓库根 `models/` 解析，MCP 服务从其他目录启动也能找到模型。
- 旧版仅含 `score-COMET` 的结果文件仍可用于 `analyze_scores`，但会标记 `metricx_enabled: false`。

## 📚 模型与论文引用

本项目仅调用公开模型权重进行研究与工程应用，模型权重、论文及相关商标归原作者所有；使用相关模型或结果时请遵循对应模型页面的许可，并引用以下论文：

- **COMETKiwi** — `Unbabel/wmt22-cometkiwi-da` · [模型页面](https://huggingface.co/Unbabel/wmt22-cometkiwi-da)
  - Rei, R., Treviso, M., Guerreiro, N. M., Zerva, C., Farinha, A. C., Maroti, C., C. de Souza, J. G., Glushkova, T., Alves, D., Coheur, L., Lavie, A., & Martins, A. F. T. (2022). *CometKiwi: IST-Unbabel 2022 Submission for the Quality Estimation Shared Task*. Proceedings of the Seventh Conference on Machine Translation (WMT), 634–645. [ACL Anthology](https://aclanthology.org/2022.wmt-1.60/) · [DOI](https://doi.org/10.18653/v1/2022.wmt-1.60) · [arXiv](https://arxiv.org/abs/2209.06243)
- **MetricX-24** — `google/metricx-24-hybrid-large-v2p6-bfloat16` · [模型页面](https://huggingface.co/google/metricx-24-hybrid-large-v2p6-bfloat16)
  - Juraska, J., Deutsch, D., Finkelstein, M., & Freitag, M. (2024). *MetricX-24: The Google Submission to the WMT 2024 Metrics Shared Task*. Proceedings of the Ninth Conference on Machine Translation (WMT), 492–504. [ACL Anthology](https://aclanthology.org/2024.wmt-1.35/) · [DOI](https://doi.org/10.18653/v1/2024.wmt-1.35) · [arXiv](https://arxiv.org/abs/2410.03983)

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{rei-etal-2022-cometkiwi,
    title = "{C}omet{K}iwi: {IST}-Unbabel 2022 Submission for the Quality Estimation Shared Task",
    author = "Rei, Ricardo and Treviso, Marcos and Guerreiro, Nuno M. and Zerva, Chrysoula and
      Farinha, Ana C and Maroti, Christine and C. de Souza, Jos{\'e} G. and Glushkova, Taisiya and
      Alves, Duarte and Coheur, Luisa and Lavie, Alon and Martins, Andr{\'e} F. T.",
    booktitle = "Proceedings of the Seventh Conference on Machine Translation ({WMT})",
    month = dec,
    year = "2022",
    address = "Abu Dhabi, United Arab Emirates (Hybrid)",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2022.wmt-1.60/",
    doi = "10.18653/v1/2022.wmt-1.60",
    pages = "634--645"
}

@inproceedings{juraska-etal-2024-metricx,
    title = "{M}etric{X}-24: The {G}oogle Submission to the {WMT} 2024 Metrics Shared Task",
    author = "Juraska, Juraj and Deutsch, Daniel and Finkelstein, Mara and Freitag, Markus",
    booktitle = "Proceedings of the Ninth Conference on Machine Translation",
    month = nov,
    year = "2024",
    address = "Miami, Florida, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.wmt-1.35/",
    doi = "10.18653/v1/2024.wmt-1.35",
    pages = "492--504"
}
```

</details>
