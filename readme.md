
---

# MoreMTQE：更易用的机器翻译质量评估（Machine Translation Quality Estimation）方案

MoreMTQE 是一个用于评估机器翻译质量的项目，当前使用 **无参考双模型** 进行机器翻译质量估计（QE）：

- **COMETKiwi**：`Unbabel/wmt22-cometkiwi-da`，输出 `score-COMET`（翻译准确度/质量分数，量程 0~1，常用 0.65~0.95；越高越好）
- **MetricX-24**：`google/metricx-24-hybrid-large-v2p6-bfloat16`，输出 `score-MetricX`（翻译误差分数，量程 0~25，常用 0~8；越低越好）

两个模型独立判定（Dual-Metric Gating），每次同时判定 **qualified（合格）** 与 **excellent（优秀）** 两套阈值对，不做加权平均，不做分数归一化，并开放 **MCP（Model Context Protocol）服务端** 供 AI Agent 调用。

> 默认判定规则（每次同时判定两套阈值）：
> - **qualified（合格）**：`score-COMET >= 0.75` 且 `score-MetricX <= 5.0`
> - **excellent（优秀）**：`score-COMET >= 0.85` 且 `score-MetricX <= 2.5`
> - 每套阈值都使用相同的独立双模型判定：两项都通过 → `PASS`；仅一项未通过 → `WARNING`；两项都未通过 → `FAIL`
> - 综合状态：excellent 通过 → **EXCELLENT**；否则 qualified 通过 → **QUALIFIED**（未达 excellent）；否则沿用 qualified 的 **WARNING** / **FAIL**
>
> 阈值参数只是调试后门，默认值一般保持不变；可通过 CLI/MCP/WebUI/Python API 调整。

## 项目结构

```text
.
├── pyproject.toml              # 项目元数据、依赖、脚本入口（uv 唯一依赖来源）
├── uv.lock                     # 锁定依赖版本
├── START_Windows.bat           # Windows 一键入口（自动安装/配置 uv -> uv sync -> 启动 WebUI）
├── src/moremtqe/
│   ├── config.py               # 默认阈值、COMET/MetricX 模型路径与环境变量
│   ├── download.py             # 模型下载（models/、国内镜像、断点回退）
│   ├── formatting.py           # Origin/Translation 文本 -> JSON
│   ├── comet_metric.py         # COMET（wmt22-cometkiwi-da，无参考译文）
│   ├── metricx_modeling.py     # MetricX-24 MT5ForRegression 模型头
│   ├── metricx_metric.py       # MetricX-24（无参考 QE）推理评分
│   ├── scoring.py              # 双模型独立判定（qualified/excellent 两套阈值）、统计
│   ├── pipeline.py             # 端到端评估流程
│   ├── cli.py                  # 命令行入口 (moremtqe)
│   ├── mcp_server.py           # MCP 服务端 (moremtqe-mcp)
│   └── webui.py                # Gradio WebUI
├── scripts/
│   ├── windows/start.ps1       # Windows 一键启动/uv 安装与环境变量配置脚本
│   └── compat/                 # 旧入口兼容层（main.py / WebUI.py / ...）
├── docs/
│   ├── debug.md                # 历史调试记录
│   └── images/                 # 文档图片
├── examples/example.json       # 示例输入 JSON
├── models/                     # 模型权重与分词器（已加入 .gitignore）
│   ├── wmt22-cometkiwi-da/
│   ├── metricx-24-hybrid-large-v2p6-bfloat16/
│   └── mt5-xl/
├── tests/                      # pytest 单元测试
├── Origin.txt                  # 原文（每行一句）
├── Translation.txt             # 译文（每行一句，与原文一一对应）
└── outputINFO.json             # 评估结果示例/默认输出
```

## 模型文件

所有模型权重与分词器默认下载到**工程目录下的 `models/` 目录**（不是 C 盘 `~/.cache/huggingface`），可通过环境变量或下载命令参数覆盖：

| 内容 | 模型 | 默认目录（工程目录下） | 环境变量 |
| --- | --- | --- | --- |
| COMET | `Unbabel/wmt22-cometkiwi-da` | `./models/wmt22-cometkiwi-da` | `MOREMTQE_COMET_MODEL` |
| MetricX | `google/metricx-24-hybrid-large-v2p6-bfloat16` | `./models/metricx-24-hybrid-large-v2p6-bfloat16` | `MOREMTQE_METRICX_MODEL` |
| MetricX 分词器 | `google/mt5-xl`（仅分词器文件） | `./models/mt5-xl` | `MOREMTQE_METRICX_TOKENIZER` |

- MetricX 分词器只下载 `spiece.model`、`tokenizer_config.json` 等小文件（约 4MB），不会下载 `google/mt5-xl` 仓库中约 45GB 的模型权重。
- 如果本地 MetricX 目录中包含 `spiece.model`/`tokenizer.json`，会优先使用本地分词器。
- **国内镜像**：下载默认优先使用 `https://hf-mirror.com`，失败时自动回退到 `https://huggingface.co`。可通过 `--no-mirror` 只用官方源，或通过 `--endpoint` / `MOREMTQE_DOWNLOAD_ENDPOINT` / `HF_ENDPOINT` 指定其他端点。
- 下载模块：`src/moremtqe/download.py`，对外提供 `download_comet_model`、`download_metricx_model`、`download_metricx_tokenizer`、`download_models` 等函数；首次评估缺少文件时也会自动调用该模块下载。

```bash
# 预先下载全部模型到工程目录 `models/`（推荐，失败可重试）
uv run moremtqe download

# 只下载指定模型（all | comet | metricx | tokenizer，可逗号组合）
uv run moremtqe download --models comet
uv run moremtqe download --models metricx
uv run moremtqe download --models tokenizer
uv run moremtqe download --models comet,tokenizer

# 使用官方源 / 自定义端点 / 强制重新下载 / 自定义工程内目录
uv run moremtqe download --no-mirror
uv run moremtqe download --endpoint https://hf-mirror.com
uv run moremtqe download --force
uv run moremtqe download --comet-dir ./models/wmt22-cometkiwi-da --metricx-dir ./models/metricx-24-hybrid-large-v2p6-bfloat16 --tokenizer-dir ./models/mt5-xl
```

> 旧的 `xlm-roberta-large`（BERTScore/Roberta）权重已删除；`paraphrase-multilingual-mpnet-base-v2`（TST）也不再需要。

## Windows 一键启动（自动安装 uv 并配置环境变量）

直接双击根目录的 `START_Windows.bat` 即可，脚本会自动完成：

1. 检测系统中是否已有 uv。
2. **未安装 uv 时，提示输入 uv 安装路径**（直接回车使用默认 `%LOCALAPPDATA%\uv`）；已安装时显示当前目录，按回车沿用或输入新路径。
3. 将 uv 安装到 `<uv安装路径>\bin\uv.exe`（未安装时通过官方安装脚本下载）。
4. 根据该路径自动派生并写入**当前用户环境变量**，用户只需要输入一个 uv 安装路径：

| 环境变量 | 自动值（均位于所选 uv 路径内） | 用途 |
| --- | --- | --- |
| `UV_HOME` | `<uv安装路径>` | 统一根目录 |
| `UV_INSTALL_DIR` | `<uv安装路径>\bin` | uv 安装目录 |
| `UV_CACHE_DIR` | `<uv安装路径>\cache` | uv 下载/构建缓存（最容易增长） |
| `UV_PYTHON_INSTALL_DIR` | `<uv安装路径>\uvpython` | uv 托管的 Python 版本 |
| `UV_PYTHON_BIN_DIR` | `<uv安装路径>\bin` | uv 托管的 Python 可执行文件 |
| `UV_TOOL_DIR` | `<uv安装路径>\tools` | `uv tool` 安装的工具 |
| `UV_TOOL_BIN_DIR` | `<uv安装路径>\bin` | 工具可执行文件及 PATH |
| `PIP_CACHE_DIR` | `<uv安装路径>\cache\pip` | pip 缓存 |
| `HF_HOME` | `<uv安装路径>\cache\huggingface` | Hugging Face 缓存 |

5. 自动把 `<uv安装路径>\bin` 加入用户 PATH。
6. 运行 `uv sync` 同步项目依赖，然后运行 `uv run moremtqe ui` 启动 WebUI。

高级用法（可跳过交互或在启动前仅配置 uv 环境）：

```powershell
# 直接指定 uv 安装/数据根目录（不询问），然后启动 WebUI
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -UvHome D:\Tools\uv

# 仅配置 uv 安装和环境变量，不执行 uv sync、不启动 WebUI
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -UvHome D:\Tools\uv -ConfigureOnly

# 仅本次会话生效，不写入用户环境变量（测试用）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -UvHome D:\Tools\uv -NoPersist -ConfigureOnly
```

说明：
- 环境变量持久化到“当前用户”，新开的终端会直接生效，uv 的缓存、Python、工具等都会落在所选 uv 路径内。
- 项目虚拟环境仍默认位于工程目录的 `.venv`（标准 uv 项目布局）；如希望虚拟环境也放进 uv 目录，可在终端设置 `UV_PROJECT_ENVIRONMENT=<uv安装路径>\envs\MoreMTQE` 后再执行 `uv sync`（该变量影响所有 uv 项目，不建议全局持久化）。
- 网络受限时可通过环境变量 `MOREMTQE_UV_INSTALLER_URL` 指定 uv 安装脚本地址（默认 `https://astral.sh/uv/install.ps1`）。

## 使用 uv 安装与运行（手动）

```bash
# 1. 安装/同步环境（会创建 .venv 并生成/使用 uv.lock）
uv sync

# 2. 下载模型权重/分词器到工程目录（可选；首次 evaluate 缺文件时也会自动下载）
uv run moremtqe download

# 3. 格式化 Origin.txt + Translation.txt -> formatted_translations.json
uv run moremtqe format

# 4. 运行 COMET + MetricX 评分并输出 outputINFO.json
uv run moremtqe evaluate

# 可直接从 JSON/文本计算，并调整模型目录/批大小
uv run moremtqe evaluate --input examples/example.json --output outputINFO.json
uv run moremtqe evaluate --origin Origin.txt --translation Translation.txt
uv run moremtqe evaluate --comet-model ./models/wmt22-cometkiwi-da --metricx-model ./models/metricx-24-hybrid-large-v2p6-bfloat16
uv run moremtqe evaluate --metricx-model google/metricx-24-hybrid-large-v2p6-bfloat16
uv run moremtqe evaluate --metricx-batch-size 1

# 阈值仅作调试后门（默认 qualified: COMET 0.75 / MetricX 5.0；excellent: COMET 0.85 / MetricX 2.5）
uv run moremtqe evaluate --pass-threshold 0.75 --metricx-threshold 5.0 --excellent-pass-threshold 0.85 --excellent-metricx-threshold 2.5

# 5. 不加载模型，直接分析已有评分结果
uv run moremtqe analyze --input outputINFO.json
uv run moremtqe analyze --input outputINFO.json --pass-threshold 0.9 --metricx-threshold 4.0 --excellent-pass-threshold 0.95 --excellent-metricx-threshold 2.0

# 6. 启动 Gradio WebUI（默认 http://127.0.0.1:7860）
uv run moremtqe ui

# 7. 启动 MCP 服务（详见下文）
uv run moremtqe mcp
uv run moremtqe-mcp

# 8. 查看配置摘要
uv run moremtqe info
```

说明：
- 评估保持无参考机器翻译 QE，不需要参考译文。
- COMET 与 MetricX 独立判定，不做加权平均，不做打分归一化。
- 每次同时判定两套阈值（均使用相同的独立双模型判定）：
  - **qualified（合格）**：`pass_threshold`（COMET，默认 `0.75`）与 `metricx_threshold`（MetricX，默认 `5.0`）；`score-COMET >= pass_threshold` 且 `score-MetricX <= metricx_threshold`。
  - **excellent（优秀）**：`excellent_pass_threshold`（COMET，默认 `0.85`）与 `excellent_metricx_threshold`（MetricX，默认 `2.5`）；`score-COMET >= excellent_pass_threshold` 且 `score-MetricX <= excellent_metricx_threshold`。
  - COMET 阈值支持 `0~1` 或 `0~100` 百分比写法；MetricX 为误差分数，越低越好，阈值范围 `0~25`。
  - CLI 的 `--qualified-pass-threshold` / `--qualified-metricx-threshold` 与旧参数 `--pass-threshold` / `--metricx-threshold` 等价（均指 qualified 阈值）。
  - 以上参数是调试后门，正常使用保持默认值即可。
- 返回的分析结果包含 `metrics` 元数据：`description`（简短英文说明）、`direction`、`range`（量程）与 `typical_range`（常用范围）。
- 旧脚本兼容层已整理到 `scripts/compat/`：`uv run python scripts/compat/WebUI.py`、`uv run python scripts/compat/main.py`、`uv run python scripts/compat/format_txt_to_json.py`。

开发相关：

```bash
uv run pytest
uv run ruff check .
```

## MCP 接口（供 Agent 调用评估）

服务端启动时不加载模型，首次调用评分工具时才懒加载并缓存 COMET / MetricX 模型（进程内复用）。

### 传输方式

1. **stdio（推荐给本地 Agent 客户端）**

```bash
uv run moremtqe mcp
# 或安装后的入口
uv run moremtqe-mcp
```

客户端配置示例：

```json
{
  "mcpServers": {
    "moremtqe": {
      "command": "uv",
      "args": [
        "--directory",
        "F:/CodeWorkspace/Python/MoreMTQE",
        "run",
        "moremtqe-mcp"
      ]
    }
  }
}
```

2. **Streamable HTTP（供远程/多客户端 Agent 调用）**

```bash
uv run moremtqe mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

端点：`http://127.0.0.1:8000/mcp`（也支持 `--transport sse`）。

### MCP 工具列表

| 工具 | 作用 | 是否需要模型 |
| --- | --- | --- |
| `moremtqe_info` | 查看默认双阈值对、模型路径、指标量程/常用范围、判定规则和工具列表 | 否 |
| `format_translations` | 将原文/译文（内联文本或文件）转换为 MoreMTQE JSON | 否 |
| `download_models` | 下载模型到工程目录 `models/`（默认优先 `hf-mirror.com` 国内镜像，自动回退官网） | 否（需联网） |
| `analyze_scores` | 对已有 `score-COMET` + `score-MetricX` 同时做 qualified/excellent 判定和统计 | 否 |
| `read_results` | 读取 `outputINFO.json` 等结果文件（返回指标量程/常用范围元数据） | 否 |
| `evaluate_translations` | 端到端 COMET + MetricX 评估与 EXCELLENT/QUALIFIED/WARNING/FAIL 判定 | 是 |
| `score_comet` | 单独计算 COMET（越高越好，量程 0~1，常见 0.65~0.95） | 是 |
| `score_metricx` | 单独计算 MetricX（越低越好，量程 0~25，常见 0~8） | 是 |

`evaluate_translations` 调用参数示例：

```json
{
  "translations": [
    {"original": "Hello, world!", "translation": "你好，世界！"}
  ],
  "pass_threshold": 0.75,
  "metricx_threshold": 5.0,
  "excellent_pass_threshold": 0.85,
  "excellent_metricx_threshold": 2.5
}
```

返回示例（节选）：

```json
{
  "metric": "comet+metricx",
  "mode": "dual_metric_gating_qualified_excellent",
  "count": 1,
  "thresholds": {
    "qualified": {"pass_threshold": 0.75, "metricx_threshold": 5.0},
    "excellent": {"pass_threshold": 0.85, "metricx_threshold": 2.5}
  },
  "metrics": {
    "comet": {
      "score_key": "score-COMET",
      "description": "COMET: translation accuracy/quality score; higher is better; range 0-1, typical 0.65-0.95.",
      "direction": "higher_is_better",
      "range": [0.0, 1.0],
      "typical_range": [0.65, 0.95]
    },
    "metricx": {
      "score_key": "score-MetricX",
      "description": "MetricX: translation error score; lower is better; range 0-25, typical 0-8.",
      "direction": "lower_is_better",
      "range": [0.0, 25.0],
      "typical_range": [0.0, 8.0]
    }
  },
  "excellent_count": 1,
  "qualified_count": 1,
  "passed_count": 1,
  "warning_count": 0,
  "failed_count": 0,
  "analysis": {
    "items": [
      {
        "num": 1,
        "original": "Hello, world!",
        "translation": "你好，世界！",
        "score-COMET": 0.87,
        "score-MetricX": 1.1,
        "status": "EXCELLENT",
        "interpretation": "Great job! Translation meets the excellent thresholds.",
        "qualified_passed": true,
        "excellent_passed": true,
        "qualified": {
          "status": "PASS",
          "comet_passed": true,
          "metricx_passed": true,
          "failed_metrics": [],
          "message": "COMET 与 MetricX 均通过"
        },
        "excellent": {
          "status": "PASS",
          "comet_passed": true,
          "metricx_passed": true,
          "failed_metrics": [],
          "message": "COMET 与 MetricX 均通过"
        },
        "message": "达到 excellent 阈值：COMET >= 0.85 且 MetricX <= 2.50"
      }
    ]
  }
}
```

调用建议：
- 正式评估使用 `evaluate_translations`，会同时输出 `score-COMET` 和 `score-MetricX`，并对 qualified / excellent 两套阈值同时判定。
- 需要调整判定标准时传 `pass_threshold` / `metricx_threshold`（qualified）与 `excellent_pass_threshold` / `excellent_metricx_threshold`（excellent）；默认 qualified `0.75 / 5.0`、excellent `0.85 / 2.5`，仅作调试后门，一般保持默认。
- 返回结果中的 `metrics` 给出每个指标的简短英文说明、方向、量程 `range` 和常用范围 `typical_range`。
- 每条结果还包含英文 `interpretation` 字段，对阈值判定结果进行解读：
  - `EXCELLENT`：`Great job! Translation meets the excellent thresholds.`
  - `QUALIFIED`：`Not bad - translation meets the qualified thresholds.`
  - `WARNING` / `FAIL`：`Low quality estimate - investigate and correct the cause if needed. Low scores only indicate a higher probability of issues, not a confirmed error (e.g. proper nouns or terminology may not be covered well by the models).`
- 默认不写文件；需要落盘时传 `output_file`。
- 默认模型目录相对仓库根（`models/`）解析；MCP 服务从其他目录启动也能找到默认模型。
- 旧版仅含 `score-COMET` 的结果文件仍可用于 `analyze_scores`，但会标记为 `metricx_enabled: false` 并提示重新评估以获得双模型判定。

## 评分与判定说明

### ✅ COMET（wmt22-cometkiwi-da）
- **用途**：无参考机器翻译质量评估，衡量译文准确度/质量，句子级、段落级质量打分。
- **方向**：越高越好；量程 0~1，常用范围 0.65~0.95。
- **通过条件**：qualified `score-COMET >= pass_threshold`（默认 0.75）；excellent `score-COMET >= excellent_pass_threshold`（默认 0.85）。

### ✅ MetricX-24（google/metricx-24-hybrid-large-v2p6-bfloat16）
- **用途**：无参考机器翻译质量评估，输出误差回归分数（衡量译文错误程度）。
- **方向**：越低越好；量程 0~25（模型裁剪范围），常用范围 0~8。
- **通过条件**：qualified `score-MetricX <= metricx_threshold`（默认 5.0）；excellent `score-MetricX <= excellent_metricx_threshold`（默认 2.5）。
- **推理格式**：使用官方无参考 QE 输入 `source: <原文> candidate: <译文>`，最大输入长度 1536 tokens。
- **首次运行**：若目录 `models/metricx-24-hybrid-large-v2p6-bfloat16` 和分词器目录 `models/mt5-xl` 缺失/不完整，会通过 `download.py` 自动下载约 2.5GB 模型和约 4MB 分词器文件到工程目录 `models/`，默认优先使用 `hf-mirror.com` 国内镜像，失败自动回退 `huggingface.co`。

### 指标返回元数据

所有评分/判定返回结果都包含 `metrics` 字段（`moremtqe_info` 中为 `metrics`，同时保留 `metric_metadata` 别名；单独评分工具同时返回对应指标的顶层字段），给出简短英文说明、方向、量程和常用范围：

```json
{
  "metrics": {
    "comet": {
      "score_key": "score-COMET",
      "description": "COMET: translation accuracy/quality score; higher is better; range 0-1, typical 0.65-0.95.",
      "direction": "higher_is_better",
      "range": [0.0, 1.0],
      "typical_range": [0.65, 0.95]
    },
    "metricx": {
      "score_key": "score-MetricX",
      "description": "MetricX: translation error score; lower is better; range 0-25, typical 0-8.",
      "direction": "lower_is_better",
      "range": [0.0, 25.0],
      "typical_range": [0.0, 8.0]
    }
  }
}
```

### 双模型独立判定（Dual-Metric Gating：qualified / excellent）

每次同时判定两套阈值对，每套阈值对的判定逻辑完全一致：

| 该阈值对下 COMET 判定 | 该阈值对下 MetricX 判定 | 该阈值对状态 | 说明 |
| --- | --- | --- | --- |
| 通过 | 通过 | `PASS` | 两个模型都通过该阈值对 |
| 未通过 | 通过 | `WARNING` | `failed_metrics: ["comet"]`，说明 COMET 过低 |
| 通过 | 未通过 | `WARNING` | `failed_metrics: ["metricx"]`，说明 MetricX 误差分数过高 |
| 未通过 | 未通过 | `FAIL` | 两个模型都未通过该阈值对 |

两套阈值对组合为单句综合状态：

| 条件 | 综合状态 | 说明 |
| --- | --- | --- |
| excellent 阈值对 `PASS` | `EXCELLENT` | 两个指标均达到 excellent（默认 0.85 / 2.5） |
| excellent 未 `PASS`，但 qualified 阈值对 `PASS` | `QUALIFIED` | 达到合格（默认 0.75 / 5.0），但未完全达到优秀 |
| qualified 阈值对 `WARNING` | `WARNING` | qualified 下仅一个指标未通过，`failed_metrics` 说明是哪一个；建议人工复核 |
| qualified 阈值对 `FAIL` | `FAIL` | qualified 下两个指标都未通过，翻译存在问题的概率较高 |

不做加权平均，不做分数归一化：每个指标只根据自己的阈值独立判定，再组合出每套阈值对的 `PASS` / `WARNING` / `FAIL` 与单句综合状态。单句结果同时保留 `qualified` 和 `excellent` 两个子对象，便于查看各阈值对的具体失败项；并附带英文 `interpretation` 字段解释判定档位。`WARNING` / `FAIL` 的解读会提示：低分只表示存在问题的概率较大，并不一定是真实错误（例如模型未很好覆盖专有名词或术语翻译）。

⚠️ **重要提示**：最终得分与判定**仅供参考**，不代表 WARNING/FAIL 句子一定翻译有误，也不代表 EXCELLENT/QUALIFIED 句子完全没有问题，请结合人工检查综合判断。

## 最终得分说明

- `EXCELLENT`：两个指标都达到严格阈值对（默认 COMET >= 0.85 且 MetricX <= 2.5）。
- `QUALIFIED`：达到 qualified 阈值对（默认 COMET >= 0.75 且 MetricX <= 5.0），但未完全达到 excellent。
- `WARNING`：qualified 阈值对下只有一个模型未通过，说明另一个模型提供了不同意见，建议人工复核。
- `FAIL`：qualified 阈值对下两个模型都未通过，翻译存在问题的概率较高。
- 除双模型判定外，结果中还保留 `below_interval` 统计标记（`score-COMET` 低于 `平均值 - 总体标准差`），用于辅助发现相对低分句。

请结合人工检查和上下文理解综合判断译文质量。

---
