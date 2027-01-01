
<p align="center">
  <img src="docs/images/moremtqe-logo.svg" alt="MoreMTQE logo: reference-free MT quality estimation, MCP ready" width="460">
</p>

# MoreMTQE：更易用的机器翻译质量评估（Machine Translation Quality Estimation）方案

<p align="center">
  <strong>🤖 AI Agent 友好</strong> · <strong>🔌 可直接对接 MCP 服务接口</strong><br>
  <sub>🚀 无参考机器翻译 QE · 🎯 COMETKiwi + MetricX-24 双模型独立判定 · 🧩 CLI / MCP / WebUI / Python API 一致体验</sub>
</p>

> 🤖 **AI Agent 友好，可直接对接 MCP 服务接口！**
>
> MoreMTQE 内置完整的 **MCP（Model Context Protocol）服务端**，提供 8 个可直接调用的工具；CLI 与 MCP 共用同一套操作与 JSON 返回结构，AI Agent、自动化流水线与人工使用都可以无缝接入。

MoreMTQE 是一个用于评估机器翻译质量的项目，当前使用 **无参考双模型** 进行机器翻译质量估计（QE）：

- **COMETKiwi**：`Unbabel/wmt22-cometkiwi-da`，输出 `score-COMET`（翻译准确度/质量分数，量程 0～1，常用 0.65～0.95；越高越好）
- **MetricX-24**：`google/metricx-24-hybrid-large-v2p6-bfloat16`，输出归一化后的 `score-MetricX`（由原始误差分数 M 按 `S_M = 1 - M/25` 计算，量程 0～1，常用 0.68～1.0；越高越好）

两个模型独立判定（Dual-Metric Gating），每次同时判定 **qualified（合格）** 与 **excellent（优秀）** 两套阈值对；不做加权平均，MetricX 统一归一化为 `S_M = 1 - M/25`，并开放 **CLI / MCP（Model Context Protocol）** 一致接口供人工与 AI Agent 调用。

> 默认判定规则（每次同时判定两套阈值，两个指标均为越高越好、量程 0～1）：
> - **qualified（合格）**：`score-COMET >= 0.75` 且 `score-MetricX >= 0.80`（等价于原始 MetricX 误差 `M <= 5.0`）
> - **excellent（优秀）**：`score-COMET >= 0.85` 且 `score-MetricX >= 0.90`（等价于原始 MetricX 误差 `M <= 2.5`）
> - 每套阈值都使用相同的独立双模型判定：两项都通过 → `PASS`；仅一项未通过 → `WARNING`；两项都未通过 → `FAIL`
> - 综合状态：excellent 通过 → **EXCELLENT**；否则 qualified 通过 → **QUALIFIED**（未达 excellent）；否则沿用 qualified 的 **WARNING** / **FAIL**
>
> 阈值参数只是调试后门，默认值一般保持不变；可通过 CLI/MCP/WebUI/Python API 调整；两个指标的阈值均支持 `0～1` 或 `0～100` 百分比写法。

## 🖼️ 实际评估案例

<p align="center">
  <img src="docs/images/2027-01-01_215219.png" alt="MoreMTQE 实际评估截图：通过 CLI 对两个译文进行 COMET 与 MetricX 双模型评估并选出更优译文" width="900">
</p>

<p align="center">
  <sub>📸 实测截图：调用本工程 CLI 对两个候选译文进行 COMET + MetricX 双模型评估，并依据指标选出更优译文；CLI 与 MCP 使用同一套评分与判定逻辑。</sub>
</p>

## 🧭 项目结构

```text
.
├── pyproject.toml              # 项目元数据、依赖、脚本入口（uv 唯一依赖来源）
├── uv.lock                     # 锁定依赖版本
├── src/moremtqe/
│   ├── config.py               # 默认阈值、COMET/MetricX 模型路径与环境变量
│   ├── setup.py                # 统一环境 setup：PyTorch 后端、模型下载、设备选择与运行时状态
│   ├── formatting.py           # Origin/Translation 文本 -> JSON
│   ├── comet_metric.py         # COMET（wmt22-cometkiwi-da，无参考译文）
│   ├── metricx_modeling.py     # MetricX-24 MT5ForRegression 模型头
│   ├── metricx_metric.py       # MetricX-24（无参考 QE）推理评分与归一化 S_M=1-M/25
│   ├── scoring.py              # 双模型独立判定（qualified/excellent 两套阈值）、统计
│   ├── pipeline.py             # 端到端评估流程
│   ├── service.py              # CLI 与 MCP 共用的统一操作、参数解析与 JSON 返回结构
│   ├── cli.py                  # 命令行入口 (moremtqe)
│   ├── mcp_server.py           # MCP 服务端 (moremtqe-mcp)
│   └── webui.py                # Gradio WebUI
├── scripts/
│   ├── windows/start.ps1       # Windows 一键启动脚本（uv 配置在脚本内，环境配置调用 setup）
│   ├── unix/start.sh           # Linux / macOS 一键启动脚本（uv 配置在脚本内，环境配置调用 setup）
│   └── compat/                 # 旧入口兼容层（main.py / WebUI.py / ...）
├── docs/
│   ├── debug.md                # 历史调试记录
│   └── images/                 # 文档图片
├── examples/example.json       # 示例输入 JSON
├── .moremtqe/torch/            # 启动器管理的隔离 PyTorch 后端（已加入 .gitignore）
├── models/                     # 模型权重与分词器（已加入 .gitignore）
│   ├── wmt22-cometkiwi-da/
│   ├── metricx-24-hybrid-large-v2p6-bfloat16/
│   └── mt5-xl/
├── tests/                      # pytest 单元测试
├── Origin.txt                  # 原文（每行一句）
├── Translation.txt             # 译文（每行一句，与原文一一对应）
└── outputINFO.json             # 评估结果示例/默认输出
```

## 📦 模型文件

所有模型权重与分词器默认下载到**工程目录下的 `models/` 目录**（不是 C 盘 `~/.cache/huggingface`），可通过环境变量或下载命令参数覆盖：

| 内容 | 模型 | 默认目录（工程目录下） | 环境变量 |
| --- | --- | --- | --- |
| COMET | `Unbabel/wmt22-cometkiwi-da` | `./models/wmt22-cometkiwi-da` | `MOREMTQE_COMET_MODEL` |
| MetricX | `google/metricx-24-hybrid-large-v2p6-bfloat16` | `./models/metricx-24-hybrid-large-v2p6-bfloat16` | `MOREMTQE_METRICX_MODEL` |
| MetricX 分词器 | `google/mt5-xl`（仅分词器文件） | `./models/mt5-xl` | `MOREMTQE_METRICX_TOKENIZER` |

- MetricX 分词器只下载 `spiece.model`、`tokenizer_config.json` 等小文件（约 4MB），不会下载 `google/mt5-xl` 仓库中约 45GB 的模型权重。
- 如果本地 MetricX 目录中包含 `spiece.model`/`tokenizer.json`，会优先使用本地分词器。
- **国内镜像**：下载默认优先使用 `https://hf-mirror.com`，失败时自动回退到 `https://huggingface.co`。可通过 `--no-mirror` 只用官方源，或通过 `--endpoint` / `MOREMTQE_DOWNLOAD_ENDPOINT` / `HF_ENDPOINT` 指定其他端点。
- 模型配置与下载逻辑已合并到 `src/moremtqe/setup.py`，对外提供 `download_comet_model`、`download_metricx_model`、`download_metricx_tokenizer`、`download_models` 等函数；`python -m moremtqe.setup` 会在环境配置时检查/自动下载模型，首次评估缺少文件时也会自动调用 setup 中的下载函数。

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

## ⚙️ 统一 setup 模块与环境自动配置

原先分散的 PyTorch 自动配置（`torch_bootstrap.py`）、模型自动下载（`download.py`）和运行时设备/路径管理（`runtime.py`）已合并为 `src/moremtqe/setup.py`。后续新增其它环境配置步骤也统一放到该模块中；Windows PowerShell 脚本和 Linux/macOS shell 脚本只负责 uv 安装/环境变量与依赖同步，然后调用 `python -m moremtqe.setup`。

`setup` 当前负责：

1. 检测操作系统、Python 版本、显卡、驱动和计算能力，选择并安装对应的 PyTorch 后端；
2. 自动选择所选官方源/镜像源上的**最新可用 PyTorch 版本**（不再固定为 `2.7.1`；可用 `--torch-version` 指定版本）；
3. 先尝试官方源，失败后自动切换国内镜像（清华/阿里云 PyPI 镜像 + 阿里云 PyTorch wheel 镜像）；`uv sync` 同步其它包同样采用“官方源失败 → 国内镜像”；
4. 将 PyTorch 安装到工程目录下独立的 `.moremtqe/torch/backends/<配置>` 目录，不写入项目 `.venv`；
5. 在独立子进程中执行自检（导入路径、后端后缀、设备张量运算），通过后才保存选择；
6. 自检通过后自动卸载项目 `.venv` 中已有的旧 `torch`，并删除 `.moremtqe/torch` 下旧版本/未完成目录，防止多版本膨胀；
7. 检查并自动下载缺失的 COMET、MetricX 模型权重和分词器到 `models/`；
8. 后续环境配置步骤可继续加入 setup 的统一入口 `setup_environment(...)`。

覆盖的后端与限制：

| 平台/硬件 | 自动配置 | 说明 |
| --- | --- | --- |
| NVIDIA（Windows/Linux） | 按驱动和计算能力选择 `cu118` / `cu126` / `cu128` / `cu130` / `cu132` / `cu134` / `cu135`，自动取所选 index 最新版 | 驱动或架构过低时回退 CPU |
| Apple Silicon macOS | PyPI 最新版 PyTorch，使用 MPS | 需要 macOS 12.3+；Intel Mac 使用 CPU |
| Intel Arc / Core Ultra（Windows/Linux） | 官方 XPU index 最新版 | 仅官方支持的新显卡；旧 UHD/Iris 核显回退 CPU |
| AMD Linux | 按 ROCm 版本 index 使用最新版（`rocm7.2` / `7.1` / `7.0` / `6.4` / `6.3`） | 需要受支持 AMD 显卡及 `/dev/kfd` 驱动 |
| AMD Windows | AMD 官方 ROCm 7.2.1 直链 wheel（`torch 2.9.1+rocm7.2.1`） | 仅 Windows 11 + Python 3.12 + 官方支持的 RX 7000/9000/Ryzen AI 型号 + Adrenalin 26.2.2+；否则回退 CPU |
| 无可用 GPU / 不支持硬件 | 官方 CPU index / PyPI 最新版 | 始终可用 |

失败与交互行为：

- **网络中断/下载失败**：新版本安装到独立目录，不会提前删除原有环境；官方源失败自动切换镜像。全部失败时原有环境保持可用；交互模式会继续询问“重试当前版本 / 改用 CPU / 使用原环境 / 重新选择版本”。
- **中途取消（Ctrl+C）**：保留原环境并清理未完成目录，然后继续询问要安装哪个版本。
- **非交互启动**（例如 MCP stdio、`--non-interactive`）：自动选择推荐后端；加速后端失败时回退 CPU；仍失败则使用已有环境。
- **实际设备选择**：运行期按 CUDA/ROCm → Intel XPU → Apple MPS → CPU 顺序选择；CUDA/ROCm/XPU 的 MetricX 优先 bfloat16（失败回退 float32），MPS/CPU 使用 float32。COMET 或 MetricX 单模型在加速设备上失败时单独回退 CPU 并记录到 stderr。
- **自动卸载**：每次启动都会检查并清理项目 `.venv` 里被重新安装的 `torch`，并删除隔离目录中的旧版本和残留临时目录。
- **模型失败处理**：setup 默认在模型下载失败时给出警告并继续启动（评分时仍会重试下载）；`--strict-models` 可让该失败返回非零退出码。

查看与管理命令：

```bash
python -m moremtqe.setup --status                  # 查看 PyTorch 与模型状态（JSON）
python -m moremtqe.setup --force                   # 重新检测并安装推荐 PyTorch 后端
python -m moremtqe.setup --profile cpu             # 指定安装 CPU 后端
python -m moremtqe.setup --torch-version 2.14.1    # 指定 PyTorch 版本（默认最新可用）
python -m moremtqe.setup --skip-models             # 本次不检查/下载模型
python -m moremtqe.setup --models comet,metricx    # 只配置指定模型
python -m moremtqe.setup --non-interactive         # 跳过询问，自动选择推荐项
```

> 说明：隔离目录中的 PyTorch 运行时依赖已随目标目录安装，旧版本会在切换成功后删除；项目 `.venv` 中不保留 `torch`。在启动器之外手动执行普通 `uv sync` 可能把 PyPI CPU 版 `torch` 临时装回 `.venv`，但下次应用启动/评分前 setup 会自动检测并卸载它。首次配置后建议使用 `uv run --no-sync moremtqe ...`、`.venv\Scripts\python.exe -m moremtqe ...` 或 `.venv/bin/python -m moremtqe ...`。

## 🪟 Windows 一键启动（自动安装 uv 并配置环境变量）

旧的 `START_Windows.bat` 已淘汰。请直接运行 PowerShell 脚本：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1
```

脚本会自动完成：

1. 检测系统中是否已有 uv。
2. **未安装 uv 时，提示输入 uv 安装路径**（直接回车使用默认 `%LOCALAPPDATA%\uv`）；已安装时显示当前目录，按回车沿用或输入新路径。
3. 将 uv 安装到 `<uv安装路径>\bin\uv.exe`（未安装时官方脚本优先，失败后从清华/阿里云 PyPI 镜像安装 uv 包）。
4. 根据该路径自动派生并写入**当前用户环境变量**：

| 环境变量 | 自动值（均位于所选 uv 路径内） | 用途 |
| --- | --- | --- |
| `UV_HOME` | `<uv安装路径>` | 统一根目录 |
| `UV_INSTALL_DIR` | `<uv安装路径>\bin` | uv 安装目录 |
| `UV_CACHE_DIR` | `<uv安装路径>\cache` | uv 下载/构建缓存 |
| `UV_PYTHON_INSTALL_DIR` | `<uv安装路径>\uvpython` | uv 托管的 Python 版本 |
| `UV_PYTHON_BIN_DIR` | `<uv安装路径>\bin` | uv 托管的 Python 可执行文件 |
| `UV_TOOL_DIR` | `<uv安装路径>\tools` | `uv tool` 安装的工具 |
| `UV_TOOL_BIN_DIR` | `<uv安装路径>\bin` | 工具可执行文件及 PATH |
| `PIP_CACHE_DIR` | `<uv安装路径>\cache\pip` | pip 缓存 |
| `HF_HOME` | `<uv安装路径>\cache\huggingface` | Hugging Face 缓存 |

5. 自动把 `<uv安装路径>\bin` 加入用户 PATH。
6. 运行 `uv sync --inexact --no-install-package torch` 同步其它依赖（官方 PyPI 失败自动切换国内镜像）。
7. 调用 `python -m moremtqe.setup`：自动配置 PyTorch 后端并检查/下载模型文件。
8. 使用项目虚拟环境启动 WebUI。

高级用法：

```powershell
# 直接指定 uv 安装/数据根目录（不询问），然后启动 WebUI
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -UvHome D:\Tools\uv

# 仅配置 uv 安装和环境变量，不同步依赖、不运行 setup、不启动 WebUI
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -UvHome D:\Tools\uv -ConfigureOnly

# 仅本次会话生效，不写入用户环境变量（测试用）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -UvHome D:\Tools\uv -NoPersist -ConfigureOnly

# 强制重新检测 PyTorch / 指定后端或版本 / 跳过模型或跳过整个 setup
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -ForceTorchReinstall
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -TorchProfile cpu
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -TorchVersion 2.14.1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -SkipModels
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 -SkipSetup
```

说明：
- 环境变量持久化到“当前用户”，新开的终端会直接生效，uv 的缓存、Python、工具等都会落在所选 uv 路径内。
- 项目虚拟环境仍默认位于工程目录的 `.venv`；如希望虚拟环境也放进 uv 目录，可设置 `UV_PROJECT_ENVIRONMENT=<uv安装路径>\envs\MoreMTQE`。
- 网络受限时可通过 `MOREMTQE_UV_INSTALLER_URL` 指定 uv 安装脚本地址（默认 `https://astral.sh/uv/install.ps1`）；官方脚本失败时会自动从镜像安装 uv 包。
- `-SkipTorchBootstrap` 仍作为 `-SkipSetup` 的别名保留。
- `-NonInteractive` 模式下不询问 PyTorch 后端，自动使用推荐版本并支持 CPU/原环境回退。

## 🐧 Linux / macOS 一键启动

```bash
bash scripts/unix/start.sh
```

脚本负责安装/配置 uv（官方安装脚本失败自动切换 PyPI 镜像）、将 uv 缓存/Python/工具目录放在所选 uv 目录内、同步依赖（官方 PyPI 失败切换国内镜像），然后调用 `python -m moremtqe.setup` 配置 PyTorch 后端和模型，最后启动 WebUI。

常用参数：

```bash
bash scripts/unix/start.sh --uv-home ~/.local/share/uv
bash scripts/unix/start.sh --non-interactive
bash scripts/unix/start.sh --torch-profile cpu
bash scripts/unix/start.sh --torch-version 2.14.1
bash scripts/unix/start.sh --skip-models
bash scripts/unix/start.sh --skip-setup
bash scripts/unix/start.sh --configure-only
bash scripts/unix/start.sh --skip-launch
```

## 🚀 使用 uv 安装与运行（手动）

```bash
# 1. 安装/同步其它依赖，并由 setup 配置 PyTorch 后端与模型文件
uv sync --inexact --no-install-package torch
python -m moremtqe.setup

# 若直接使用 uv run，可加 --no-sync 避免每次同步又把 CPU 版 torch 装回 .venv
# uv run --no-sync moremtqe evaluate

# 2. 单独下载/重新下载模型权重或分词器（可选；setup 和首次 evaluate 也会自动处理）
uv run moremtqe download

# 3. 格式化 Origin.txt + Translation.txt -> formatted_translations.json
uv run moremtqe format

# 4. 运行 COMET + MetricX 评分并输出 outputINFO.json（stdout 为统一 JSON）
uv run moremtqe evaluate

# 可直接从 JSON/文本计算，并调整模型目录/批大小
uv run moremtqe evaluate --input examples/example.json --output outputINFO.json
uv run moremtqe evaluate --origin Origin.txt --translation Translation.txt
uv run moremtqe evaluate --origin-text "你好" --translation-text "Hello"
uv run moremtqe evaluate --comet-model ./models/wmt22-cometkiwi-da --metricx-model ./models/metricx-24-hybrid-large-v2p6-bfloat16
uv run moremtqe evaluate --metricx-model google/metricx-24-hybrid-large-v2p6-bfloat16
uv run moremtqe evaluate --metricx-batch-size 1

# 阈值仅作调试后门（默认 qualified: COMET 0.75 / MetricX 0.80；excellent: COMET 0.85 / MetricX 0.90）
uv run moremtqe evaluate --pass-threshold 0.75 --metricx-threshold 0.80 --excellent-pass-threshold 0.85 --excellent-metricx-threshold 0.90
# 两块阈值均支持 0～1 或 0～100 百分比写法（下面与默认等价）
uv run moremtqe evaluate --pass-threshold 75 --metricx-threshold 80 --excellent-pass-threshold 85 --excellent-metricx-threshold 90

# 5. 单独调用某一指标（与 MCP score_comet / score_metricx 返回结构一致）
uv run moremtqe score-comet --input examples/example.json
uv run moremtqe score-metricx --input examples/example.json

# 6. 不加载模型，直接分析已有评分结果
uv run moremtqe analyze --input outputINFO.json
uv run moremtqe analyze --input outputINFO.json --pass-threshold 0.9 --metricx-threshold 0.84 --excellent-pass-threshold 0.95 --excellent-metricx-threshold 0.92

# 7. 读取结果文件（与 MCP read_results 一致）
uv run moremtqe read-results --input outputINFO.json

# 8. 启动 Gradio WebUI（默认 http://127.0.0.1:7860）
uv run moremtqe ui

# 9. 启动 MCP 服务（详见下文）
uv run moremtqe mcp
uv run moremtqe-mcp

# 10. 查看配置摘要（与 MCP moremtqe_info 一致）
uv run moremtqe info
```

说明：
- 评估保持无参考机器翻译 QE，不需要参考译文。
- COMET 与 MetricX 独立判定，不做加权平均；MetricX 已按 `S_M = 1 - M/25` 归一化，COMET 保持模型原始分数。
- 每次同时判定两套阈值（均使用相同的独立双模型判定，两个指标均为越高越好）：
  - **qualified（合格）**：`pass_threshold`（COMET，默认 `0.75`）与 `metricx_threshold`（MetricX，默认 `0.80`）；`score-COMET >= pass_threshold` 且 `score-MetricX >= metricx_threshold`（等价原始误差 `M <= 5.0`）。
  - **excellent（优秀）**：`excellent_pass_threshold`（COMET，默认 `0.85`）与 `excellent_metricx_threshold`（MetricX，默认 `0.90`）；`score-COMET >= excellent_pass_threshold` 且 `score-MetricX >= excellent_metricx_threshold`（等价原始误差 `M <= 2.5`）。
  - COMET 与 MetricX 阈值均支持 `0～1` 或 `0～100` 百分比写法。
  - CLI 的 `--qualified-pass-threshold` / `--qualified-metricx-threshold` 与旧参数 `--pass-threshold` / `--metricx-threshold` 等价（均指 qualified 阈值）。
  - 以上参数是调试后门，正常使用保持默认值即可。
- 所有数据命令（`info` / `download` / `format` / `evaluate` / `score-comet` / `score-metricx` / `analyze` / `read-results`）在 stdout 输出**纯 JSON**，字段与对应 MCP 工具完全一致；错误与运行日志走 stderr。
- 返回的分析结果包含 `metrics` 元数据：`description`（简短英文说明）、`direction`、`range`（量程）与 `typical_range`（常用范围）。
- 旧脚本兼容层已整理到 `scripts/compat/`：`uv run python scripts/compat/WebUI.py`、`uv run python scripts/compat/main.py`、`uv run python scripts/compat/format_txt_to_json.py`。

## 🔌 CLI / MCP 统一接口

CLI 与 MCP 共用 `src/moremtqe/service.py` 中的同一套操作和 JSON 返回结构，便于 release 自动化测试与 Agent 集成：

| 统一操作（MCP 工具名） | CLI 命令 | 是否需要模型 |
| --- | --- | --- |
| `moremtqe_info` | `moremtqe info`（别名 `moremtqe-info` / `moremtqe_info`） | 否 |
| `download_models` | `moremtqe download`（别名 `download-models` / `download_models`） | 否（需联网） |
| `format_translations` | `moremtqe format`（别名 `format-translations` / `format_translations`） | 否 |
| `evaluate_translations` | `moremtqe evaluate`（别名 `evaluate-translations` / `evaluate_translations`） | 是 |
| `score_comet` | `moremtqe score-comet`（别名 `score_comet`） | 是 |
| `score_metricx` | `moremtqe score-metricx`（别名 `score_metricx`） | 是 |
| `analyze_scores` | `moremtqe analyze`（别名 `analyze-scores` / `analyze_scores`） | 否 |
| `read_results` | `moremtqe read-results`（别名 `read_results`） | 否 |
| —（服务管理） | `moremtqe ui` / `moremtqe mcp` | — |

统一约定：
- 输入来源均支持内联 `translations`、内联 `origin_text` + `translation_text`、文本文件 `origin_file` + `translation_file`、JSON 输入文件 `input_file`（CLI 对应 `--translations-json` / `--origin-text` + `--translation-text` / `--origin` + `--translation` / `--input`）。
- 阈值参数在两端同名：`pass_threshold`、`metricx_threshold`、`excellent_pass_threshold`、`excellent_metricx_threshold`，均支持 `0～1` 或 `0～100` 百分比。
- `evaluate_translations` 返回的 JSON 在 CLI 与 MCP 中字段一致（`metric` / `mode` / `count` / `thresholds` / `metrics` / 计数 / `output_file` / `analysis` / `translations`）；`include_items` 对应 CLI `--include-items/--no-items`。
- CLI 数据命令不混入提示文本，便于 `json.loads(stdout)` 直接解析。

开发相关：

```bash
uv run pytest
uv run ruff check .
```

## 🤖 MCP 接口（供 Agent 调用评估）

服务端启动时不加载模型，首次调用评分工具时才懒加载并缓存 COMET / MetricX 模型（进程内复用）。

### 🚚 传输方式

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

### 🧰 MCP 工具列表

| 工具 | 作用 | 是否需要模型 |
| --- | --- | --- |
| `moremtqe_info` | 查看默认双阈值对、模型路径、指标量程/常用范围、判定规则和工具列表 | 否 |
| `format_translations` | 将原文/译文（内联文本或文件）转换为 MoreMTQE JSON | 否 |
| `download_models` | 下载模型到工程目录 `models/`（默认优先 `hf-mirror.com` 国内镜像，自动回退官网） | 否（需联网） |
| `analyze_scores` | 对已有 `score-COMET` + `score-MetricX` 同时做 qualified/excellent 判定和统计 | 否 |
| `read_results` | 读取 `outputINFO.json` 等结果文件（返回指标量程/常用范围元数据） | 否 |
| `evaluate_translations` | 端到端 COMET + MetricX 评估与 EXCELLENT/QUALIFIED/WARNING/FAIL 判定 | 是 |
| `score_comet` | 单独计算 COMET（越高越好，量程 0～1，常见 0.65～0.95） | 是 |
| `score_metricx` | 单独计算归一化 MetricX（`S_M = 1 - M/25`；越高越好，量程 0～1，常见 0.68～1.0） | 是 |

`evaluate_translations` 调用参数示例：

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

返回示例（节选）：

```json
{
  "metric": "comet+metricx",
  "mode": "dual_metric_gating_qualified_excellent",
  "count": 1,
  "thresholds": {
    "qualified": {"pass_threshold": 0.75, "metricx_threshold": 0.80},
    "excellent": {"pass_threshold": 0.85, "metricx_threshold": 0.90}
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
      "description": "MetricX: normalized translation quality score (S_M = 1 - M/25, where M is the raw error score); higher is better; range 0-1, typical 0.68-1.0.",
      "direction": "higher_is_better",
      "range": [0.0, 1.0],
      "typical_range": [0.68, 1.0],
      "normalization": "1 - M/25"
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
        "score-MetricX": 0.956,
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
        "message": "达到 excellent 阈值：COMET >= 0.85 且 MetricX >= 0.90"
      }
    ]
  }
}
```

调用建议：
- 正式评估使用 `evaluate_translations`，会同时输出 `score-COMET` 和 `score-MetricX`，并对 qualified / excellent 两套阈值同时判定。
- 需要调整判定标准时传 `pass_threshold` / `metricx_threshold`（qualified）与 `excellent_pass_threshold` / `excellent_metricx_threshold`（excellent）；默认 qualified `0.75 / 0.80`、excellent `0.85 / 0.90`（均为归一化后的 `0～1`、越高越好），仅作调试后门，一般保持默认。
- 返回结果中的 `metrics` 给出每个指标的简短英文说明、方向、量程 `range` 和常用范围 `typical_range`。
- 每条结果还包含英文 `interpretation` 字段，对阈值判定结果进行解读：
  - `EXCELLENT`：`Great job! Translation meets the excellent thresholds.`
  - `QUALIFIED`：`Not bad - translation meets the qualified thresholds.`
  - `WARNING` / `FAIL`：`Low quality estimate - investigate and correct the cause if needed. Low scores only indicate a higher probability of issues, not a confirmed error (e.g. proper nouns or terminology may not be covered well by the models).`
- 默认不写文件；需要落盘时传 `output_file`。
- 默认模型目录相对仓库根（`models/`）解析；MCP 服务从其他目录启动也能找到默认模型。
- 旧版仅含 `score-COMET` 的结果文件仍可用于 `analyze_scores`，但会标记为 `metricx_enabled: false` 并提示重新评估以获得双模型判定。

## 📊 评分与判定说明

### ✅ COMET（wmt22-cometkiwi-da）
- **用途**：无参考机器翻译质量评估，衡量译文准确度/质量，句子级、段落级质量打分。
- **方向**：越高越好；量程 0～1，常用范围 0.65～0.95。
- **通过条件**：qualified `score-COMET >= pass_threshold`（默认 0.75）；excellent `score-COMET >= excellent_pass_threshold`（默认 0.85）。

### ✅ MetricX-24（google/metricx-24-hybrid-large-v2p6-bfloat16）
- **用途**：无参考机器翻译质量评估，模型输出原始误差回归分数 M（模型裁剪范围 0～25，越低越好），项目再按 `S_M = 1 - M/25` 归一化为 `score-MetricX`（越高越好）。
- **方向**：归一化后的 `score-MetricX` 越高越好；量程 0～1，常用范围 0.68～1.0（对应原始误差 M 的常用范围 0～8）。
- **通过条件**：qualified `score-MetricX >= metricx_threshold`（默认 0.80，等价原始误差 M <= 5.0）；excellent `score-MetricX >= excellent_metricx_threshold`（默认 0.90，等价原始误差 M <= 2.5）。
- **推理格式**：使用官方无参考 QE 输入 `source: <原文> candidate: <译文>`，最大输入长度 1536 tokens。
- **首次运行**：若目录 `models/metricx-24-hybrid-large-v2p6-bfloat16` 和分词器目录 `models/mt5-xl` 缺失/不完整，会通过 `setup.py` 自动下载约 2.5GB 模型和约 4MB 分词器文件到工程目录 `models/`，默认优先使用 `hf-mirror.com` 国内镜像，失败自动回退 `huggingface.co`。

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
      "description": "MetricX: normalized translation quality score (S_M = 1 - M/25, where M is the raw error score); higher is better; range 0-1, typical 0.68-1.0.",
      "direction": "higher_is_better",
      "range": [0.0, 1.0],
      "typical_range": [0.68, 1.0],
      "normalization": "1 - M/25"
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
| 通过 | 未通过 | `WARNING` | `failed_metrics: ["metricx"]`，说明 MetricX 归一化分数过低 |
| 未通过 | 未通过 | `FAIL` | 两个模型都未通过该阈值对 |

两套阈值对组合为单句综合状态：

| 条件 | 综合状态 | 说明 |
| --- | --- | --- |
| excellent 阈值对 `PASS` | `EXCELLENT` | 两个指标均达到 excellent（默认 COMET 0.85 / MetricX 0.90） |
| excellent 未 `PASS`，但 qualified 阈值对 `PASS` | `QUALIFIED` | 达到合格（默认 COMET 0.75 / MetricX 0.80），但未完全达到优秀 |
| qualified 阈值对 `WARNING` | `WARNING` | qualified 下仅一个指标未通过，`failed_metrics` 说明是哪一个；建议人工复核 |
| qualified 阈值对 `FAIL` | `FAIL` | qualified 下两个指标都未通过，翻译存在问题的概率较高 |

不做加权平均；MetricX 按 `S_M = 1 - M/25` 归一化后与 COMET 同为 0～1 越高越好，但两个指标仍各自根据自己的阈值独立判定，再组合出每套阈值对的 `PASS` / `WARNING` / `FAIL` 与单句综合状态。单句结果同时保留 `qualified` 和 `excellent` 两个子对象，便于查看各阈值对的具体失败项；并附带英文 `interpretation` 字段解释判定档位。`WARNING` / `FAIL` 的解读会提示：低分只表示存在问题的概率较大，并不一定是真实错误（例如模型未很好覆盖专有名词或术语翻译）。

⚠️ **重要提示**：最终得分与判定**仅供参考**，不代表 WARNING/FAIL 句子一定翻译有误，也不代表 EXCELLENT/QUALIFIED 句子完全没有问题，请结合人工检查综合判断。

## ⚠️ 最终得分说明

- `EXCELLENT`：两个指标都达到严格阈值对（默认 COMET >= 0.85 且 MetricX >= 0.90）。
- `QUALIFIED`：达到 qualified 阈值对（默认 COMET >= 0.75 且 MetricX >= 0.80），但未完全达到 excellent。
- `WARNING`：qualified 阈值对下只有一个模型未通过，说明另一个模型提供了不同意见，建议人工复核。
- `FAIL`：qualified 阈值对下两个模型都未通过，翻译存在问题的概率较高。
- 除双模型判定外，结果中还保留 `below_interval` 统计标记（`score-COMET` 低于 `平均值 - 总体标准差`），用于辅助发现相对低分句。

请结合人工检查和上下文理解综合判断译文质量。

---
