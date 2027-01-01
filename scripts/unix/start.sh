#!/usr/bin/env bash
# MoreMTQE Linux / macOS one-click launcher.
#
# Responsibilities of this shell script:
#   1. install/configure uv (official script first, PyPI mirror fallback);
#   2. persist uv cache/python/tool paths inside the selected uv directory;
#   3. sync project dependencies with official PyPI first, mirror fallback;
#   4. call `python -m moremtqe.setup` for PyTorch, models, and future setup steps;
#   5. launch the WebUI.
#
# The Python setup module owns environment configuration details (PyTorch
# backend selection/installation/verification, model downloads, etc.).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

UV_HOME_ARG=""
NON_INTERACTIVE=0
SKIP_INSTALL=0
SKIP_SYNC=0
SKIP_LAUNCH=0
SKIP_SETUP=0
FORCE_TORCH_REINSTALL=0
TORCH_PROFILE=""
TORCH_VERSION=""
SKIP_MODELS=0
CONFIGURE_ONLY=0

usage() {
    cat <<'EOF'
Usage: scripts/unix/start.sh [options]

Options:
  --uv-home PATH              uv 安装/数据根目录
  --non-interactive           不询问用户（自动选择推荐 PyTorch 后端）
  --skip-install              不自动安装 uv
  --skip-sync                 跳过 uv sync
  --skip-setup                跳过 PyTorch/模型等环境配置
  --skip-models               在 setup 中跳过模型文件检查/下载
  --torch-profile PROFILE     指定 PyTorch 后端，如 cuda126、cpu、xpu、mps
  --torch-version VERSION     指定 PyTorch 版本（默认使用所选源最新版）
  --force-torch               重新检测并安装 PyTorch
  --skip-launch               环境配置完成后不启动 WebUI
  --configure-only            仅配置 uv 环境，不同步依赖、不运行 setup、不启动
  -h, --help                  显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --uv-home)
            UV_HOME_ARG="${2:-}"
            shift 2
            ;;
        --uv-home=*)
            UV_HOME_ARG="${1#*=}"
            shift
            ;;
        --non-interactive)
            NON_INTERACTIVE=1
            shift
            ;;
        --skip-install)
            SKIP_INSTALL=1
            shift
            ;;
        --skip-sync)
            SKIP_SYNC=1
            shift
            ;;
        --skip-launch)
            SKIP_LAUNCH=1
            shift
            ;;
        --skip-setup)
            SKIP_SETUP=1
            shift
            ;;
        --skip-models)
            SKIP_MODELS=1
            shift
            ;;
        --torch-profile)
            TORCH_PROFILE="${2:-}"
            shift 2
            ;;
        --torch-profile=*)
            TORCH_PROFILE="${1#*=}"
            shift
            ;;
        --torch-version)
            TORCH_VERSION="${2:-}"
            shift 2
            ;;
        --torch-version=*)
            TORCH_VERSION="${1#*=}"
            shift
            ;;
        --force-torch)
            FORCE_TORCH_REINSTALL=1
            shift
            ;;
        --configure-only)
            CONFIGURE_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[MoreMTQE] 未知参数：$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ $CONFIGURE_ONLY -eq 1 ]]; then
    SKIP_SYNC=1
    SKIP_LAUNCH=1
    SKIP_SETUP=1
fi

log() {
    printf '[MoreMTQE] %s\n' "$*"
}

warn() {
    printf '[MoreMTQE] %s\n' "$*" >&2
}

fail() {
    printf '[MoreMTQE] 错误：%s\n' "$*" >&2
    exit 1
}

expand_path() {
    local value="$1"
    value="${value%\"}"
    value="${value#\"}"
    value="${value%\'}"
    value="${value#\'}"
    if [[ -z "$value" ]]; then
        fail "路径不能为空"
    fi
    if [[ "$value" == "~"* ]]; then
        value="${HOME}${value#\~}"
    fi
    if [[ "$value" != /* ]]; then
        value="$PROJECT_ROOT/$value"
    fi
    if [[ -d "$value" ]]; then
        (cd "$value" && pwd)
    else
        local parent
        parent="$(dirname "$value")"
        local base
        base="$(basename "$value")"
        mkdir -p "$parent"
        (cd "$parent" && printf '%s/%s\n' "$(pwd)" "$base")
    fi
}

find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return 0
    fi
    local candidates=()
    if [[ -n "${UV_HOME:-}" ]]; then
        candidates+=("$UV_HOME/bin/uv" "$UV_HOME/uv")
    fi
    candidates+=(
        "$HOME/.local/bin/uv"
        "$HOME/.local/share/uv/bin/uv"
        "$HOME/.cargo/bin/uv"
    )
    local candidate
    for candidate in "${candidates[@]}"; do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

find_python() {
    local candidate
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1; then
            command -v "$candidate"
            return 0
        fi
    done
    return 1
}

download_file() {
    local url="$1"
    local output="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 2 --connect-timeout 20 "$url" -o "$output"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --tries=3 --timeout=20 "$url" -O "$output"
    else
        return 1
    fi
}

install_uv_from_mirror() {
    local bin_dir="$1"
    local python_exe
    python_exe="$(find_python)" || fail "未找到可用的 Python，无法从 PyPI 镜像安装 uv"
    local temp_dir
    temp_dir="$(mktemp -d "${TMPDIR:-/tmp}/moremtqe-uv-wheel.XXXXXX")"
    local mirror
    for mirror in "https://pypi.tuna.tsinghua.edu.cn/simple" "https://mirrors.aliyun.com/pypi/simple/"; do
        log "官方 uv 安装脚本失败，改从 PyPI 镜像安装 uv：$mirror"
        if "$python_exe" -m pip install --disable-pip-version-check --no-deps \
            --target "$temp_dir" --index-url "$mirror" uv >/dev/null 2>&1; then
            local candidate=""
            if [[ -x "$temp_dir/bin/uv" ]]; then
                candidate="$temp_dir/bin/uv"
            elif [[ -x "$temp_dir/uv" ]]; then
                candidate="$temp_dir/uv"
            fi
            if [[ -n "$candidate" ]]; then
                mkdir -p "$bin_dir"
                cp "$candidate" "$bin_dir/uv"
                chmod +x "$bin_dir/uv"
                rm -rf "$temp_dir"
                printf '%s\n' "$bin_dir/uv"
                return 0
            fi
        fi
        rm -rf "$temp_dir"
        mkdir -p "$temp_dir"
    done
    rm -rf "$temp_dir"
    return 1
}

install_uv() {
    local layout_home="$1"
    local bin_dir="$layout_home/bin"
    local installer_url="${MOREMTQE_UV_INSTALLER_URL:-https://astral.sh/uv/install.sh}"
    log "未检测到 uv，开始安装到 $bin_dir ..." >&2
    log "安装脚本：$installer_url" >&2
    local installer
    installer="$(mktemp "${TMPDIR:-/tmp}/moremtqe-uv-install.XXXXXX")"
    if download_file "$installer_url" "$installer" 2>/dev/null; then
        mkdir -p "$bin_dir"
        if UV_INSTALL_DIR="$bin_dir" UV_NO_MODIFY_PATH=1 sh "$installer" >/dev/null 2>&1; then
            rm -f "$installer"
            if [[ -x "$bin_dir/uv" ]]; then
                printf '%s\n' "$bin_dir/uv"
                return 0
            fi
        fi
    fi
    rm -f "$installer"
    warn "uv 官方安装源失败，切换镜像源。"
    local mirrored
    if mirrored="$(install_uv_from_mirror "$bin_dir" 2>/dev/null)" && [[ -x "$mirrored" ]]; then
        printf '%s\n' "$mirrored"
        return 0
    fi
    fail "uv 下载或安装失败。请检查网络连接，或先手动安装 uv 后重新运行。"
}

uv_sync_with_fallback() {
    local uv_exe="$1"
    local sync_args=(sync --inexact --no-install-package torch)
    log "正在同步 Python 环境（uv sync，官方 PyPI 优先）..."
    if "$uv_exe" "${sync_args[@]}"; then
        return 0
    fi

    warn "官方 PyPI 同步失败，切换国内镜像源重试..."
    local lock_file="$PROJECT_ROOT/uv.lock"
    local lock_backup=""
    if [[ -f "$lock_file" ]]; then
        lock_backup="$(mktemp "${TMPDIR:-/tmp}/moremtqe-uv-lock.XXXXXX")"
        cp "$lock_file" "$lock_backup"
    fi
    local synced=0
    local mirror
    for mirror in "https://pypi.tuna.tsinghua.edu.cn/simple" "https://mirrors.aliyun.com/pypi/simple/"; do
        log "使用镜像源：$mirror"
        if "$uv_exe" "${sync_args[@]}" --default-index "$mirror"; then
            synced=1
            break
        fi
        warn "镜像源 $mirror 同步失败。"
    done
    if [[ -n "$lock_backup" ]]; then
        cp "$lock_backup" "$lock_file"
        rm -f "$lock_backup"
    fi
    if [[ $synced -ne 1 ]]; then
        return 1
    fi
    return 0
}

cd "$PROJECT_ROOT"

EXISTING_UV="$(find_uv || true)"
if [[ -n "$UV_HOME_ARG" ]]; then
    SELECTED_UV_HOME="$(expand_path "$UV_HOME_ARG")"
elif [[ -n "${UV_HOME:-}" ]]; then
    SELECTED_UV_HOME="$(expand_path "$UV_HOME")"
elif [[ -n "$EXISTING_UV" ]]; then
    UV_DIR="$(dirname "$EXISTING_UV")"
    if [[ "$(basename "$UV_DIR")" == "bin" ]]; then
        SELECTED_UV_HOME="$(cd "$(dirname "$UV_DIR")" && pwd)"
    else
        SELECTED_UV_HOME="$(cd "$UV_DIR" && pwd)"
    fi
else
    SELECTED_UV_HOME="${XDG_DATA_HOME:-$HOME/.local/share}/uv"
fi

if [[ $NON_INTERACTIVE -eq 0 && -t 0 && -z "$UV_HOME_ARG" ]]; then
    if [[ -n "$EXISTING_UV" ]]; then
        printf '[MoreMTQE] 已检测到 uv：%s\n' "$EXISTING_UV"
        printf '[MoreMTQE] 当前 uv 数据目录：%s\n' "$SELECTED_UV_HOME"
        read -r -p "按回车继续使用该目录，或输入新的 uv 安装/数据路径: " answer || answer=""
    else
        printf '[MoreMTQE] 未检测到 uv，需要先安装。\n'
        read -r -p "请输入 uv 安装/数据路径（直接回车使用默认 $SELECTED_UV_HOME）: " answer || answer=""
    fi
    if [[ -n "${answer:-}" ]]; then
        SELECTED_UV_HOME="$(expand_path "$answer")"
    fi
fi

LAYOUT_BIN="$SELECTED_UV_HOME/bin"
LAYOUT_CACHE="$SELECTED_UV_HOME/cache"
LAYOUT_PYTHON="$SELECTED_UV_HOME/uvpython"
LAYOUT_TOOLS="$SELECTED_UV_HOME/tools"
LAYOUT_PIP_CACHE="$SELECTED_UV_HOME/cache/pip"
LAYOUT_HF_HOME="$SELECTED_UV_HOME/cache/huggingface"
mkdir -p "$SELECTED_UV_HOME" "$LAYOUT_BIN" "$LAYOUT_CACHE" "$LAYOUT_PYTHON" "$LAYOUT_TOOLS" "$LAYOUT_PIP_CACHE" "$LAYOUT_HF_HOME"

export UV_HOME="$SELECTED_UV_HOME"
export UV_INSTALL_DIR="$LAYOUT_BIN"
export UV_CACHE_DIR="$LAYOUT_CACHE"
export UV_PYTHON_INSTALL_DIR="$LAYOUT_PYTHON"
export UV_PYTHON_BIN_DIR="$LAYOUT_BIN"
export UV_TOOL_DIR="$LAYOUT_TOOLS"
export UV_TOOL_BIN_DIR="$LAYOUT_BIN"
export PIP_CACHE_DIR="$LAYOUT_PIP_CACHE"
export HF_HOME="$LAYOUT_HF_HOME"
export PATH="$LAYOUT_BIN:$PATH"
if [[ -z "${HF_ENDPOINT:-}" ]]; then
    export HF_ENDPOINT="https://hf-mirror.com"
fi

printf '\n[MoreMTQE] uv 环境路径：\n'
printf '  UV_HOME               = %s\n' "$UV_HOME"
printf '  UV_INSTALL_DIR        = %s\n' "$UV_INSTALL_DIR"
printf '  UV_CACHE_DIR          = %s\n' "$UV_CACHE_DIR"
printf '  UV_PYTHON_INSTALL_DIR = %s\n' "$UV_PYTHON_INSTALL_DIR"
printf '  UV_TOOL_DIR           = %s\n' "$UV_TOOL_DIR"
printf '  UV_TOOL_BIN_DIR       = %s\n' "$UV_TOOL_BIN_DIR"
printf '  PIP_CACHE_DIR         = %s\n' "$PIP_CACHE_DIR"
printf '  HF_HOME               = %s\n\n' "$HF_HOME"

UV_EXE="$LAYOUT_BIN/uv"
if [[ ! -x "$UV_EXE" ]]; then
    if [[ $SKIP_INSTALL -eq 1 ]]; then
        fail "未找到 uv 可执行文件：$UV_EXE（当前指定了 --skip-install）"
    fi
    UV_EXE="$(install_uv "$SELECTED_UV_HOME")"
    log "uv 安装完成：$UV_EXE"
else
    log "使用 uv：$UV_EXE"
fi

"$UV_EXE" --version || fail "uv 无法正常运行：$UV_EXE"

VENV_PYTHON="$PROJECT_ROOT/.venv/bin/python"
if [[ ! -x "$VENV_PYTHON" ]]; then
    VENV_PYTHON="$PROJECT_ROOT/.venv/bin/python3"
fi

if [[ $SKIP_SYNC -eq 0 ]]; then
    if ! uv_sync_with_fallback "$UV_EXE"; then
        if [[ -x "$VENV_PYTHON" ]] && "$VENV_PYTHON" -c "import moremtqe" >/dev/null 2>&1; then
            warn "依赖同步失败，但现有 Python 环境仍可用；保留原环境继续启动。"
        else
            fail "uv sync 在官方源和国内镜像源均失败"
        fi
    fi
fi

if [[ $SKIP_SETUP -eq 0 ]]; then
    if [[ ! -x "$VENV_PYTHON" ]]; then
        fail "未找到项目虚拟环境 Python：$VENV_PYTHON"
    fi
    setup_args=(-m moremtqe.setup --uv "$UV_EXE")
    if [[ $NON_INTERACTIVE -eq 1 ]]; then
        setup_args+=(--non-interactive)
    fi
    if [[ -n "$TORCH_PROFILE" ]]; then
        setup_args+=(--profile "$TORCH_PROFILE")
    fi
    if [[ -n "$TORCH_VERSION" ]]; then
        setup_args+=(--torch-version "$TORCH_VERSION")
    fi
    if [[ $FORCE_TORCH_REINSTALL -eq 1 ]]; then
        setup_args+=(--force)
    fi
    if [[ $SKIP_MODELS -eq 1 ]]; then
        setup_args+=(--skip-models)
    fi
    printf '\n[MoreMTQE] 正在运行环境配置（PyTorch 后端与模型文件）...\n'
    MOREMTQE_UV_EXE="$UV_EXE" "$VENV_PYTHON" "${setup_args[@]}"
fi

if [[ $SKIP_LAUNCH -eq 0 ]]; then
    printf '\n[MoreMTQE] 正在启动 WebUI...\n'
    "$VENV_PYTHON" -m moremtqe ui
fi
