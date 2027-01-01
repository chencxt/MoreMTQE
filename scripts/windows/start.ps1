# MoreMTQE Windows 一键启动 / uv 环境配置脚本
# 功能：
#   1. 检测 uv；未安装时提示用户输入 uv 安装路径并自动安装；
#   2. 根据 uv 根目录自动派生 UV_CACHE_DIR / UV_PYTHON_INSTALL_DIR /
#      UV_TOOL_DIR / UV_TOOL_BIN_DIR / PIP_CACHE_DIR / HF_HOME 等环境变量；
#   3. 持久化到当前用户环境变量（写入用户 PATH），并同步依赖、启动 WebUI。
#
# 直接运行（不启动 WebUI，仅配置 uv 环境）示例：
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\start.ps1 `
#       -UvHome D:\Tools\uv -ConfigureOnly

[CmdletBinding()]
param(
    [string]$UvHome = "",
    [switch]$NonInteractive,
    [switch]$NoPersist,
    [switch]$SkipInstall,
    [switch]$SkipSync,
    [switch]$SkipLaunch,
    [switch]$ConfigureOnly
)

$ErrorActionPreference = "Stop"

if ($ConfigureOnly) {
    $SkipSync = $true
    $SkipLaunch = $true
}

$script:ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Resolve-UvPath {
    param([Parameter(Mandatory = $true)][string]$RawPath)
    $value = $RawPath.Trim().Trim('"').Trim("'")
    if ([string]::IsNullOrWhiteSpace($value)) {
        throw "路径不能为空"
    }
    $value = [Environment]::ExpandEnvironmentVariables($value)
    if (-not [IO.Path]::IsPathRooted($value)) {
        $value = Join-Path $script:ProjectRoot $value
    }
    $full = [IO.Path]::GetFullPath($value)
    $root = [IO.Path]::GetPathRoot($full)
    if ($full.TrimEnd('\', '/') -ieq $root.TrimEnd('\', '/')) {
        throw "不能直接使用盘符根目录：$full"
    }
    return $full.TrimEnd('\', '/')
}

function Get-UvLayout {
    param([Parameter(Mandatory = $true)][string]$HomePath)
    return [pscustomobject]@{
        Home        = $HomePath
        BinDir      = Join-Path $HomePath "bin"
        CacheDir    = Join-Path $HomePath "cache"
        PythonDir   = Join-Path $HomePath "uvpython"
        ToolsDir    = Join-Path $HomePath "tools"
        PipCacheDir = Join-Path (Join-Path $HomePath "cache") "pip"
        HfHome      = Join-Path (Join-Path $HomePath "cache") "huggingface"
    }
}

function Find-UvExecutable {
    $command = Get-Command uv -ErrorAction SilentlyContinue
    if ($null -ne $command) {
        if ($command.Source) { return $command.Source }
        if ($command.Path) { return $command.Path }
    }
    $candidates = @()
    if (-not [string]::IsNullOrWhiteSpace($env:UV_HOME)) {
        $candidates += (Join-Path (Join-Path $env:UV_HOME "bin") "uv.exe")
        $candidates += (Join-Path $env:UV_HOME "uv.exe")
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $candidates += (Join-Path (Join-Path (Join-Path $env:LOCALAPPDATA "Programs") "uv") "uv.exe")
    }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $candidates += (Join-Path (Join-Path (Join-Path $env:USERPROFILE ".local") "bin") "uv.exe")
    }
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return $candidate
        }
    }
    return $null
}

function Get-DefaultUvHome {
    param([string]$ExistingUv)
    if (-not [string]::IsNullOrWhiteSpace($env:UV_HOME)) {
        try {
            return (Resolve-UvPath $env:UV_HOME)
        } catch {
            # 忽略无效的旧 UV_HOME，继续推断
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($ExistingUv)) {
        $exeDir = Split-Path -Parent $ExistingUv
        if ((Split-Path -Leaf $exeDir) -ieq "bin") {
            return (Resolve-UvPath (Split-Path -Parent $exeDir))
        }
        return (Resolve-UvPath $exeDir)
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        return (Resolve-UvPath (Join-Path $env:LOCALAPPDATA "uv"))
    }
    return (Resolve-UvPath (Join-Path $script:ProjectRoot "uv"))
}

function New-UvDirectories {
    param([Parameter(Mandatory = $true)]$Layout)
    $directories = @(
        $Layout.Home,
        $Layout.BinDir,
        $Layout.CacheDir,
        $Layout.PythonDir,
        $Layout.ToolsDir,
        $Layout.PipCacheDir,
        $Layout.HfHome
    )
    foreach ($directory in $directories) {
        if (-not (Test-Path -LiteralPath $directory)) {
            New-Item -ItemType Directory -Path $directory -Force | Out-Null
        }
    }
}

function Install-Uv {
    param([Parameter(Mandatory = $true)]$Layout)
    $installerUrl = "https://astral.sh/uv/install.ps1"
    if (-not [string]::IsNullOrWhiteSpace($env:MOREMTQE_UV_INSTALLER_URL)) {
        $installerUrl = $env:MOREMTQE_UV_INSTALLER_URL
    }
    Write-Host "[MoreMTQE] 未检测到 uv，开始安装到 $($Layout.BinDir) ..." -ForegroundColor Cyan
    Write-Host "[MoreMTQE] 安装脚本：$installerUrl"
    $installerPath = Join-Path ([IO.Path]::GetTempPath()) ("moremtqe-uv-install-" + [Guid]::NewGuid().ToString("N") + ".ps1")
    $oldInstallDir = $env:UV_INSTALL_DIR
    $oldNoModifyPath = $env:UV_NO_MODIFY_PATH
    try {
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        } catch {
            # 老版本 .NET 可能不支持修改，忽略
        }
        Invoke-WebRequest -UseBasicParsing -Uri $installerUrl -OutFile $installerPath
        $env:UV_INSTALL_DIR = $Layout.BinDir
        $env:UV_NO_MODIFY_PATH = "1"
        & powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File $installerPath 2>&1 | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw "uv 安装脚本退出码 $LASTEXITCODE"
        }
    } catch {
        throw "uv 下载或安装失败：$($_.Exception.Message)。请检查网络连接，或先手动安装 uv 后重新运行。"
    } finally {
        if ($null -eq $oldInstallDir) {
            Remove-Item Env:UV_INSTALL_DIR -ErrorAction SilentlyContinue
        } else {
            $env:UV_INSTALL_DIR = $oldInstallDir
        }
        if ($null -eq $oldNoModifyPath) {
            Remove-Item Env:UV_NO_MODIFY_PATH -ErrorAction SilentlyContinue
        } else {
            $env:UV_NO_MODIFY_PATH = $oldNoModifyPath
        }
        Remove-Item -LiteralPath $installerPath -Force -ErrorAction SilentlyContinue
    }
    $installed = Join-Path $Layout.BinDir "uv.exe"
    if (-not (Test-Path -LiteralPath $installed -PathType Leaf)) {
        throw "uv 安装完成但未找到可执行文件：$installed"
    }
    return $installed
}

function Set-MoreMtqeUvEnvironment {
    param(
        [Parameter(Mandatory = $true)]$Layout,
        [switch]$NoPersist
    )
    $variables = [ordered]@{
        "UV_HOME"              = $Layout.Home
        "UV_INSTALL_DIR"       = $Layout.BinDir
        "UV_CACHE_DIR"         = $Layout.CacheDir
        "UV_PYTHON_INSTALL_DIR" = $Layout.PythonDir
        "UV_PYTHON_BIN_DIR"    = $Layout.BinDir
        "UV_TOOL_DIR"          = $Layout.ToolsDir
        "UV_TOOL_BIN_DIR"      = $Layout.BinDir
        "PIP_CACHE_DIR"        = $Layout.PipCacheDir
        "HF_HOME"              = $Layout.HfHome
    }
    foreach ($entry in $variables.GetEnumerator()) {
        $name = $entry.Key
        $value = $entry.Value
        Set-Item -Path ("Env:" + $name) -Value $value
        if (-not $NoPersist) {
            [Environment]::SetEnvironmentVariable($name, $value, "User")
        }
    }

    $binDir = $Layout.BinDir.TrimEnd('\', '/')
    if (-not $NoPersist) {
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $parts = @()
        if (-not [string]::IsNullOrWhiteSpace($userPath)) {
            $parts = $userPath -split ";"
        }
        $newParts = @($Layout.BinDir)
        foreach ($part in $parts) {
            $trimmed = $part.Trim()
            if ([string]::IsNullOrWhiteSpace($trimmed)) { continue }
            if ($trimmed.TrimEnd('\', '/') -ieq $binDir) { continue }
            $newParts += $trimmed
        }
        [Environment]::SetEnvironmentVariable("Path", ($newParts -join ";"), "User")
    }

    $currentParts = @()
    foreach ($part in ($env:Path -split ";")) {
        if ([string]::IsNullOrWhiteSpace($part)) { continue }
        if ($part.Trim().TrimEnd('\', '/') -ieq $binDir) { continue }
        $currentParts += $part
    }
    $env:Path = (@($Layout.BinDir) + $currentParts) -join ";"

    if ([string]::IsNullOrWhiteSpace($env:HF_ENDPOINT)) {
        $env:HF_ENDPOINT = "https://hf-mirror.com"
    }
}

function Write-UvEnvironmentSummary {
    param([Parameter(Mandatory = $true)]$Layout)
    Write-Host ""
    Write-Host "[MoreMTQE] uv 环境路径：" -ForegroundColor Cyan
    Write-Host "  UV_HOME               = $($Layout.Home)"
    Write-Host "  UV_INSTALL_DIR        = $($Layout.BinDir)"
    Write-Host "  UV_CACHE_DIR          = $($Layout.CacheDir)"
    Write-Host "  UV_PYTHON_INSTALL_DIR = $($Layout.PythonDir)"
    Write-Host "  UV_TOOL_DIR           = $($Layout.ToolsDir)"
    Write-Host "  UV_TOOL_BIN_DIR       = $($Layout.BinDir)"
    Write-Host "  PIP_CACHE_DIR         = $($Layout.PipCacheDir)"
    Write-Host "  HF_HOME               = $($Layout.HfHome)"
    Write-Host ""
}

try {
    Set-Location -LiteralPath $script:ProjectRoot

    $existingUv = Find-UvExecutable
    $defaultUvHome = Get-DefaultUvHome -ExistingUv $existingUv
    $selectedUvHome = ""

    if (-not [string]::IsNullOrWhiteSpace($UvHome)) {
        $selectedUvHome = Resolve-UvPath $UvHome
    } elseif ($NonInteractive) {
        $selectedUvHome = $defaultUvHome
        if ($existingUv) {
            Write-Host "[MoreMTQE] 检测到 uv：$existingUv"
        } else {
            Write-Host "[MoreMTQE] 未检测到 uv，将安装到默认路径：$defaultUvHome"
        }
    } elseif ($existingUv) {
        Write-Host "[MoreMTQE] 检测到 uv：$existingUv" -ForegroundColor Green
        Write-Host "[MoreMTQE] 当前 uv 数据目录：$defaultUvHome"
        while ($true) {
            $answer = Read-Host "按回车继续使用该目录，或输入新的 uv 安装/数据路径"
            try {
                if ([string]::IsNullOrWhiteSpace($answer)) {
                    $selectedUvHome = $defaultUvHome
                } else {
                    $selectedUvHome = Resolve-UvPath $answer
                }
                break
            } catch {
                Write-Host "[MoreMTQE] 路径无效：$($_.Exception.Message)" -ForegroundColor Red
            }
        }
    } else {
        Write-Host "[MoreMTQE] 未检测到 uv，需要先安装。" -ForegroundColor Yellow
        while ($true) {
            $answer = Read-Host "请输入 uv 安装路径（直接回车使用默认路径 $defaultUvHome）"
            try {
                if ([string]::IsNullOrWhiteSpace($answer)) {
                    $selectedUvHome = $defaultUvHome
                } else {
                    $selectedUvHome = Resolve-UvPath $answer
                }
                break
            } catch {
                Write-Host "[MoreMTQE] 路径无效：$($_.Exception.Message)" -ForegroundColor Red
            }
        }
    }

    $layout = Get-UvLayout -HomePath $selectedUvHome
    New-UvDirectories -Layout $layout
    Set-MoreMtqeUvEnvironment -Layout $layout -NoPersist:$NoPersist
    Write-UvEnvironmentSummary -Layout $layout

    $uvExe = Join-Path $layout.BinDir "uv.exe"
    if (-not (Test-Path -LiteralPath $uvExe -PathType Leaf)) {
        if ($SkipInstall) {
            throw "未找到 uv 可执行文件：$uvExe（当前指定了 -SkipInstall）"
        }
        $uvExe = Install-Uv -Layout $layout
        Write-Host "[MoreMTQE] uv 安装完成：$uvExe" -ForegroundColor Green
    } else {
        Write-Host "[MoreMTQE] 使用 uv：$uvExe" -ForegroundColor Green
    }

    & $uvExe --version
    if ($LASTEXITCODE -ne 0) {
        throw "uv 无法正常运行：$uvExe"
    }

    if ($NoPersist) {
        Write-Host "[MoreMTQE] 已跳过写入用户环境变量（-NoPersist）。"
    } else {
        Write-Host "[MoreMTQE] 已将 uv 相关环境变量和 PATH 写入当前用户环境变量。" -ForegroundColor Green
    }

    if (-not $SkipSync) {
        Write-Host ""
        Write-Host "[MoreMTQE] 正在同步 Python 环境（uv sync）..." -ForegroundColor Cyan
        & $uvExe sync
        if ($LASTEXITCODE -ne 0) {
            throw "uv sync 失败，退出码 $LASTEXITCODE"
        }
    }

    if (-not $SkipLaunch) {
        Write-Host ""
        Write-Host "[MoreMTQE] 正在启动 WebUI（uv run moremtqe ui）..." -ForegroundColor Cyan
        & $uvExe run moremtqe ui
        if ($LASTEXITCODE -ne 0) {
            throw "WebUI 启动失败，退出码 $LASTEXITCODE"
        }
    }
} catch {
    Write-Host ""
    Write-Host "[MoreMTQE] 错误：$($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
