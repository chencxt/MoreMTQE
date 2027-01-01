# MoreMTQE Windows 一键启动 / uv 环境配置脚本
# 功能：
#   1. 检测 uv；未安装时提示用户输入 uv 安装路径并自动安装；
#   2. 根据 uv 根目录自动派生 UV_CACHE_DIR / UV_PYTHON_INSTALL_DIR /
#      UV_TOOL_DIR / UV_TOOL_BIN_DIR / PIP_CACHE_DIR / HF_HOME 等环境变量；
#   3. 持久化到当前用户环境变量（写入用户 PATH）；
#   4. 官方源失败时改用国内镜像同步依赖，调用更多环境配置模块
#      `python -m moremtqe.setup`（PyTorch 后端、模型文件等），然后启动 WebUI。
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
    [Alias("SkipTorchBootstrap")]
    [switch]$SkipSetup,
    [switch]$ForceTorchReinstall,
    [string]$TorchProfile = "",
    [string]$TorchVersion = "",
    [switch]$SkipModels,
    [switch]$ConfigureOnly
)

$ErrorActionPreference = "Stop"

if ($ConfigureOnly) {
    $SkipSync = $true
    $SkipLaunch = $true
    $SkipSetup = $true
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

function Find-SystemPython {
    $command = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $command) {
        $exe = $null
        if ($command.Source) { $exe = $command.Source }
        elseif ($command.Path) { $exe = $command.Path }
        if ($exe -and (Test-Path -LiteralPath $exe -PathType Leaf)) {
            return @($exe)
        }
    }
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $py) {
        $exe = $null
        if ($py.Source) { $exe = $py.Source }
        elseif ($py.Path) { $exe = $py.Path }
        if ($exe -and (Test-Path -LiteralPath $exe -PathType Leaf)) {
            return @($exe, "-3")
        }
    }
    return $null
}

function Install-UvFromMirror {
    param([Parameter(Mandatory = $true)]$Layout)
    $pythonCommand = @(Find-SystemPython)
    if ($pythonCommand.Count -eq 0 -or $null -eq $pythonCommand[0]) {
        throw "未找到可用的系统 Python，无法从 PyPI 镜像安装 uv"
    }
    $pythonExe = $pythonCommand[0]
    $pythonPrefixArgs = @()
    if ($pythonCommand.Count -gt 1) {
        $pythonPrefixArgs = @($pythonCommand[1..($pythonCommand.Count - 1)])
    }
    $mirrors = @(
        "https://pypi.tuna.tsinghua.edu.cn/simple",
        "https://mirrors.aliyun.com/pypi/simple/"
    )
    $lastError = ""
    foreach ($mirror in $mirrors) {
        $tempDir = Join-Path ([IO.Path]::GetTempPath()) ("moremtqe-uv-wheel-" + [Guid]::NewGuid().ToString("N"))
        try {
            New-Item -ItemType Directory -Path $tempDir -Force | Out-Null
            Write-Host "[MoreMTQE] 官方安装脚本失败，改从 PyPI 镜像安装 uv：$mirror" -ForegroundColor Yellow
            & $pythonExe @pythonPrefixArgs -m pip install --disable-pip-version-check --no-deps --target $tempDir --index-url $mirror uv 2>&1 | Out-Host
            if ($LASTEXITCODE -ne 0) {
                throw "pip 安装 uv 失败，退出码 $LASTEXITCODE"
            }
            $candidate = Join-Path (Join-Path $tempDir "bin") "uv.exe"
            if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
                $candidate = Join-Path $tempDir "uv.exe"
            }
            if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
                throw "镜像源安装完成但未找到 uv.exe"
            }
            $installed = Join-Path $Layout.BinDir "uv.exe"
            Copy-Item -LiteralPath $candidate -Destination $installed -Force
            return $installed
        } catch {
            $lastError = $_.Exception.Message
            Write-Host "[MoreMTQE] 镜像源 $mirror 安装 uv 失败：$lastError" -ForegroundColor Yellow
        } finally {
            Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    throw "所有 PyPI 镜像均无法安装 uv：$lastError"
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
    $officialError = $null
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
        $officialError = $_.Exception.Message
        Write-Host "[MoreMTQE] uv 官方安装源失败：$officialError" -ForegroundColor Yellow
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
        try {
            $installed = Install-UvFromMirror -Layout $Layout
        } catch {
            $mirrorError = $_.Exception.Message
            throw "uv 下载或安装失败。官方源：$officialError；镜像源：$mirrorError。请检查网络连接，或先手动安装 uv 后重新运行。"
        }
    }
    if (-not (Test-Path -LiteralPath $installed -PathType Leaf)) {
        throw "uv 安装完成但未找到可执行文件：$installed"
    }
    return $installed
}

function Invoke-MoreMtqeUvSync {
    param(
        [Parameter(Mandatory = $true)][string]$UvExe,
        [Parameter(Mandatory = $true)][string]$ProjectRoot
    )
    $syncArgs = @("sync", "--inexact", "--no-install-package", "torch")
    Write-Host "[MoreMTQE] 正在同步 Python 环境（uv sync，官方 PyPI 优先）..." -ForegroundColor Cyan
    & $UvExe @syncArgs
    if ($LASTEXITCODE -eq 0) {
        return
    }

    Write-Host "[MoreMTQE] 官方 PyPI 同步失败，切换国内镜像源重试..." -ForegroundColor Yellow
    $lockPath = Join-Path $ProjectRoot "uv.lock"
    $lockBackup = $null
    if (Test-Path -LiteralPath $lockPath -PathType Leaf) {
        $lockBackup = [IO.File]::ReadAllBytes($lockPath)
    }
    $mirrors = @(
        "https://pypi.tuna.tsinghua.edu.cn/simple",
        "https://mirrors.aliyun.com/pypi/simple/"
    )
    try {
        foreach ($mirror in $mirrors) {
            Write-Host "[MoreMTQE] 使用镜像源：$mirror" -ForegroundColor Cyan
            & $UvExe @syncArgs --default-index $mirror
            if ($LASTEXITCODE -eq 0) {
                return
            }
            Write-Host "[MoreMTQE] 镜像源 $mirror 同步失败。" -ForegroundColor Yellow
        }
    } finally {
        if ($null -ne $lockBackup) {
            try {
                [IO.File]::WriteAllBytes($lockPath, $lockBackup)
            } catch {
                Write-Host "[MoreMTQE] 恢复 uv.lock 失败：$($_.Exception.Message)" -ForegroundColor Yellow
            }
        }
    }
    throw "uv sync 在官方源和国内镜像源均失败"
}

function Test-PythonEnvironmentReady {
    param(
        [Parameter(Mandatory = $true)][string]$PythonExe,
        [Parameter(Mandatory = $true)][string]$ProjectRoot
    )
    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        return $false
    }
    Push-Location -LiteralPath $ProjectRoot
    try {
        & $PythonExe -c "import moremtqe" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        Pop-Location
    }
}

function Invoke-MoreMtqeSetup {
    param(
        [Parameter(Mandatory = $true)][string]$PythonExe,
        [Parameter(Mandatory = $true)][string]$UvExe
    )
    $setupArgs = @("-m", "moremtqe.setup", "--uv", $UvExe)
    if ($NonInteractive) {
        $setupArgs += "--non-interactive"
    }
    if (-not [string]::IsNullOrWhiteSpace($TorchProfile)) {
        $setupArgs += @("--profile", $TorchProfile)
    }
    if (-not [string]::IsNullOrWhiteSpace($TorchVersion)) {
        $setupArgs += @("--torch-version", $TorchVersion)
    }
    if ($ForceTorchReinstall) {
        $setupArgs += "--force"
    }
    if ($SkipModels) {
        $setupArgs += "--skip-models"
    }
    Write-Host ""
    Write-Host "[MoreMTQE] 正在运行环境配置（PyTorch 后端与模型文件）..." -ForegroundColor Cyan
    $oldUvExe = $env:MOREMTQE_UV_EXE
    try {
        $env:MOREMTQE_UV_EXE = $UvExe
        & $PythonExe @setupArgs
        if ($LASTEXITCODE -ne 0) {
            throw "环境配置失败，退出码 $LASTEXITCODE"
        }
    } finally {
        if ($null -eq $oldUvExe) {
            Remove-Item Env:MOREMTQE_UV_EXE -ErrorAction SilentlyContinue
        } else {
            $env:MOREMTQE_UV_EXE = $oldUvExe
        }
    }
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

    $venvPython = Join-Path $script:ProjectRoot ".venv\Scripts\python.exe"

    if (-not $SkipSync) {
        Write-Host ""
        try {
            Invoke-MoreMtqeUvSync -UvExe $uvExe -ProjectRoot $script:ProjectRoot
        } catch {
            if (Test-PythonEnvironmentReady -PythonExe $venvPython -ProjectRoot $script:ProjectRoot) {
                Write-Host "[MoreMTQE] 依赖同步失败，但现有 Python 环境仍可用；保留原环境继续启动。" -ForegroundColor Yellow
            } else {
                throw
            }
        }
    }

    if (-not $SkipSetup) {
        if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
            throw "未找到项目虚拟环境 Python：$venvPython"
        }
        Invoke-MoreMtqeSetup -PythonExe $venvPython -UvExe $uvExe
    }

    if (-not $SkipLaunch) {
        Write-Host ""
        Write-Host "[MoreMTQE] 正在启动 WebUI..." -ForegroundColor Cyan
        & $venvPython -m moremtqe ui
        if ($LASTEXITCODE -ne 0) {
            throw "WebUI 启动失败，退出码 $LASTEXITCODE"
        }
    }
} catch {
    Write-Host ""
    Write-Host "[MoreMTQE] 错误：$($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
