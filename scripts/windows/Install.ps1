#Requires -Version 5.1
param([switch]$Diagnostics, [switch]$Offline, [switch]$AcceptInstall, [switch]$AutoUpgrade)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$utf8 = [Text.UTF8Encoding]::new($false)
$code = 'ER01'
$launcher = $PSScriptRoot
$base = Join-Path $env:LOCALAPPDATA 'EasyRAG-Plugin'
$market = Join-Path $base 'marketplace'
$plugin = 'easyrag@easyrag-local'
$uvSha = '44ec1fe3af839f87370dcf0400c0cab917cc1ce697d563e860fc7d9ed72655e7'
$exeSha = '8b195342b08f0df907ec9341a6e6b9fd1a0b30db2a2e8bf8fb0552d8bf94f59c'
$wheel = 'https://files.pythonhosted.org/packages/79/99/8af4a92b99a8a4823297c26df727fe957267e03e1196e3caa803c3f6ccb2/uv-0.11.17-py3-none-win_amd64.whl'
$script:codex = (Get-Command codex.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (!$script:codex -and (Get-Command Get-AppxPackage -ErrorAction SilentlyContinue)) {
    $app = Get-AppxPackage -Name OpenAI.Codex -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($app) {
        $candidate = Join-Path $app.InstallLocation 'app\resources\codex.exe'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $script:codex = $candidate }
    }
}
function Assert-RegularPath([string]$path) {
    if ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw '目录或文件是链接，请选择普通本地目录。'
    }
}
function Test-Hash([string]$path, [string]$expected) {
    return ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -eq $expected)
}
function Get-ReleaseFiles([string]$root) {
    Assert-RegularPath $root
    foreach ($item in Get-ChildItem -LiteralPath $root -Force) {
        Assert-RegularPath $item.FullName
        if ($item.PSIsContainer) { Get-ReleaseFiles $item.FullName }
        else { $item.FullName }
    }
}
function Read-Package {
    $info = Get-Content -LiteralPath (Join-Path $launcher 'manifest.json') -Encoding UTF8 -Raw | ConvertFrom-Json
    if ($info.version -notmatch '^\d+\.\d+\.\d+$') { throw '无效版本。' }
    $files = @(Get-ReleaseFiles $launcher)
    $checks = @($info.sha256.PSObject.Properties)
    if ($files.Count -ne ($checks.Count + 1)) { throw '安装包文件不完整或含多余文件。' }
    foreach ($item in $checks) {
        if ($item.Name -notmatch '^(marketplace/[\w./-]+|Install\.ps1|Install\.cmd|ReadMe\.html|Diagnostics\.cmd|LICENSE|THIRD_PARTY\.md)$' -or
            $item.Name.Contains('..')) { throw '文件名异常。' }
        $p = Join-Path $launcher $item.Name
        if ($files -notcontains $p -or !(Test-Hash $p $item.Value)) { throw '安装文件校验未通过。' }
    }
    return $info
}
function Get-LocalUv {
    $existing = Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($existing) {
        $v = & $existing.Source --version
        if ($LASTEXITCODE -eq 0 -and $v -match '^uv (\d+\.\d+\.\d+)' -and [version]$Matches[1] -ge [version]'0.9.0') {
            return $existing.Source
        }
    }
    $stored = Join-Path $base 'uv-0.11.17.exe'
    if (Test-Path -LiteralPath $stored) {
        Assert-RegularPath $stored
        if (!(Test-Hash $stored $exeSha)) { throw '已有安装工具校验失败。请联系项目维护者。' }
        return $stored
    }
    if ($Offline) { throw '离线缺少 uv，请允许联网后重试。' }
    Write-Host '从 PyPI 获取 uv 0.11.17，约 24 MiB。'
    $download = Join-Path $job 'uv.whl'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing -Uri $wheel -OutFile $download -TimeoutSec 120
    if (!(Test-Hash $download $uvSha)) { throw '下载包校验失败。' }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($download)
    $tempExe = Join-Path $job 'uv.exe'
    try {
        $entry = $zip.GetEntry('uv-0.11.17.data/scripts/uv.exe')
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $tempExe)
    } finally { $zip.Dispose() }
    if (!(Test-Hash $tempExe $exeSha)) { throw '工具校验失败。' }
    [IO.File]::Move($tempExe, $stored)
    return $stored
}
function Move-ManagedMarket([string]$from, [string]$to) {
    foreach ($path in @($from, $to)) {
        if ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($path)) -ne $base -or
            [IO.Path]::GetFileName($path) -notmatch '^(marketplace|stage-[a-f0-9]{12}|previous-[a-f0-9]{12})$') {
            throw '安装目录越界。'
        }
    }
    Assert-RegularPath $base
    Assert-RegularPath $from
    [IO.Directory]::Move($from, $to)
}
function Invoke-PluginCommand {
    $result = & $script:codex plugin @args
    if ($LASTEXITCODE) { throw 'Codex 插件管理命令失败。' }
    return $result
}
try {
    [Console]::OutputEncoding = $utf8
    if ($Diagnostics) {
        $summary = [ordered]@{Windows64=[Environment]::Is64BitOperatingSystem; CodexFound=[bool]$script:codex
            PowerShell=$PSVersionTable.PSVersion.ToString(); ManagedMarket=(Test-Path -LiteralPath $market)
            PackageVerified=$false; Version=$null}
        try { $summary.Version = (Read-Package).version; $summary.PackageVerified = $true } catch {}
        $summary | ConvertTo-Json
        if (!$summary.PackageVerified -or !$summary.CodexFound) { exit 1 }
        exit 0
    }
    if (!$script:codex -or [Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString() -ne 'X64') { throw '需要 Windows x64 和可用的 Codex CLI。' }
    $code = 'ER02'
    Write-Host '[1/5] 正在校验安装包'
    $meta = Read-Package
    $version = $meta.version
    $code = 'ER03'
    if ([IO.DriveInfo]::new([IO.Path]::GetPathRoot($base)).AvailableFreeSpace -lt 1GB) { throw '请先预留至少 1 GiB 空间。' }
    if (Test-Path -LiteralPath $base) { Assert-RegularPath $base }
    $code = 'ER05'
    $registry = (Invoke-PluginCommand marketplace list --json | Out-String | ConvertFrom-Json).marketplaces
    $old = @($registry | Where-Object { $_.name -eq 'easyrag-local' })
    if ($old.Count -and ($old.Count -ne 1 -or $old[0].root -ne $market)) {
        throw '发现其他来源的 EasyRAG 市场，已保留原配置并停止。'
    }
    $prior = Test-Path -LiteralPath $market
    if ($AutoUpgrade -and (!$prior -or !$old.Count)) { throw '自动升级仅适用于现有受管理安装。' }
    if ($prior) {
        Assert-RegularPath $market
        if (!(Test-Path -LiteralPath (Join-Path $market '.easyrag-managed') -PathType Leaf)) { throw '已有非本安装器创建的市场。' }
    }
    Write-Host "EasyRAG $version 将安装到 $base"
    Write-Host '安装不接入文献，不创建或更新索引。安装后可在接入资料时确认范围。'
    Write-Host '符合要求的 NVIDIA 独显默认安装 Qwen3-Embedding-0.6B Q8、Qwen3-Reranker-0.6B Q8 和 PaddleOCR-VL-1.8。'
    Write-Host '三套模型约 3.21 GB，缺少运行库时另需下载约 2 GB 及其他依赖。优先复用本机已校验组件。'
    Write-Host '未检测到兼容独显时，保留基础检索和 CPU 语义检索入口。'
    if (!$Offline) { Write-Host '确认后将从 PyPI、uv 的 Python 分发源、Hugging Face、GitHub 和 PyTorch 下载缺失组件。' }
    if (!$AcceptInstall) {
        $reply = Read-Host '输入 Y 同意安装及所需下载，O 仅用离线缓存，其他输入取消'
        if ($reply -eq 'O') { $Offline = $true }
        elseif ($reply -ne 'Y') { Write-Host '已取消。'; exit 0 }
    }
    $code = 'ER04'
    Write-Host '[2/5] 准备独立环境'
    $id = [guid]::NewGuid().ToString('N').Substring(0,12)
    $job = Join-Path $base "v$version-$id"
    $stage = Join-Path $base "stage-$id"
    $previous = Join-Path $base "previous-$id"
    [IO.Directory]::CreateDirectory($job) | Out-Null
    $uv = Get-LocalUv
    Copy-Item -LiteralPath (Join-Path $launcher 'marketplace') -Destination $stage -Recurse -Force
    $package = Join-Path $stage 'plugins\easyrag'
    $runtime = Join-Path $job 'runtime'
    $env:UV_PROJECT_ENVIRONMENT = $runtime
    $env:PYTHONUTF8 = '1'
    if ($Offline) { $env:UV_OFFLINE = '1'; $env:UV_PYTHON_DOWNLOADS = 'never' }
    Write-Host '[3/5] 按锁文件准备 Python 3.11 和依赖，首次可能需要几分钟'
    & $uv sync --project $package --no-config --locked --no-editable --no-dev --link-mode copy --python 3.11
    if ($LASTEXITCODE) { throw '环境准备失败。检查网络、代理或离线缓存后重试。' }
    $python = Join-Path $runtime 'Scripts\python.exe'
    $health = Join-Path $job 'health-check'
    [IO.Directory]::CreateDirectory($health) | Out-Null
    $reported = & $python -I -m easyrag.updater --smoke $health
    if ($LASTEXITCODE -or $reported -ne $version) { throw '运行组件自检失败。' }
    $code = 'ER07'
    $settings = @{PYTHONUTF8='1';UV_PROJECT_ENVIRONMENT=$runtime}
    if ($AutoUpgrade) {
        Write-Host '[4/5] 复用现有组件配置'
        $oldMcp = Join-Path $market 'plugins\easyrag\.mcp.json'
        Assert-RegularPath $oldMcp
        $models = (Get-Content -LiteralPath $oldMcp -Encoding UTF8 -Raw | ConvertFrom-Json).mcpServers.easyrag.env
        if (!$models) { throw '无法读取原组件配置，已停止自动升级。' }
    } else {
        Write-Host '[4/5] 检测独显，准备并验证标准组件'
        $components = Join-Path $job 'components.json'
        $options = @('-I','-B','-X','utf8','-m','easyrag.components','--uv',$uv,'--output',$components)
        if ($Offline) { $options += '--offline' }
        & $python @options
        if ($LASTEXITCODE) { throw '组件检查失败。已保留已有插件和模型，可根据上方提示修复后重试。' }
        $models = Get-Content -LiteralPath $components -Encoding UTF8 -Raw | ConvertFrom-Json
    }
    foreach ($item in $models.PSObject.Properties) {
        if ($AutoUpgrade -and $item.Name -in @('PYTHONUTF8','UV_PROJECT_ENVIRONMENT')) { continue }
        if ($item.Name -notmatch '^EASYRAG_[A-Z_]+$' -or $item.Value -isnot [string]) { throw '组件配置无效。' }
        $settings[$item.Name] = $item.Value
    }
    $mapping = @{mcpServers=@{easyrag=@{command=$python;cwd='.';args=@('-I','-X','utf8','-m','easyrag.cli','mcp')
        startup_timeout_sec=120;tool_timeout_sec=600;env=$settings}}}
    [IO.File]::WriteAllText((Join-Path $package '.mcp.json'), ($mapping | ConvertTo-Json -Depth 8), $utf8)
    [IO.File]::WriteAllText((Join-Path $stage '.easyrag-managed'), $version, $utf8)
    $code = 'ER06'
    Write-Host '[5/5] 向 Codex 注册并检查版本'
    if ($prior) { Move-ManagedMarket $market $previous }
    $added = $false
    try {
        Move-ManagedMarket $stage $market
        if (!$old.Count) { Invoke-PluginCommand marketplace add $market | Out-Null; $added = $true }
        Invoke-PluginCommand add $plugin | Out-Null
        $entries = (Invoke-PluginCommand list --marketplace easyrag-local --json | Out-String | ConvertFrom-Json).installed
        if (!($entries | Where-Object { $_.pluginId -eq $plugin -and $_.enabled -and $_.version -eq $version })) {
            throw '未确认插件已启用。'
        }
        $reported = & $python -I -m easyrag.updater --smoke $health
        if ($LASTEXITCODE -or $reported -ne $version) { throw '注册后的运行组件自检失败。' }
    } catch {
        if (Test-Path -LiteralPath $market) { Move-ManagedMarket $market $stage }
        if ($prior) { Move-ManagedMarket $previous $market }
        if ($prior -and $old.Count) { Invoke-PluginCommand add $plugin | Out-Null }
        elseif ($added) { Invoke-PluginCommand marketplace remove easyrag-local | Out-Null }
        throw
    }
    Write-Host "EasyRAG $version 已安装。请重启 Codex，打开新对话。"
    if ($version -ne '0.1.87') { Write-Host '试试「用 EasyRAG 找找这台电脑上的文献库和笔记库，让我选一个接入。」' }
} catch {
    Write-Host "[$code] $($_.Exception.Message)" -ForegroundColor Red
    Write-Host '详见 ReadMe.html。请勿公开发送含路径的控制台记录。'
    exit 1
}
