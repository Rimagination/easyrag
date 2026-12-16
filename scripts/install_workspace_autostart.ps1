param(
    [Parameter(Mandatory, ParameterSetName='Install')]
    [string]$PluginDirectory,
    [Parameter(Mandatory, ParameterSetName='Status')]
    [switch]$Status,
    [Parameter(Mandatory, ParameterSetName='Disable')]
    [switch]$Disable,
    [string]$DataDirectory,
    [string]$InstallDirectory,
    [string]$RegressionCases,
    [switch]$UsePluginRuntime,
    [switch]$Activate,
    [ValidateRange(1, 65535)]
    [int]$Port = 8743
)

$ErrorActionPreference = 'Stop'
$startup = [Environment]::GetFolderPath([Environment+SpecialFolder]::Startup)
if (!$startup) { throw 'Windows Startup folder unavailable.' }
$shortcutPath = Join-Path $startup 'EasyRAG PDF Viewer.lnk'
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$enabled = Test-Path -LiteralPath $shortcutPath -PathType Leaf
if ($enabled -and (!$shortcut.WorkingDirectory -or
    $shortcut.Description -ne 'Start the EasyRAG local PDF viewer at sign-in' -or
    $shortcut.Arguments -ne ('"' + (Join-Path $shortcut.WorkingDirectory 'workspace_startup.pyw') + '"') -or
    [IO.Path]::GetFileName($shortcut.TargetPath) -ne 'pythonw.exe')) {
    throw 'The existing shortcut does not belong to EasyRAG. No changes made.'
}
if ($Status -or $Disable) {
    if ($Disable -and $enabled) {
        Remove-Item -LiteralPath $shortcutPath -ErrorAction Stop
        $enabled = $false
    }
    [pscustomobject]@{ EnabledAtSignIn=$enabled; Shortcut=$shortcutPath; Directory=$shortcut.WorkingDirectory }
    return
}
$package = (Resolve-Path -LiteralPath $PluginDirectory).Path
$plugin = Get-Content -LiteralPath (Join-Path $package '.codex-plugin/plugin.json') -Encoding utf8 -Raw | ConvertFrom-Json
if ($plugin.name -ne 'easyrag' -or $plugin.version -notmatch '^\d+\.\d+\.\d+(?:-?rc\.?\d+)?$') {
    throw 'Choose a packaged EasyRAG plugin directory.'
}
$mapping = Get-Content -LiteralPath (Join-Path $package '.mcp.json') -Encoding utf8 -Raw | ConvertFrom-Json
$settings = $mapping.mcpServers.easyrag.env
if (!$DataDirectory -and $settings) { $DataDirectory = $settings.EASYRAG_HOME }
if (!$DataDirectory) { $DataDirectory = $env:EASYRAG_HOME }
if (!$DataDirectory -and $env:LOCALAPPDATA) { $DataDirectory = Join-Path $env:LOCALAPPDATA 'EasyRAG' }
if (!$DataDirectory) { throw 'Choose the existing EasyRAG index directory.' }
$homeDirectory = (Resolve-Path -LiteralPath $DataDirectory).Path
if (!(Test-Path -LiteralPath (Join-Path $homeDirectory 'index.sqlite') -PathType Leaf)) {
    throw 'The selected directory does not contain an EasyRAG index.'
}

if (!$InstallDirectory -and $shortcut.WorkingDirectory -and
    (Test-Path -LiteralPath (Join-Path $shortcut.WorkingDirectory 'viewer.json') -PathType Leaf)) {
    $InstallDirectory = $shortcut.WorkingDirectory
}
if (!$InstallDirectory) { $InstallDirectory = Join-Path $env:LOCALAPPDATA 'EasyRAG\workspace-startup' }
$install = [IO.Path]::GetFullPath($InstallDirectory)
$runtime = Join-Path $install "runtime-$($plugin.version)"
[IO.Directory]::CreateDirectory($install) | Out-Null
$tempDirectory = Join-Path $install 'temp'
[IO.Directory]::CreateDirectory($tempDirectory) | Out-Null
if ($UsePluginRuntime) {
    $runtime = $settings.UV_PROJECT_ENVIRONMENT
    if (!$runtime) { $runtime = Join-Path $package '.venv' }
    $version = & (Join-Path $runtime 'Scripts/python.exe') -I -m easyrag.cli --version
    if ($LASTEXITCODE -or $version -ne $plugin.version) { throw 'The installed viewer and plugin versions differ.' }
} else {
    $oldRuntime = $env:UV_PROJECT_ENVIRONMENT
    try {
        $env:UV_PROJECT_ENVIRONMENT = $runtime
        & uv sync --project $package --locked --no-editable
        if ($LASTEXITCODE) { throw 'Could not install the EasyRAG viewer runtime.' }
    } finally {
        $env:UV_PROJECT_ENVIRONMENT = $oldRuntime
    }
}

$environment = @{ PYTHONUTF8 = '1'; EASYRAG_HOME = $homeDirectory; TEMP = $tempDirectory; TMP = $tempDirectory }
foreach ($name in 'EASYRAG_CONFIG_HOME', 'EASYRAG_ENCODER_CACHE', 'EASYRAG_OLLAMA_MODELS', 'EASYRAG_MANAGED_OLLAMA_URL', 'EASYRAG_COACH_DEVICE') {
    if ($settings -and $settings.$name) { $environment[$name] = [string]$settings.$name }
    elseif ($name -eq 'EASYRAG_CONFIG_HOME' -and $env:EASYRAG_CONFIG_HOME) { $environment[$name] = $env:EASYRAG_CONFIG_HOME }
}
$codexDirectory = $env:CODEX_HOME
if (!$codexDirectory) { $codexDirectory = [Environment]::GetEnvironmentVariable('CODEX_HOME', 'User') }
if ($codexDirectory) { $environment.CODEX_HOME = $codexDirectory }

$launcher = Join-Path $install 'workspace_startup.pyw'
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'workspace_startup.pyw') -Destination $launcher
$config = @{ environment = $environment; python = (Join-Path $runtime 'Scripts\python.exe'); port = $Port; version = $plugin.version }
$caseFile = Join-Path $install 'regression-cases.json'
if ($RegressionCases) {
    $source = (Resolve-Path -LiteralPath $RegressionCases).Path
    if ($source -ne $caseFile) { Copy-Item -LiteralPath $source -Destination $caseFile }
}
if (Test-Path -LiteralPath $caseFile -PathType Leaf) {
    $environment.EASYRAG_READER_LEGACY_WORKSPACE = '1'
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'check_workspace_citations.mjs') -Destination $install
    $node = Get-Command node -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $config.regression_node = if ($node) { $node.Source } else { 'node' }
}
$config | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath (Join-Path $install 'viewer.json') -Encoding utf8

$shortcut.TargetPath = Join-Path $runtime 'Scripts\pythonw.exe'
$shortcut.Arguments = '"' + $launcher + '"'
$shortcut.WorkingDirectory = $install
$shortcut.Description = 'Start the EasyRAG local PDF viewer at sign-in'
$shortcut.Save()
$shortcutPath

if ($Activate) {
    # The previous reader may already be on a fallback port. Only manage this workspace's own process.
    $currentPort = $Port
    $portPath = Join-Path $homeDirectory 'evidence-reader-port'
    if (!(Test-Path -LiteralPath $portPath)) { $portPath = Join-Path $homeDirectory 'workspace-port' }
    if (Test-Path -LiteralPath $portPath) {
        $recorded = (Get-Content -LiteralPath $portPath -Raw).Trim()
        if ($recorded -match '^\d{1,5}$' -and [int]$recorded -ge 1 -and [int]$recorded -le 65535) {
            $currentPort = [int]$recorded
        }
    }
    $listener = Get-NetTCPConnection -LocalAddress '127.0.0.1' -LocalPort $currentPort -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($listener) {
        $process = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $listener.OwningProcess)
    }
    if ($listener -and $process.CommandLine -match '(easyrag\.cli|easyrag\.exe).*\bworkspace\b.*--reader') {
        $origin = "http://127.0.0.1:$currentPort"
        $ready = Invoke-RestMethod "$origin/api/ready" -TimeoutSec 3
        $key = & $config.python -I -c 'from pathlib import Path; import sys; from easyrag.workspace_http import _workspace_key; print(_workspace_key(Path(sys.argv[1])))' $homeDirectory
        if ($LASTEXITCODE -or !$key -or $ready.workspace -ne $key -or
            $process.CommandLine -notmatch '(easyrag\.cli|easyrag\.exe).*\bworkspace\b') {
            throw 'The listener is not the viewer for this index.'
        }
        if (!(Test-Path -LiteralPath (Join-Path $homeDirectory 'evidence-reader.session'))) {
            throw 'Legacy viewer still running. Sign out and sign in to activate this upgrade safely.'
        }
        & $config.python -I -m easyrag.lifecycle --home $homeDirectory stop --reader-only
        if ($LASTEXITCODE) { throw 'The previous reader could not be stopped safely.' }
        Wait-Process -Id $process.ProcessId -ErrorAction SilentlyContinue -Timeout 5
    }
    Start-Process -FilePath $shortcut.TargetPath -ArgumentList $shortcut.Arguments -WorkingDirectory $install -WindowStyle Hidden
}
