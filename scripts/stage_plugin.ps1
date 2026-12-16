#Requires -Version 7.0
# Developer staging only. For distribution use scripts/build_release.py.
param(
    [string]$DataDirectory,
    [string]$CacheDirectory,
    [string]$RuntimeDirectory,
    [string]$OllamaModels,
    [string]$OllamaEndpoint,
    [string]$EncoderCache,
    [string]$CoachDevice,
    [string]$TableIndexDirectory
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$market = Join-Path $project 'dist\marketplace'
$package = Join-Path $market 'plugins\easyrag'
$registryDir = Join-Path $market '.agents\plugins'
[IO.Directory]::CreateDirectory($registryDir) | Out-Null

$packageFiles = 'pyproject.toml', 'uv.lock', '.python-version', '.codex-plugin/plugin.json',
    '.mcp.json', 'skills/easyrag/SKILL.md', 'README.md', 'LICENSE', 'THIRD_PARTY.md',
    'skills/easyrag/agents/openai.yaml',
    'scripts/install_workspace_autostart.ps1', 'scripts/workspace_startup.pyw', 'scripts/check_workspace_citations.mjs',
    'src/easyrag/workspace_ui/index.html', 'src/easyrag/workspace_ui/workspace.css',
    'src/easyrag/workspace_ui/workspace.js', 'src/easyrag/workspace_ui/evidence.css',
    'src/easyrag/workspace_ui/evidence.js', 'src/easyrag/workspace_ui/open.js'
$pythonSource = Join-Path $project 'src'
$packageFiles += @(Get-ChildItem -LiteralPath $pythonSource -Recurse -File -Filter '*.py' |
    ForEach-Object { [IO.Path]::GetRelativePath($project, $_.FullName) })
foreach ($part in $packageFiles) {
    $dest = Join-Path $package $part
    [IO.Directory]::CreateDirectory((Split-Path -Parent $dest)) | Out-Null
    Copy-Item -LiteralPath (Join-Path $project $part) -Destination $dest
}

$mapping = Get-Content -LiteralPath (Join-Path $package '.mcp.json') -Raw | ConvertFrom-Json -AsHashtable
$environment = @{ PYTHONUTF8 = '1' }
if ($DataDirectory) {
    $environment.EASYRAG_HOME = [IO.Path]::GetFullPath($DataDirectory)
}
if (!$RuntimeDirectory -and $DataDirectory -and $env:LOCALAPPDATA) {
    $RuntimeDirectory = Join-Path $env:LOCALAPPDATA 'EasyRAG\runtime'
}
if ($RuntimeDirectory) {
    $plugin = Get-Content -LiteralPath (Join-Path $package '.codex-plugin/plugin.json') -Raw | ConvertFrom-Json
    $environment.UV_PROJECT_ENVIRONMENT = Join-Path ([IO.Path]::GetFullPath($RuntimeDirectory)) "plugin-runtime-$($plugin.version)"
    $environment.UV_LINK_MODE = 'copy'
}
if ($EncoderCache) {
    $environment.EASYRAG_ENCODER_CACHE = [IO.Path]::GetFullPath($EncoderCache)
}
if ($CoachDevice) {
    $environment.EASYRAG_COACH_DEVICE = $CoachDevice
}
if ($TableIndexDirectory) {
    $environment.EASYRAG_TABLE_INDEX_HOME = [IO.Path]::GetFullPath($TableIndexDirectory)
}
if ($CacheDirectory) {
    $environment.UV_CACHE_DIR = [IO.Path]::GetFullPath($CacheDirectory)
}
if ($OllamaModels -and $OllamaEndpoint) {
    $environment.EASYRAG_OLLAMA_MODELS = [IO.Path]::GetFullPath($OllamaModels)
    $environment.EASYRAG_MANAGED_OLLAMA_URL = $OllamaEndpoint.TrimEnd('/')
}
$mapping.mcpServers.easyrag.env = $environment
$mapping | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 -LiteralPath (Join-Path $package '.mcp.json')

$manifest = Get-Content -LiteralPath (Join-Path $project '.agents\plugins\marketplace.json') -Raw |
    ConvertFrom-Json -AsHashtable
$manifest.plugins[0].source.path = './plugins/easyrag'
$manifest | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 -LiteralPath (Join-Path $registryDir 'marketplace.json')
$market
