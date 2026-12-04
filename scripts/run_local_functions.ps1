$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$functionsDir = Join-Path $projectRoot 'functions'
$envFile = Join-Path $projectRoot '.env'
$settingsFile = Join-Path $functionsDir 'local.settings.json'

if (-not (Test-Path -LiteralPath $envFile)) {
    throw "Missing $envFile. Configure the root .env first."
}
if (-not (Test-Path -LiteralPath $settingsFile)) {
    throw "Copy functions/local.settings.azure.example.json to functions/local.settings.json first."
}
$funcCommand = Get-Command func -ErrorAction SilentlyContinue
if (-not $funcCommand) {
    $coreToolsDir = Join-Path $env:ProgramFiles 'Microsoft\Azure Functions Core Tools'
    $coreToolsExe = Join-Path $coreToolsDir 'func.exe'
    if (Test-Path -LiteralPath $coreToolsExe) {
        $env:PATH = "$coreToolsDir;$env:PATH"
        $funcCommand = Get-Command func -ErrorAction SilentlyContinue
    }
}
if (-not $funcCommand) {
    throw 'Azure Functions Core Tools v4 is not installed. Install it before starting the local post-call worker.'
}

# Load app settings into this process without printing their values. The Function host is started
# from /functions, so it would not find the root .env file on its own.
foreach ($line in Get-Content -LiteralPath $envFile) {
    if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)=(.*)$') {
        $key = $matches[1]
        $value = $matches[2].Trim()
        if ($value.Length -ge 2 -and (($value.StartsWith('"') -and $value.EndsWith('"')) -or ($value.StartsWith("'") -and $value.EndsWith("'")))) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        Set-Item -Path "Env:$key" -Value $value
    }
}

# A local developer identity (Azure CLI login) is used, not a managed identity client id.
Remove-Item Env:MANAGED_IDENTITY_CLIENT_ID -ErrorAction SilentlyContinue
Remove-Item Env:AZURE_CLIENT_ID -ErrorAction SilentlyContinue
$env:PYTHONPATH = "$projectRoot;$functionsDir;$env:PYTHONPATH"

Push-Location $functionsDir
try {
    & func start
} finally {
    Pop-Location
}
