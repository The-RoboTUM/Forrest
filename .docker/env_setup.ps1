# Writes .docker/.env for the Forrest dev container (Windows; Linux / macOS use env_setup.sh).
# Run automatically by container.ps1; `container.ps1 --reconfigure` asks again.
param([string]$Reconfigure = '')

$ErrorActionPreference = 'Stop'
$EnvFile = Join-Path $PSScriptRoot '.env'

$Image = $null
if ((Test-Path $EnvFile) -and $Reconfigure -ne '--reconfigure') {
    $line = Select-String -Path $EnvFile -Pattern '^IMAGE_NAME=' | Select-Object -First 1
    if ($line) { $Image = $line.Line -replace '^IMAGE_NAME=', '' }
}
if (-not $Image) {
    $Image = 'forrest'
    if ([Environment]::UserInteractive -and -not [Console]::IsInputRedirected) {
        $r = Read-Host "Image name [forrest]"
        if ($r) { $Image = $r }
    }
}

# Docker Desktop maps bind-mount ownership itself, so the container user keeps the default ids.
@"
IMAGE_NAME=$Image
UID=1000
GID=1000
USERNAME=devuser
TIMEZONE=UTC
"@ | Set-Content -Path $EnvFile -Encoding ascii
Write-Host "Wrote $EnvFile"
Get-Content $EnvFile
