# container.ps1 - the Forrest dev container on Windows (Docker Desktop, WSL2 backend).
# Linux / macOS: container.bash (same options).
#
# Lifecycle:
#   (no args)         Start the dev container and attach VS Code to it
#   -t, --terminal    Start the container and open a shell in it
#   -b, --build       Force a rebuild of the image          (-b -c: clean rebuild, no cache)
#   -s, --stop        Stop the container (keeps it)
#   -d, --delete      Stop and remove the container
#   -r, --reconfigure Re-run env_setup.ps1 (image name)
#   --status          Show platform, GPU/GUI detection, container state
#
# Run things (the container is built and started if needed; the first start generates the decimated meshes):
#   --test            Fast test suites (pytest tendons; pytest -m "not slow" in mujoco/)
#   --run -- CMD...   Run any command in the container, e.g.  --run forrest-train --dry-run
#
# Options: --no-gui (headless), --no-gpu, --dry-run (print the docker commands), -h/--help
#
# Platform behaviour (automatic): GUI via WSLg (gui-windows.yaml, no X server needed), NVIDIA GPU through Docker Desktop
# when nvidia-smi works (gpu.yaml, CUDA torch image), otherwise the CPU torch image.
#
# If PowerShell refuses to run this script:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
# 'Continue': Windows PowerShell 5.1 turns any stderr line of a native command (docker build progress, a failed
# `docker image inspect` probe) into a terminating error under 'Stop'. Failures are caught through $LASTEXITCODE.
$ErrorActionPreference = 'Continue'

$RepoRoot     = $PSScriptRoot
$DockerDir    = Join-Path $RepoRoot '.docker'
$ComposeFile  = Join-Path $DockerDir 'docker-compose.yaml'
$EnvFile      = Join-Path $DockerDir '.env'
$ChecksumFile = Join-Path $DockerDir '.build_checksum'
$Service      = 'dev'

function Info($m) { Write-Host "-> $m" -ForegroundColor Cyan }
function Ok($m)   { Write-Host "OK $m" -ForegroundColor Green }
function Warn($m) { Write-Host "!! $m" -ForegroundColor Yellow }
function Err($m)  { Write-Host "XX $m" -ForegroundColor Red; exit 1 }

$Mode = 'attach'; $ForceBuild = $false; $Clean = $false; $NoGui = $false; $NoGpu = $false; $DryRun = $false
$Rest = @()
for ($i = 0; $i -lt $args.Count; $i++) {
    $a = $args[$i]
    switch -Regex ($a) {
        '^(-t|--terminal)$'    { $Mode = 'terminal' }
        '^(-b|--build)$'       { $Mode = 'build'; $ForceBuild = $true }
        '^(-c|--clean)$'       { $Clean = $true }
        '^(-s|--stop)$'        { $Mode = 'stop' }
        '^(-d|--delete)$'      { $Mode = 'delete' }
        '^(-r|--reconfigure)$' { $Mode = 'reconfigure' }
        '^--status$'           { $Mode = 'status' }
        '^--test$'             { $Mode = 'test' }
        '^--run$'              { $Mode = 'run' }
        '^--no-gui$'           { $NoGui = $true }
        '^--no-gpu$'           { $NoGpu = $true }
        '^--dry-run$'          { $DryRun = $true }
        '^--$'                 { if ($i + 1 -lt $args.Count) { $Rest = $args[($i + 1)..($args.Count - 1)] }; $i = $args.Count }
        '^(-h|--help)$'        { Get-Content $PSCommandPath | Select-String '^#' | ForEach-Object { $_.Line -replace '^# ?', '' } | Select-Object -Skip 1 -First 21; exit 0 }
        default {
            # PowerShell may drop a bare `--`, so after --run everything that is not one of our options is the command.
            if ($Mode -eq 'run') { $Rest = $args[$i..($args.Count - 1)]; $i = $args.Count }
            else { Err "Unknown option: $a (see --help)" }
        }
    }
}

$HasGpu = $false
if (-not $NoGpu -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    & nvidia-smi -L *> $null
    if ($LASTEXITCODE -eq 0) { $HasGpu = $true }
}
$Overlays = @()
if (-not $NoGui) { $Overlays += 'gui-windows.yaml' }
if ($HasGpu)     { $Overlays += 'gpu.yaml' }
$TorchUrl = if ($HasGpu) { 'https://download.pytorch.org/whl/cu128' } else { 'https://download.pytorch.org/whl/cpu' }
$env:TORCH_INDEX_URL = $TorchUrl
$MujocoGl = if ($HasGpu) { 'egl' } else { 'osmesa' }
$env:MUJOCO_GL = $MujocoGl

function Get-EnvValue($key) {
    if (Test-Path $EnvFile) {
        $l = Select-String -Path $EnvFile -Pattern "^$key=" | Select-Object -First 1
        if ($l) { return ($l.Line -replace "^$key=", '') }
    }
    return $null
}

function Invoke-Compose {
    $cargs = @('compose', '--env-file', $EnvFile, '-f', $ComposeFile)
    foreach ($o in $Overlays) { $cargs += @('-f', (Join-Path $DockerDir $o)) }
    $cargs += $args
    if ($DryRun) { Write-Host ('docker ' + ($cargs -join ' ')); return }
    & docker @cargs
    if ($LASTEXITCODE -ne 0) { Err "docker compose failed (exit $LASTEXITCODE)" }
}

function Build-IfNeeded {
    $image = Get-EnvValue 'IMAGE_NAME'; if (-not $image) { $image = 'forrest' }
    # rebuild when the Dockerfile, the dependency lists or the torch build change
    $text = ''
    foreach ($f in @((Join-Path $DockerDir 'Dockerfile'), (Join-Path $RepoRoot 'requirements.txt'),
                     (Join-Path $RepoRoot 'tendons/pyproject.toml'), (Join-Path $RepoRoot 'mujoco/pyproject.toml'))) {
        $text += (Get-Content $f -Raw)
    }
    $text += "$TorchUrl $(Get-EnvValue 'UID') $(Get-EnvValue 'GID') $image"
    $hash = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($text))) -replace '-', ''
    $cached = if (Test-Path $ChecksumFile) { (Get-Content $ChecksumFile -Raw).Trim() } else { '' }
    $exists = $false
    if (-not $DryRun) { & docker image inspect "$image`:dev" *> $null; $exists = ($LASTEXITCODE -eq 0) }
    if ($hash -ne $cached -or $ForceBuild -or (-not $exists -and -not $DryRun)) {
        Info "Building image $image`:dev (torch: $TorchUrl) ..."
        $bargs = @('build', '-f', (Join-Path $DockerDir 'Dockerfile'), '--target', 'dev')
        if ($Clean) { $bargs += '--no-cache' }
        # plain `docker build`: `docker compose build` can stop on a Bake permission prompt in some Docker Desktop versions
        $bargs += @('--build-arg', "TORCH_INDEX_URL=$TorchUrl", '--build-arg', "UID=$(Get-EnvValue 'UID')",
                    '--build-arg', "GID=$(Get-EnvValue 'GID')", '--build-arg', "USERNAME=$(Get-EnvValue 'USERNAME')",
                    '-t', "$image`:dev", $RepoRoot)
        if ($DryRun) { Write-Host ('docker ' + ($bargs -join ' ')) }
        else {
            & docker @bargs
            if ($LASTEXITCODE -ne 0) { Err 'docker build failed' }
            Set-Content -Path $ChecksumFile -Value $hash -NoNewline
            Ok 'Image built'
        }
    }
}

function Exec-InContainer([string[]]$Cmd) {
    $tty = @(); if ([Console]::IsInputRedirected) { $tty = @('-T') }
    Invoke-Compose exec @tty -e "MUJOCO_GL=$MujocoGl" $Service @Cmd
}

function Ensure-Running {
    Invoke-Compose up -d --no-build $Service
    # meshes_decimated/ is gitignored; generate it once (about 20 s)
    if (-not $DryRun -and -not (Test-Path (Join-Path $RepoRoot 'models/complex/meshes_decimated'))) {
        Info 'Generating the decimated meshes ...'; Exec-InContainer @('forrest-decimate-meshes')
    }
}

if (-not $DryRun) {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { Err 'docker not found - install Docker Desktop (WSL2 backend)' }
    & docker compose version *> $null
    if ($LASTEXITCODE -ne 0) { Err 'docker compose v2 not found - update Docker Desktop' }
}
if (-not (Test-Path $EnvFile)) { & (Join-Path $DockerDir 'env_setup.ps1') }

switch ($Mode) {
    'status' {
        Write-Host "platform      : windows (WSLg)"
        Write-Host "NVIDIA GPU    : $(if ($HasGpu) { 'yes' } else { 'no' })   torch build: $TorchUrl"
        Write-Host "GUI overlay   : $(if ($NoGui) { 'none' } else { 'gui-windows.yaml' })   MUJOCO_GL: $MujocoGl"
        Write-Host "env file      : $EnvFile"; Get-Content $EnvFile | ForEach-Object { Write-Host "                $_" }
        if (-not $DryRun) { Invoke-Compose ps }
    }
    'stop'        { Info 'Stopping dev container...'; Invoke-Compose stop $Service }
    'delete'      { Info 'Removing dev container...'; Invoke-Compose down; Remove-Item -Force -ErrorAction SilentlyContinue $ChecksumFile }
    'reconfigure' { try { Invoke-Compose stop $Service } catch {}; & (Join-Path $DockerDir 'env_setup.ps1') '--reconfigure' }
    'build'       { Build-IfNeeded }
    'terminal'    { Build-IfNeeded; Ensure-Running; Info 'Attaching terminal ...'; Exec-InContainer @('bash') }
    'attach' {
        Build-IfNeeded; Ensure-Running
        if (-not (Get-Command code -ErrorAction SilentlyContinue)) { Err "'code' CLI not found - install the VS Code shell command, or use -t/--terminal" }
        if ($DryRun) { Write-Host 'code --folder-uri vscode-remote://attached-container+<hex container id>/forrest'; break }
        $cid = (& docker compose --env-file $EnvFile -f $ComposeFile ps -q $Service | Out-String).Trim()
        $hex = ($cid.ToCharArray() | ForEach-Object { '{0:x2}' -f [byte]$_ }) -join ''
        Info 'Opening VS Code attached to the dev container ...'
        & code --folder-uri "vscode-remote://attached-container+$hex/forrest"
    }
    'test' {
        Build-IfNeeded; Ensure-Running
        Exec-InContainer @('pytest', '-q', 'tendons')
        # single quotes inside: Windows PowerShell 5.1 strips double quotes embedded in a native argument
        Exec-InContainer @('bash', '-c', "cd mujoco && pytest -q -m 'not slow'")
    }
    'run' {
        if ($Rest.Count -eq 0) { Err '--run needs a command after --' }
        Build-IfNeeded; Ensure-Running; Exec-InContainer $Rest
    }
}
