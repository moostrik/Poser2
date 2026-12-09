# Puts gyan.dev's ffmpeg 9.1 full build in tools\ffmpeg\ of the Poser2 folder, where modules/video runs it first.
# Every PC runs this one version: ffmpeg versions change what our code gets (VIDEO.md). Changing it is a step of its
# own, with the video and recording tests run on the new build. Safe to run again: the download is skipped when
# tools\ffmpeg already holds the version, and any other version there is replaced.
#   pwsh -NoProfile -File scripts\install_ffmpeg.ps1
# Exit code 0 when tools\ffmpeg holds the version, else 1.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'      # Invoke-WebRequest's progress bar slows the download many times

$Release = '9.1'
# gyan.dev's versioned builds sit in its GitHub releases; the hash is the one gyan.dev and GitHub both publish
$Archive = "https://github.com/GyanD/codexffmpeg/releases/download/$Release/ffmpeg-$Release-full_build.7z"
$Sha256  = '1a86f2c8b51b4990ae9a0b0f8bd4f345f5c79389d293ac3fda128a58ec507b16'
$Root    = Split-Path -Parent $PSScriptRoot
$Target  = Join-Path $Root 'tools\ffmpeg'
$Version = Join-Path $Target 'VERSION'
$Tar     = Join-Path $env:SystemRoot 'System32\tar.exe'   # Windows' own tar (bsdtar), which reads .7z

function Test-Installed {
    $exe = Join-Path $Target 'bin\ffmpeg.exe'
    if (-not (Test-Path $exe) -or -not (Test-Path $Version)) { return $null }
    return (Get-Content $Version -Raw).Trim()
}

$installed = Test-Installed
if ($installed -eq $Release) {
    Write-Host "ffmpeg $installed found in tools\ffmpeg" -ForegroundColor Green
    exit 0
}

$work = Join-Path ([IO.Path]::GetTempPath()) 'poser2_ffmpeg'
if (Test-Path $work) { Remove-Item $work -Recurse -Force }
New-Item -ItemType Directory $work | Out-Null
try {
    Write-Host "Downloading ffmpeg $Release from gyan.dev's releases..." -ForegroundColor Yellow
    $file = Join-Path $work 'ffmpeg.7z'
    Invoke-WebRequest $Archive -OutFile $file -UseBasicParsing
    $actual = (Get-FileHash $file -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $Sha256) { throw "the download's SHA-256 is not the one of ffmpeg $Release" }
    $unpacked = Join-Path $work 'unpacked'
    New-Item -ItemType Directory $unpacked | Out-Null
    & $Tar -xf $file -C $unpacked
    if ($LASTEXITCODE -ne 0) { throw "tar could not unpack the archive (exit code $LASTEXITCODE)" }
    $build = Get-ChildItem $unpacked -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'bin\ffmpeg.exe') } | Select-Object -First 1
    if (-not $build) { throw 'the archive holds no bin\ffmpeg.exe' }
    if (Test-Path $Target) { Remove-Item $Target -Recurse -Force }
    New-Item -ItemType Directory (Split-Path $Target) -Force | Out-Null
    Move-Item $build.FullName $Target
    Set-Content $Version $Release -NoNewline
    Write-Host "ffmpeg $Release installed in tools\ffmpeg" -ForegroundColor Green
    exit 0
} catch {
    Write-Host "ffmpeg $Release not installed: $($_.Exception.Message)" -ForegroundColor Red
    if ($installed) { Write-Host "tools\ffmpeg keeps ffmpeg $installed, not the version every PC runs" -ForegroundColor Yellow }
    exit 1
} finally {
    Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
}
