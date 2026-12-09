# Puts gyan.dev's latest git full build of ffmpeg in tools\ffmpeg\ of the Poser2 folder, where modules/video runs it
# first. Safe to run again: the download is skipped when tools\ffmpeg already holds the latest build. A build older
# than the minimum is refused, as older builds hang in d3d12va on H.264 whose size is not a multiple of 16 (VIDEO.md).
#   pwsh -NoProfile -File scripts\install_ffmpeg.ps1
# Exit code 0 when tools\ffmpeg holds a build at the minimum or newer, else 1.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'      # Invoke-WebRequest's progress bar slows the download many times

$Builds  = 'https://www.gyan.dev/ffmpeg/builds'
$Archive = "$Builds/ffmpeg-git-full.7z"       # gyan.dev's own address of its latest git full build
$Minimum = [datetime]'2026-12-07'
$Root    = Split-Path -Parent $PSScriptRoot
$Target  = Join-Path $Root 'tools\ffmpeg'
$Version = Join-Path $Target 'VERSION'
$Tar     = Join-Path $env:SystemRoot 'System32\tar.exe'   # Windows' own tar (bsdtar), which reads .7z

function Get-BuildDate([string] $name) {
    # A gyan.dev git build's date, from its version name (2026-12-07-git-8f9c584491); none when it has no date.
    if ($name -match '^(\d{4}-\d{2}-\d{2})') { return [datetime]$Matches[1] }
    return $null
}

function Get-Text([string] $url) {
    # A small text file from gyan.dev, which serves it as bytes
    $content = (Invoke-WebRequest $url -UseBasicParsing).Content
    if ($content -is [byte[]]) { $content = [Text.Encoding]::ASCII.GetString($content) }
    return $content.Trim()
}

function Test-Installed {
    $exe = Join-Path $Target 'bin\ffmpeg.exe'
    if (-not (Test-Path $exe) -or -not (Test-Path $Version)) { return $null }
    return (Get-Content $Version -Raw).Trim()
}

$installed = Test-Installed
try {
    $latest = Get-Text "$Builds/git-version"
} catch {
    if ($installed) {
        Write-Host "gyan.dev not reached; ffmpeg $installed stays in tools\ffmpeg" -ForegroundColor Yellow
        exit 0
    }
    Write-Host "gyan.dev not reached: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
if ($installed -eq $latest) {
    Write-Host "ffmpeg $installed found in tools\ffmpeg, the latest" -ForegroundColor Green
    exit 0
}
$date = Get-BuildDate $latest
if (-not $date -or $date -lt $Minimum) {
    Write-Host "gyan.dev's latest ffmpeg is $latest, older than the minimum $($Minimum.ToString('yyyy-MM-dd'))" -ForegroundColor Red
    exit $(if ($installed) { 0 } else { 1 })
}

$work = Join-Path ([IO.Path]::GetTempPath()) 'poser2_ffmpeg'
if (Test-Path $work) { Remove-Item $work -Recurse -Force }
New-Item -ItemType Directory $work | Out-Null
try {
    Write-Host "Downloading ffmpeg $latest from gyan.dev..." -ForegroundColor Yellow
    $file = Join-Path $work 'ffmpeg.7z'
    Invoke-WebRequest $Archive -OutFile $file -UseBasicParsing
    $expected = (Get-Text "$Archive.sha256").Split()[0].ToLower()
    $actual = (Get-FileHash $file -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $expected) {
        Write-Host "The download's SHA-256 is not gyan.dev's: nothing installed" -ForegroundColor Red
        exit $(if ($installed) { 0 } else { 1 })
    }
    $unpacked = Join-Path $work 'unpacked'
    New-Item -ItemType Directory $unpacked | Out-Null
    & $Tar -xf $file -C $unpacked
    if ($LASTEXITCODE -ne 0) { throw "tar could not unpack the archive (exit code $LASTEXITCODE)" }
    $build = Get-ChildItem $unpacked -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'bin\ffmpeg.exe') } | Select-Object -First 1
    if (-not $build) { throw 'the archive holds no bin\ffmpeg.exe' }
    # The archive's own version, which a build released between the two requests could change
    $built = $build.Name -replace '^ffmpeg-', '' -replace '-full_build$', ''
    if (Test-Path $Target) { Remove-Item $Target -Recurse -Force }
    New-Item -ItemType Directory (Split-Path $Target) -Force | Out-Null
    Move-Item $build.FullName $Target
    Set-Content $Version $built -NoNewline
    Write-Host "ffmpeg $built installed in tools\ffmpeg" -ForegroundColor Green
    exit 0
} catch {
    Write-Host "ffmpeg not installed: $($_.Exception.Message)" -ForegroundColor Red
    exit $(if ($installed) { 0 } else { 1 })
} finally {
    Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
}
