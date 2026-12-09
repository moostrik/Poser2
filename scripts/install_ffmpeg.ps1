# Puts gyan.dev's latest release (stable) full build of ffmpeg in tools\ffmpeg\ of the Poser2 folder, where
# modules/video runs it first. Safe to run again: the download is skipped when tools\ffmpeg already holds the latest
# release. A release older than the minimum is refused, as older builds hang in d3d12va on H.264 whose size is not a
# multiple of 16 (VIDEO.md).
#   pwsh -NoProfile -File scripts\install_ffmpeg.ps1
# Exit code 0 when tools\ffmpeg holds a build, else 1.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'      # Invoke-WebRequest's progress bar slows the download many times

$Builds  = 'https://www.gyan.dev/ffmpeg/builds'
$Archive = "$Builds/ffmpeg-release-full.7z"   # gyan.dev's own address of its latest release full build
$Minimum = [version]'9.1'
$Root    = Split-Path -Parent $PSScriptRoot
$Target  = Join-Path $Root 'tools\ffmpeg'
$Version = Join-Path $Target 'VERSION'
$Tar     = Join-Path $env:SystemRoot 'System32\tar.exe'   # Windows' own tar (bsdtar), which reads .7z

function Get-ReleaseVersion([string] $name) {
    # A gyan.dev release's version, from its version name (9.1, 9.1.2); none when it is not one.
    if ($name -match '^(\d+(\.\d+)+)') { return [version]$Matches[1] }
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
    $latest = Get-Text "$Builds/release-version"
} catch {
    if ($installed) {
        Write-Host "gyan.dev not reached; ffmpeg $installed stays in tools\ffmpeg" -ForegroundColor Yellow
        exit 0
    }
    Write-Host "gyan.dev not reached: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
if ($installed -eq $latest) {
    Write-Host "ffmpeg $installed found in tools\ffmpeg, the latest release" -ForegroundColor Green
    exit 0
}
$release = Get-ReleaseVersion $latest
if (-not $release -or $release -lt $Minimum) {
    Write-Host "gyan.dev's latest ffmpeg release is $latest, older than the minimum $Minimum" -ForegroundColor Red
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
    # The archive's own version, which a release published between the two requests could change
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
