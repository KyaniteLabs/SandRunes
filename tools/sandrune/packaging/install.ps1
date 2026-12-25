# SandRunes one-line Windows PowerShell installer (SHA-256 verified, zero admin required).
# Usage: irm https://raw.githubusercontent.com/KyaniteLabs/SandRunes/main/tools/sandrune/packaging/install.ps1 | iex
param(
    [string]$Version = $(if ($env:SANDRUNES_VERSION) { $env:SANDRUNES_VERSION } else { 'latest' }),
    [ValidateSet('auto', 'vulkan', 'cpu')]
    [string]$Backend = $(if ($env:SANDRUNES_BACKEND) { $env:SANDRUNES_BACKEND } else { 'auto' }),
    [string]$Prefix = $(if ($env:SANDRUNES_PREFIX) { $env:SANDRUNES_PREFIX } else { Join-Path $env:LOCALAPPDATA 'SandRunes' }),
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$Repo = if ($env:SANDRUNES_REPO) { $env:SANDRUNES_REPO } else { 'KyaniteLabs/SandRunes' }
if ($Repo -notmatch '^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$') {
    throw "Invalid repository slug: $Repo"
}

function Resolve-SandRunesTarget {
    param([string]$RequestedBackend)
    $arch = ''
    try {
        $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    } catch {
        $arch = if ($env:PROCESSOR_ARCHITECTURE) { $env:PROCESSOR_ARCHITECTURE } else { 'X64' }
    }
    $isArm64 = $arch -match 'Arm64|ARM64'
    if ($isArm64) {
        if ($RequestedBackend -eq 'vulkan') {
            throw "Windows ARM64 release archive is CPU-only ('windows-arm64-cpu'). Use -Backend auto or -Backend cpu."
        }
        return 'windows-arm64-cpu'
    }
    if ($RequestedBackend -eq 'cpu') {
        throw "Windows x64 prebuilt archive uses Vulkan ('windows-x64-vulkan'). Use -Backend auto or -Backend vulkan."
    }
    return 'windows-x64-vulkan'
}

$Target = Resolve-SandRunesTarget -RequestedBackend $Backend

if ($Version -eq 'latest') {
    if ($DryRun) {
        $Tag = '<latest-release-tag>'
    } else {
        $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest"
        $Tag = $Release.tag_name
    }
} else {
    $Tag = $Version
}

if (-not $DryRun -and $Tag -notmatch '^v?[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z]+)*$') {
    throw "Invalid release tag: $Tag"
}

$Archive = "sandrunes-$Tag-$Target.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/$Tag"
$ArchiveUrl = "$BaseUrl/$Archive"
$SumsUrl = "$BaseUrl/SHA256SUMS.txt"
$SideShaUrl = "$BaseUrl/$Archive.sha256"

if ($DryRun) {
    Write-Host "SandRunes dry-run plan"
    Write-Host "  target:       $Target"
    Write-Host "  backend:      $Backend"
    Write-Host "  version:      $Tag"
    Write-Host "  archive:      $ArchiveUrl"
    Write-Host "  checksums:    $SumsUrl (fallback: $SideShaUrl)"
    Write-Host "  install dir:  $Prefix\current"
    Write-Host "  bin shims:    $Prefix\bin\sandrunes.cmd, sandrune.cmd, sandrunes-tui.cmd, sandrune-tui.cmd"
    return
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("sandrunes-install-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $TmpDir | Out-Null

try {
    $ArchivePath = Join-Path $TmpDir $Archive
    $SumsPath = Join-Path $TmpDir 'SHA256SUMS.txt'
    $SideShaPath = Join-Path $TmpDir "$Archive.sha256"

    Write-Host "Downloading SandRunes $Tag ($Target)..."
    Invoke-WebRequest -Uri $ArchiveUrl -OutFile $ArchivePath

    $ExpectedSha = ''
    try {
        Invoke-WebRequest -Uri $SumsUrl -OutFile $SumsPath
        foreach ($line in (Get-Content $SumsPath)) {
            $parts = ($line.Trim() -split '\s+')
            if ($parts.Length -ge 2) {
                $fname = $parts[1].TrimStart('*').TrimStart('./')
                if ($fname -eq $Archive) {
                    $ExpectedSha = $parts[0].ToUpperInvariant()
                    break
                }
            }
        }
    } catch {
        $ExpectedSha = ''
    }
    if (-not $ExpectedSha) {
        Invoke-WebRequest -Uri $SideShaUrl -OutFile $SideShaPath
        $ExpectedSha = ((Get-Content $SideShaPath -Raw).Trim() -split '\s+')[0].ToUpperInvariant()
    }
    if ($ExpectedSha -notmatch '^[0-9A-F]{64}$') {
        throw "Invalid SHA-256 digest for $Archive: $ExpectedSha"
    }

    $ActualSha = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToUpperInvariant()
    if ($ActualSha -ne $ExpectedSha) {
        throw "SHA-256 mismatch: expected $ExpectedSha, got $ActualSha"
    }
    Write-Host "Verified SHA-256: $ActualSha"

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $Zip = [System.IO.Compression.ZipFile]::OpenRead($ArchivePath)
    try {
        foreach ($entry in $Zip.Entries) {
            if ($entry.FullName -match '(^|[\\/])\.\.([\\/]|$)' -or $entry.FullName.StartsWith('/') -or $entry.FullName.StartsWith('\')) {
                throw "Unsafe zip entry (zip-slip blocked): $($entry.FullName)"
            }
        }
    } finally {
        $Zip.Dispose()
    }

    $ExtractDir = Join-Path $TmpDir 'extracted'
    Expand-Archive -Path $ArchivePath -DestinationPath $ExtractDir -Force
    $StagedDir = Join-Path $ExtractDir "sandrunes-$Tag-$Target"
    $StagedCli = Join-Path $StagedDir 'bin\llama-cli.exe'
    if (-not (Test-Path $StagedCli)) {
        throw "Extracted archive missing required binary: $StagedCli"
    }
    & $StagedCli --version | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Staged llama-cli verification failed (exit $LASTEXITCODE)"
    }

    $CurrentDir = Join-Path $Prefix 'current'
    $PrevDir = Join-Path $Prefix 'previous'
    $BinDir = Join-Path $Prefix 'bin'
    New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
    if (Test-Path $PrevDir) { Remove-Item -Recurse -Force $PrevDir }
    if (Test-Path $CurrentDir) { Move-Item -Path $CurrentDir -Destination $PrevDir }
    try {
        Move-Item -Path $StagedDir -Destination $CurrentDir
    } catch {
        if (Test-Path $PrevDir) { Move-Item -Path $PrevDir -Destination $CurrentDir -ErrorAction SilentlyContinue }
        throw
    }
    if (Test-Path $PrevDir) { Remove-Item -Recurse -Force $PrevDir }

    $CliShim = @"
@echo off
set "SANDRUNES_BIN_DIR=$CurrentDir\bin"
python "$CurrentDir\tools\sandrune\sandrune" %*
"@
    $TuiShim = @"
@echo off
set "SANDRUNES_BIN_DIR=$CurrentDir\bin"
python "$CurrentDir\tools\sandrune\sandrune-tui" %*
"@
    Set-Content -Path (Join-Path $BinDir 'sandrunes.cmd') -Value $CliShim -Encoding ASCII
    Set-Content -Path (Join-Path $BinDir 'sandrune.cmd') -Value $CliShim -Encoding ASCII
    Set-Content -Path (Join-Path $BinDir 'sandrunes-tui.cmd') -Value $TuiShim -Encoding ASCII
    Set-Content -Path (Join-Path $BinDir 'sandrune-tui.cmd') -Value $TuiShim -Encoding ASCII

    $UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not $UserPath -or ($UserPath -split ';') -notcontains $BinDir) {
        [Environment]::SetEnvironmentVariable('Path', ($UserPath.TrimEnd(';') + ';' + $BinDir).TrimStart(';'), 'User')
        Write-Host "Added $BinDir to User PATH (restart terminal to pick up)."
    }
    Write-Host ""
    Write-Host "Installed SandRunes $Tag ($Target) to $CurrentDir"
    Write-Host ""
    Write-Host "Next steps:"
    Write-Host "  1. sandrunes doctor           # check GPU, driver, and memory"
    Write-Host "  2. sandrunes discover         # reuse Ollama / LM Studio / HF GGUFs"
    Write-Host "  3. sandrunes run qwen3:4b     # auto-sized chat"
    Write-Host "  4. sandrunes ui serve --open  # open local Web GUI"
} finally {
    if (Test-Path $TmpDir) { Remove-Item -Recurse -Force $TmpDir }
}
