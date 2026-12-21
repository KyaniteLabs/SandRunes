# SandRunes one-line Windows PowerShell installer (SHA-256 verified, zero admin required).
# Usage: irm https://raw.githubusercontent.com/KyaniteLabs/SandRunes/main/tools/sandrune/packaging/install.ps1 | iex
$ErrorActionPreference = 'Stop'

$Repo = if ($env:SANDRUNES_REPO) { $env:SANDRUNES_REPO } else { 'KyaniteLabs/SandRunes' }
$Version = if ($env:SANDRUNES_VERSION) { $env:SANDRUNES_VERSION } else { 'latest' }
$InstallRoot = if ($env:SANDRUNES_PREFIX) { $env:SANDRUNES_PREFIX } else { Join-Path $env:LOCALAPPDATA 'SandRunes' }

if ($Version -eq 'latest') {
    $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest"
    $Tag = $Release.tag_name
} else {
    $Tag = $Version
}

$Target = 'windows-x64-vulkan'
$Archive = "sandrunes-$Tag-$Target.zip"
$ShaFile = "$Archive.sha256"
$BaseUrl = "https://github.com/$Repo/releases/download/$Tag"

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("sandrunes-install-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $TmpDir | Out-Null

try {
    $ArchivePath = Join-Path $TmpDir $Archive
    $ShaPath = Join-Path $TmpDir $ShaFile

    Write-Host "Downloading SandRunes $Tag ($Target)..."
    Invoke-WebRequest -Uri "$BaseUrl/$Archive" -OutFile $ArchivePath
    Invoke-WebRequest -Uri "$BaseUrl/$ShaFile" -OutFile $ShaPath

    $ExpectedSha = ((Get-Content $ShaPath -Raw).Trim() -split '\s+')[0].ToUpperInvariant()
    $ActualSha = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToUpperInvariant()
    if ($ActualSha -ne $ExpectedSha) {
        throw "SHA-256 mismatch: expected $ExpectedSha, got $ActualSha"
    }

    $ExtractDir = Join-Path $TmpDir 'extracted'
    Expand-Archive -Path $ArchivePath -DestinationPath $ExtractDir -Force
    $StagedDir = Join-Path $ExtractDir "sandrunes-$Tag-$Target"
    $StagedCli = Join-Path $StagedDir 'bin\llama-cli.exe'
    if (-not (Test-Path $StagedCli)) {
        throw "Extracted archive missing required binary: $StagedCli"
    }
    # Verify staged native binary executes before modifying any existing installation.
    & $StagedCli --version | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Staged llama-cli verification failed (exit $LASTEXITCODE)"
    }

    $CurrentDir = Join-Path $InstallRoot 'current'
    $PrevDir = Join-Path $InstallRoot 'previous'
    $BinDir = Join-Path $InstallRoot 'bin'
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

    $CmdShim = @"
@echo off
set "SANDRUNES_BIN_DIR=$CurrentDir\bin"
python "$CurrentDir\tools\sandrune\sandrune" %*
"@
    Set-Content -Path (Join-Path $BinDir 'sandrunes.cmd') -Value $CmdShim -Encoding ASCII
    Set-Content -Path (Join-Path $BinDir 'sandrune.cmd') -Value $CmdShim -Encoding ASCII

    $UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not $UserPath -or ($UserPath -split ';') -notcontains $BinDir) {
        [Environment]::SetEnvironmentVariable('Path', ($UserPath.TrimEnd(';') + ';' + $BinDir).TrimStart(';'), 'User')
        Write-Host "Added $BinDir to User PATH (restart terminal to pick up)."
    }
    Write-Host "Installed SandRunes $Tag to $CurrentDir"
    Write-Host "Quick start: sandrunes doctor && sandrunes run qwen3:4b"
} finally {
    if (Test-Path $TmpDir) { Remove-Item -Recurse -Force $TmpDir }
}
