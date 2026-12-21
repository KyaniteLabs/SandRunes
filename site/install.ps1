# SandRunes installer for Windows (PowerShell 5.1+ / PowerShell 7+)
# Installs into %LOCALAPPDATA%\Programs\SandRunes with mandatory SHA-256 verification.
# Zero admin elevation required. Never modifies system directories.

[CmdletBinding()]
param(
  [string]$Version = 'latest',
  [string]$Prefix = (Join-Path $env:LOCALAPPDATA 'Programs\SandRunes'),
  [string]$BinDir = (Join-Path $env:LOCALAPPDATA 'Programs\SandRunes\bin'),
  [switch]$DryRun,
  [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($Help) {
  @'
SandRunes Windows Installer

Usage:
  install.ps1 [-Version <tag>] [-Prefix <dir>] [-BinDir <dir>] [-DryRun] [-Help]

Options:
  -Version <tag>  Release tag to install (default: latest), e.g. v0.9.0
  -Prefix <dir>   Install directory (default: %LOCALAPPDATA%\Programs\SandRunes)
  -BinDir <dir>   Binary directory added to user PATH hint
  -DryRun         Print planned download, verification, and extraction steps only
  -Help           Show this help message
'@
  exit 0
}

function Assert-ValidVersion([string]$Tag) {
  if ($Tag -eq 'latest') { return }
  if ($Tag -notmatch '^v?[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z]+)*$') {
    throw "Invalid version tag: $Tag"
  }
}

function Get-PlatformSlug {
  $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToLowerInvariant()
  switch ($arch) {
    'x64'   { return 'windows-x86_64' }
    'arm64' { return 'windows-arm64' }
    default { throw "Unsupported Windows architecture: $arch (build from source with CMake)" }
  }
}

[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Assert-ValidVersion $Version

$Repo = 'KyaniteLabs/SandRunes'
$Platform = Get-PlatformSlug

if ($Version -eq 'latest') {
  if ($DryRun) {
    $Version = '<latest-release-tag>'
  } else {
    $ApiUrl = "https://api.github.com/repos/$Repo/releases/latest"
    $Release = Invoke-RestMethod -Uri $ApiUrl -Headers @{ 'Accept' = 'application/vnd.github+json' }
    $Version = [string]$Release.tag_name
    if ([string]::IsNullOrWhiteSpace($Version)) {
      throw "Could not parse tag_name from $ApiUrl"
    }
    Assert-ValidVersion $Version
  }
}

$Asset = "sandrunes-$Version-$Platform.zip"
$BaseUrl = "https://github.com/$Repo/releases/download/$Version"
$ArchiveUrl = "$BaseUrl/$Asset"
$SumsUrl = "$BaseUrl/SHA256SUMS"

if ($DryRun) {
  Write-Host 'SandRunes dry-run plan'
  Write-Host "  platform:     $Platform"
  Write-Host "  version:      $Version"
  Write-Host "  archive:      $ArchiveUrl"
  Write-Host "  checksums:    $SumsUrl"
  Write-Host "  install dir:  $Prefix\versions\$Version"
  Write-Host "  bin dir:      $BinDir"
  Write-Host '  verification: mandatory SHA-256 match (fail-closed)'
  Write-Host '  privileges:   user-local only (zero admin elevation)'
  exit 0
}

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("sandrunes-install-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $TempDir -Force | Out-Null

try {
  $ArchivePath = Join-Path $TempDir $Asset
  $SumsPath = Join-Path $TempDir 'SHA256SUMS'

  Write-Host "Downloading $ArchiveUrl ..."
  Invoke-WebRequest -Uri $ArchiveUrl -OutFile $ArchivePath -UseBasicParsing

  Write-Host "Downloading $SumsUrl ..."
  Invoke-WebRequest -Uri $SumsUrl -OutFile $SumsPath -UseBasicParsing

  $ExpectedHash = $null
  foreach ($line in (Get-Content -Path $SumsPath)) {
    $trimmed = $line.Trim()
    if ([string]::IsNullOrWhiteSpace($trimmed)) { continue }
    $parts = $trimmed -split '\s+', 2
    if ($parts.Length -lt 2) { continue }
    $name = $parts[1].TrimStart('*')
    if ($name -eq $Asset) {
      $ExpectedHash = $parts[0].ToLowerInvariant()
      break
    }
  }

  if ([string]::IsNullOrWhiteSpace($ExpectedHash)) {
    throw "SHA256SUMS does not contain an entry for $Asset; refusing unverified install"
  }
  if ($ExpectedHash -notmatch '^[0-9a-f]{64}$') {
    throw "Malformed SHA-256 digest for $Asset"
  }

  $ActualHash = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($ActualHash -ne $ExpectedHash) {
    throw "SHA-256 mismatch for $Asset (expected $ExpectedHash, got $ActualHash)"
  }
  Write-Host "Verified SHA-256: $ActualHash"

  $Dest = Join-Path (Join-Path $Prefix 'versions') $Version
  $Current = Join-Path $Prefix 'current'
  if (Test-Path $Dest) {
    Remove-Item -Path $Dest -Recurse -Force
  }
  New-Item -ItemType Directory -Path $Dest -Force | Out-Null
  Expand-Archive -Path $ArchivePath -DestinationPath $Dest -Force

  if (Test-Path $Current) {
    Remove-Item -Path $Current -Recurse -Force
  }
  New-Item -ItemType Directory -Path $BinDir -Force | Out-Null

  $InnerDirs = @(Get-ChildItem -Path $Dest -Directory)
  $InnerFiles = @(Get-ChildItem -Path $Dest -File)
  $SourceRoot = if ($InnerDirs.Count -eq 1 -and $InnerFiles.Count -eq 0) { $InnerDirs[0].FullName } else { $Dest }
  Copy-Item -Path (Join-Path $SourceRoot '*') -Destination $Current -Recurse -Force -ErrorAction Stop

  $CurrentBin = Join-Path $Current 'bin'
  if (Test-Path $CurrentBin) {
    Copy-Item -Path (Join-Path $CurrentBin '*') -Destination $BinDir -Recurse -Force
  }

  Write-Host "Installed SandRunes $Version to $Dest"
  $UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
  if ($UserPath -notlike "*$BinDir*") {
    Write-Host "`nAdd $BinDir to your user PATH:"
    Write-Host "  [Environment]::SetEnvironmentVariable('Path', `"$BinDir;`$env:Path`", 'User')"
  }
  Write-Host "`nVerify your GPU with:`n  sandrune doctor"
} finally {
  if (Test-Path $TempDir) {
    Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
  }
}
