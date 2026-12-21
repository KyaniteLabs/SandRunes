# SandRunes installer for Windows (PowerShell 5.1+ / PowerShell 7+)
# Installs into %LOCALAPPDATA%\Programs\SandRunes with mandatory SHA-256 and Zip-Slip checks.
# Zero admin elevation required. Never modifies system directories.

[CmdletBinding()]
param(
  [string]$Version = 'latest',
  [string]$Prefix = (Join-Path $env:LOCALAPPDATA 'Programs\SandRunes'),
  [string]$BinDir = (Join-Path $env:LOCALAPPDATA 'Programs\SandRunes\bin'),
  [string]$Sha256 = $env:SANDRUNE_INSTALL_SHA256,
  [switch]$DryRun,
  [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($Help) {
  @'
SandRunes Windows Installer

Usage:
  install.ps1 [-Version <tag>] [-Prefix <dir>] [-BinDir <dir>] [-Sha256 <hex>] [-DryRun] [-Help]

Options:
  -Version <tag>  Release tag to install (default: latest), e.g. v0.10.0
  -Prefix <dir>   User-local install directory (default: %LOCALAPPDATA%\Programs\SandRunes)
  -BinDir <dir>   User-local binary directory added to user PATH hint
  -Sha256 <hex>   Optional pinned 64-hex SHA-256 digest (overrides SHA256SUMS lookup)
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

function Assert-ValidSha256([string]$Digest) {
  if ($Digest -notmatch '^[0-9A-Fa-f]{64}$') {
    throw "Invalid SHA-256 digest (expected 64 hex chars): $Digest"
  }
}

function Assert-HttpsUrl([string]$Url) {
  $parsed = $null
  if (-not [Uri]::TryCreate($Url, [UriKind]::Absolute, [ref]$parsed) -or $parsed.Scheme -ne [Uri]::UriSchemeHttps) {
    throw "Refusing non-HTTPS URL: $Url"
  }
}

function Assert-SafePath([string]$RawPath, [string]$Label) {
  if ([string]::IsNullOrWhiteSpace($RawPath)) {
    throw "Empty $Label path"
  }
  if ($RawPath -match '[\x00-\x1F\x7F]') {
    throw "Control character in $Label path"
  }
  if ($RawPath -match '(^|[\\/])\.\.([\\/]|$)') {
    throw "Path traversal not allowed in ${Label}: $RawPath"
  }
  if (-not [System.IO.Path]::IsPathRooted($RawPath)) {
    throw "$Label must be an absolute path: $RawPath"
  }

  $full = [System.IO.Path]::GetFullPath($RawPath)
  $root = [System.IO.Path]::GetPathRoot($full)
  $norm = $full.TrimEnd('\', '/')
  $rootNorm = $root.TrimEnd('\', '/')
  if ($norm.Equals($rootNorm, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing drive root for ${Label}: $RawPath"
  }

  $protected = @(
    $env:SystemRoot,
    $env:ProgramFiles,
    ${env:ProgramFiles(x86)},
    $env:ProgramData
  ) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }

  foreach ($dir in $protected) {
    $pNorm = ([System.IO.Path]::GetFullPath($dir)).TrimEnd('\', '/')
    if ($norm.Equals($pNorm, [System.StringComparison]::OrdinalIgnoreCase) -or
        $norm.StartsWith($pNorm + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
      throw "Refusing protected system path for ${Label}: $RawPath"
    }
  }
}

function Expand-ZipArchiveSafely([string]$ArchivePath, [string]$DestinationDir) {
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  $destFull = [System.IO.Path]::GetFullPath($DestinationDir)
  if (-not $destFull.EndsWith([System.IO.Path]::DirectorySeparatorChar)) {
    $destFull += [System.IO.Path]::DirectorySeparatorChar
  }

  $zip = [System.IO.Compression.ZipFile]::OpenRead($ArchivePath)
  try {
    if ($zip.Entries.Count -eq 0) {
      throw 'Zip archive is empty'
    }

    # First pass: validate every archive entry against Zip-Slip before writing anything
    foreach ($entry in $zip.Entries) {
      $name = $entry.FullName
      if ([string]::IsNullOrEmpty($name)) { continue }
      if ($name -match '[\x00-\x1F\x7F]') {
        throw 'Unsafe control character in zip entry'
      }
      if ($name.StartsWith('/') -or $name.StartsWith('\') -or $name -match '^[A-Za-z]:') {
        throw "Unsafe rooted zip entry (zip-slip blocked): $name"
      }
      if ($name -match '(^|[\\/])\.\.([\\/]|$)') {
        throw "Unsafe traversal zip entry (zip-slip blocked): $name"
      }
      $targetPath = [System.IO.Path]::GetFullPath((Join-Path $destFull $name))
      if (-not $targetPath.StartsWith($destFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Zip entry escapes target directory (zip-slip blocked): $name"
      }
    }

    # Second pass: extract verified entries
    foreach ($entry in $zip.Entries) {
      $name = $entry.FullName
      if ([string]::IsNullOrEmpty($name)) { continue }
      $targetPath = [System.IO.Path]::GetFullPath((Join-Path $destFull $name))

      if ($name.EndsWith('/') -or $name.EndsWith('\')) {
        New-Item -ItemType Directory -Path $targetPath -Force | Out-Null
        continue
      }

      $parentDir = [System.IO.Path]::GetDirectoryName($targetPath)
      if (-not [string]::IsNullOrEmpty($parentDir) -and -not (Test-Path -LiteralPath $parentDir)) {
        New-Item -ItemType Directory -Path $parentDir -Force | Out-Null
      }

      $inStream = $entry.Open()
      try {
        $outStream = [System.IO.File]::Open($targetPath, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        try {
          $inStream.CopyTo($outStream)
        } finally {
          $outStream.Dispose()
        }
      } finally {
        $inStream.Dispose()
      }
    }
  } finally {
    $zip.Dispose()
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

# Enable TLS 1.2 (and TLS 1.3 when supported by runtime)
$tls = [Net.SecurityProtocolType]::Tls12
if ([Enum]::GetNames([Net.SecurityProtocolType]) -contains 'Tls13') {
  $tls = $tls -bor [Net.SecurityProtocolType]::Tls13
}
[Net.ServicePointManager]::SecurityProtocol = $tls

Assert-ValidVersion $Version
Assert-SafePath $Prefix '-Prefix'
Assert-SafePath $BinDir '-BinDir'

$PinnedHash = $null
if (-not [string]::IsNullOrWhiteSpace($Sha256)) {
  Assert-ValidSha256 $Sha256
  $PinnedHash = $Sha256.ToLowerInvariant()
}

$Repo = 'KyaniteLabs/SandRunes'
$Platform = Get-PlatformSlug

if ($Version -eq 'latest') {
  if ($DryRun) {
    $Version = '<latest-release-tag>'
  } else {
    $ApiUrl = "https://api.github.com/repos/$Repo/releases/latest"
    Assert-HttpsUrl $ApiUrl
    $Release = Invoke-RestMethod -Uri $ApiUrl -Headers @{ 'Accept' = 'application/vnd.github+json' } -MaximumRedirection 5 -TimeoutSec 60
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
Assert-HttpsUrl $ArchiveUrl
Assert-HttpsUrl $SumsUrl

if ($DryRun) {
  Write-Host 'SandRunes dry-run plan'
  Write-Host "  platform:     $Platform"
  Write-Host "  version:      $Version"
  Write-Host "  archive:      $ArchiveUrl"
  if ($PinnedHash) {
    Write-Host "  checksum:     pinned $PinnedHash"
  } else {
    Write-Host "  checksums:    $SumsUrl"
  }
  Write-Host "  install dir:  $Prefix\versions\$Version"
  Write-Host "  active dir:   $Prefix\current"
  Write-Host "  bin dir:      $BinDir"
  Write-Host '  verification: mandatory SHA-256 + pre-extract zip-slip guard (fail-closed)'
  Write-Host '  privileges:   user-local only (zero admin elevation, system paths blocked)'
  exit 0
}

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("sandrunes-install-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $TempDir -Force | Out-Null

try {
  $ArchivePath = Join-Path $TempDir $Asset
  $SumsPath = Join-Path $TempDir 'SHA256SUMS'
  $ExtractDir = Join-Path $TempDir 'extract'
  New-Item -ItemType Directory -Path $ExtractDir -Force | Out-Null

  $webArgs = @{
    MaximumRedirection = 5
    TimeoutSec         = 300
  }
  if ($PSVersionTable.PSVersion.Major -lt 6) {
    $webArgs['UseBasicParsing'] = $true
  }

  Write-Host "Downloading $ArchiveUrl ..."
  Invoke-WebRequest -Uri $ArchiveUrl -OutFile $ArchivePath @webArgs

  if ($PinnedHash) {
    $ExpectedHash = $PinnedHash
  } else {
    Write-Host "Downloading $SumsUrl ..."
    Invoke-WebRequest -Uri $SumsUrl -OutFile $SumsPath @webArgs

    $Matches = @()
    foreach ($line in (Get-Content -Path $SumsPath)) {
      $trimmed = $line.Trim()
      if ([string]::IsNullOrWhiteSpace($trimmed) -or $trimmed.StartsWith('#')) { continue }
      $parts = $trimmed -split '\s+', 2
      if ($parts.Length -lt 2) { continue }
      $name = $parts[1].TrimStart('*')
      if ($name.StartsWith('./') -or $name.StartsWith('.\')) {
        $name = $name.Substring(2)
      }
      if ($name -eq $Asset) {
        $Matches += $parts[0].ToLowerInvariant()
      }
    }

    if ($Matches.Count -ne 1) {
      throw "Expected exactly 1 SHA256SUMS entry for $Asset, found $($Matches.Count); refusing unverified install"
    }
    $ExpectedHash = $Matches[0]
    Assert-ValidSha256 $ExpectedHash
  }

  $ActualHash = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($ActualHash -ne $ExpectedHash) {
    throw "SHA-256 mismatch for $Asset (expected $ExpectedHash, got $ActualHash)"
  }
  Write-Host "Verified SHA-256: $ActualHash"

  Expand-ZipArchiveSafely -ArchivePath $ArchivePath -DestinationDir $ExtractDir

  $InnerDirs = @(Get-ChildItem -LiteralPath $ExtractDir -Directory -Force)
  $InnerFiles = @(Get-ChildItem -LiteralPath $ExtractDir -File -Force)
  $SourceRoot = if ($InnerDirs.Count -eq 1 -and $InnerFiles.Count -eq 0) { $InnerDirs[0].FullName } else { $ExtractDir }

  $ExpectedBins = @('sandrune.exe', 'sandrunes.exe', 'sandrune', 'llama-cli.exe', 'llama-bench.exe', 'llama-server.exe')
  $HasExpectedBin = $false
  foreach ($binName in $ExpectedBins) {
    if ((Test-Path -LiteralPath (Join-Path (Join-Path $SourceRoot 'bin') $binName)) -or
        (Test-Path -LiteralPath (Join-Path $SourceRoot $binName))) {
      $HasExpectedBin = $true
      break
    }
  }
  if (-not $HasExpectedBin) {
    throw "Archive does not contain expected SandRunes binaries; aborting before modifying $Prefix"
  }

  $VersionsRoot = Join-Path $Prefix 'versions'
  New-Item -ItemType Directory -Path $VersionsRoot -Force | Out-Null
  New-Item -ItemType Directory -Path $BinDir -Force | Out-Null

  $Dest = Join-Path $VersionsRoot $Version
  $StageDest = Join-Path $VersionsRoot (".stage-$Version-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
  $BackupDest = Join-Path $VersionsRoot (".backup-$Version-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))

  New-Item -ItemType Directory -Path $StageDest -Force | Out-Null
  Copy-Item -Path (Join-Path $SourceRoot '*') -Destination $StageDest -Recurse -Force -ErrorAction Stop

  if (Test-Path -LiteralPath $Dest) {
    Move-Item -LiteralPath $Dest -Destination $BackupDest -Force
  }
  try {
    Move-Item -LiteralPath $StageDest -Destination $Dest -Force
    if (Test-Path -LiteralPath $BackupDest) {
      Remove-Item -LiteralPath $BackupDest -Recurse -Force
    }
  } catch {
    if ((Test-Path -LiteralPath $BackupDest) -and -not (Test-Path -LiteralPath $Dest)) {
      Move-Item -LiteralPath $BackupDest -Destination $Dest -Force -ErrorAction SilentlyContinue
    }
    throw
  }

  $Current = Join-Path $Prefix 'current'
  $StageCurrent = Join-Path $Prefix (".current-stage-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
  $BackupCurrent = Join-Path $Prefix (".current-backup-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))

  New-Item -ItemType Directory -Path $StageCurrent -Force | Out-Null
  Copy-Item -Path (Join-Path $Dest '*') -Destination $StageCurrent -Recurse -Force -ErrorAction Stop

  if (Test-Path -LiteralPath $Current) {
    Move-Item -LiteralPath $Current -Destination $BackupCurrent -Force
  }
  try {
    Move-Item -LiteralPath $StageCurrent -Destination $Current -Force
    if (Test-Path -LiteralPath $BackupCurrent) {
      Remove-Item -LiteralPath $BackupCurrent -Recurse -Force
    }
  } catch {
    if ((Test-Path -LiteralPath $BackupCurrent) -and -not (Test-Path -LiteralPath $Current)) {
      Move-Item -LiteralPath $BackupCurrent -Destination $Current -Force -ErrorAction SilentlyContinue
    }
    throw
  }

  $CurrentBin = Join-Path $Current 'bin'
  if (Test-Path -LiteralPath $CurrentBin) {
    Copy-Item -Path (Join-Path $CurrentBin '*') -Destination $BinDir -Recurse -Force
  } else {
    foreach ($binName in $ExpectedBins) {
      $candidate = Join-Path $Current $binName
      if (Test-Path -LiteralPath $candidate) {
        Copy-Item -LiteralPath $candidate -Destination $BinDir -Force
      }
    }
  }

  Write-Host "Installed SandRunes $Version to $Dest"
  $UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
  if ($UserPath -notlike "*$BinDir*") {
    Write-Host "`nAdd $BinDir to your user PATH:"
    Write-Host "  [Environment]::SetEnvironmentVariable('Path', `"$BinDir;`$env:Path`", 'User')"
  }
  Write-Host "`nVerify your GPU with:`n  sandrune doctor"
} finally {
  if (Test-Path -LiteralPath $TempDir) {
    Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
  }
}
