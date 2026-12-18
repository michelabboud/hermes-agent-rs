#Requires -Version 7.4
<#
.SYNOPSIS
Install or uninstall Hermes Agent RS for the current Windows user.

.DESCRIPTION
Install: downloads the latest native release bundle for x64 Windows from
GitHub (or takes a local bundle), verifies its SHA-256 before anything is
extracted or run, streams the single entry bin/hermes-agent.exe out of it
into a private temporary directory, and runs that agent's own
`install --bundle <zip> --sha256 <hex> --prefix <prefix>`, which stages and
selects the release under the prefix.

Trust chain: SHA256SUMS and the archive come from the same
releases/latest/download route over HTTPS, and every redirect must stay on
HTTPS. The archive's digest must equal its single SHA256SUMS line before
anything is read out of it. Nothing else in the archive is extracted.

Uninstall: validates the managed prefix (owner marker, selection, the
literal selected generation path with no reparse point anywhere in it),
verifies the selected hermes-agent.exe against its bundle manifest, copies
it to a private temporary directory and runs that copy as
`uninstall --yes --prefix <prefix>`, so Windows can delete the original
executables. If an earlier uninstall was interrupted (for example by a
running Hermes Agent holding its executable open), the agent's removal
journal (remove.json) is kept and the rerun resumes from it: the agent to
run is verified against the digest the journal recorded.

The script never changes the registry, the Startup folder or PATH, never
asks for elevation and refuses to run elevated. The exit status of the
agent is the script's exit status.

.PARAMETER Prefix
Absolute install prefix. Default: %LOCALAPPDATA%\HermesAgentRs.

.PARAMETER Bundle
Install this local release ZIP instead of downloading the latest release.
Requires -Sha256.

.PARAMETER Sha256
Expected SHA-256 of -Bundle (64 hexadecimal characters). Requires -Bundle.

.PARAMETER Uninstall
Remove the managed installation under the prefix (user data is kept).

.PARAMETER Help
Show usage and exit.

.EXAMPLE
pwsh -NoProfile -File install.ps1

.EXAMPLE
pwsh -NoProfile -File install.ps1 -Bundle .\hermes-agent-rs-1.2.3-x86_64-pc-windows-msvc.zip -Sha256 <hex>

.EXAMPLE
pwsh -NoProfile -File install.ps1 -Uninstall
#>
[CmdletBinding()]
param(
    [string]$Prefix,
    [string]$Bundle,
    [string]$Sha256,
    [switch]$Uninstall,
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
# A failing agent must hand back its exit status, not throw.
$PSNativeCommandUseErrorActionPreference = $false
# Pass each argument as exactly one argv entry (paths with spaces).
$PSNativeCommandArgumentPassing = 'Standard'

Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.ZipFile

# --- constants --------------------------------------------------------------------
# Every name carries the Hermes prefix: the offline tests dot-source this
# file into their own scope.

$HermesReleaseBaseUrl = 'https://github.com/michelabboud/hermes-agent-rs/releases/latest/download'
$HermesSumsName = 'SHA256SUMS'
$HermesAssetPrefix = 'hermes-agent-rs-'
$HermesTarget = 'x86_64-pc-windows-msvc'
# The one archive entry this script reads, and the name of its private copy.
$HermesAgentEntry = 'bin/hermes-agent.exe'
$HermesAgentFileName = 'hermes-agent.exe'
# Default prefix below %LOCALAPPDATA% (same as `hermes-agent install`).
$HermesDefaultPrefixLeaf = 'HermesAgentRs'
# SHA256SUMS is a handful of lines; 64 KiB is generous.
$HermesSumsMaxBytes = 65536
# Same cap the Rust installer applies to a bundle (512 MiB).
$HermesArchiveMaxBytes = 536870912
# The agent executable must be 1 byte .. 256 MiB.
$HermesAgentMaxBytes = 268435456
$HermesConnectTimeoutSeconds = 10
$HermesSumsMaxSeconds = 180
# The archive is far larger than SHA256SUMS; a slow link still finishes,
# and a stalled transfer is cut by the speed floor below (same as install.sh).
$HermesArchiveMaxSeconds = 1800
$HermesStallFloorBytesPerSecond = 1024
$HermesStallWindowSeconds = 60
$HermesMaxRedirects = 10
$HermesCopyBufferBytes = 65536
$HermesUserAgent = 'hermes-agent-rs-install-ps1'
# Managed prefix layout (crates/hermes-installer/src/managed.rs).
$HermesOwnerName = 'owner.json'
$HermesOwnerValue = 'hermes-agent-rs'
$HermesSelectionName = 'selection.json'
$HermesJournalName = 'remove.json'
$HermesReleasesDir = 'releases'
$HermesPayloadDir = 'payload'
$HermesManifestRelative = 'share/manifest.json'
$HermesOwnerMaxBytes = 4096
$HermesSelectionMaxBytes = 4096
$HermesManifestMaxBytes = 1048576
$HermesJournalMaxBytes = 1048576
$HermesJsonMaxDepth = 16

$HermesExitFailure = 1
$HermesExitUsage = 2
$HermesUsageErrorId = 'HermesInstallUsage'
$HermesRerunAdvice = 'The latest release may have changed during the download; rerun the installer. Nothing was installed.'

# --- output -------------------------------------------------------------------------

function Write-HermesInfo([string]$Message) {
    Write-Host $Message
}

function Write-HermesError([string]$Message) {
    [Console]::Error.WriteLine("install.ps1: error: $Message")
}

function Write-HermesUsage {
    Write-HermesInfo @"
Install Hermes Agent RS for the current Windows user.

Usage:
  pwsh -NoProfile -File install.ps1 [-Prefix PATH]
  pwsh -NoProfile -File install.ps1 -Bundle PATH -Sha256 HEX [-Prefix PATH]
  pwsh -NoProfile -File install.ps1 -Uninstall [-Prefix PATH]

Options:
  -Prefix PATH   Absolute install prefix (default: %LOCALAPPDATA%\$HermesDefaultPrefixLeaf)
  -Bundle PATH   Install this local release ZIP instead of downloading the
                 latest release (requires -Sha256)
  -Sha256 HEX    Expected SHA-256 of -Bundle (64 hexadecimal characters;
                 requires -Bundle)
  -Uninstall     Remove the managed installation under the prefix; user
                 data is kept
  -Help          Show this help

Supported platform: Windows x64, PowerShell 7.4 or later, not elevated.
Nothing outside the prefix is changed: no registry, no Startup folder,
no PATH edits.
"@
}

# A terminating error the main function reports with exit status 2.
function New-HermesUsageError([string]$Message) {
    $record = [System.Management.Automation.ErrorRecord]::new(
        [System.ArgumentException]::new($Message),
        $HermesUsageErrorId,
        [System.Management.Automation.ErrorCategory]::InvalidArgument,
        $null)
    return $record
}

# The message a user should see for an exception: a .NET method call is
# wrapped by PowerShell, so report what the method itself said.
function Get-HermesErrorMessage([System.Exception]$Exception) {
    $current = $Exception
    while ($current -is [System.Management.Automation.MethodInvocationException] -and $null -ne $current.InnerException) {
        $current = $current.InnerException
    }
    return $current.Message
}

# The innermost message (a socket or TLS failure under HttpRequestException).
function Get-HermesInnermostMessage([System.Exception]$Exception) {
    $current = $Exception
    while ($null -ne $current.InnerException) { $current = $current.InnerException }
    return $current.Message
}

function Test-HermesCanceled([System.Exception]$Exception) {
    for ($current = $Exception; $null -ne $current; $current = $current.InnerException) {
        if ($current -is [System.OperationCanceledException]) { return $true }
    }
    return $false
}

# --- small checks ---------------------------------------------------------------------

# True iff $Value is 64 lowercase hexadecimal characters.
function Test-HermesLowerSha256([string]$Value) {
    return $Value -cmatch '\A[0-9a-f]{64}\z'
}

# True iff $Value is a stable MAJOR.MINOR.PATCH version: decimal parts,
# no leading zero except a lone 0, at most 19 digits each (always fits in
# u64), no prerelease or build suffix. Matches install.sh and the Rust
# installer's rule.
function Test-HermesStableVersion([string]$Value) {
    return $Value -cmatch '\A(0|[1-9][0-9]{0,18})\.(0|[1-9][0-9]{0,18})\.(0|[1-9][0-9]{0,18})\z'
}

# --- host -----------------------------------------------------------------------------

# Runtime guard: x64 Windows, not elevated. Kept a runtime check so the
# script still parses (and its offline tests run) on any host.
function Assert-HermesHost {
    if (-not $IsWindows) {
        throw "this installer supports x64 Windows only (this host is $([System.Runtime.InteropServices.RuntimeInformation]::OSDescription)); on Linux or macOS use install.sh"
    }
    $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture
    if ($arch -ne [System.Runtime.InteropServices.Architecture]::X64) {
        throw "this installer supports x64 Windows only; this Windows reports the $arch architecture"
    }
    $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
    try {
        $principal = [System.Security.Principal.WindowsPrincipal]::new($identity)
        if ($principal.IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)) {
            throw 'refusing to run elevated; run from a normal (non-administrator) PowerShell as the user who will use Hermes Agent (it installs under that user''s profile)'
        }
    } finally {
        $identity.Dispose()
    }
}

# --- prefix ---------------------------------------------------------------------------

# The absolute, normalized prefix: -Prefix when given, else
# %LOCALAPPDATA%\HermesAgentRs. Relative paths, `..` components and
# filesystem roots are usage errors.
function Resolve-HermesPrefix([string]$Prefix, [bool]$Given) {
    if ($Given) {
        if ([string]::IsNullOrWhiteSpace($Prefix)) {
            throw (New-HermesUsageError '-Prefix needs a non-empty path')
        }
        if (-not [System.IO.Path]::IsPathFullyQualified($Prefix)) {
            throw (New-HermesUsageError "-Prefix '$Prefix' must be an absolute path")
        }
        $raw = $Prefix
    } else {
        $base = $env:LOCALAPPDATA
        if ([string]::IsNullOrEmpty($base) -or -not [System.IO.Path]::IsPathFullyQualified($base)) {
            throw (New-HermesUsageError 'LOCALAPPDATA is not an absolute path; pass -Prefix to choose the install location')
        }
        $raw = [System.IO.Path]::Combine($base, $HermesDefaultPrefixLeaf)
    }
    foreach ($component in $raw.Split([char[]]@([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar))) {
        if ($component -ceq '..') {
            throw (New-HermesUsageError "-Prefix '$raw' must not contain '..' components")
        }
    }
    $full = [System.IO.Path]::GetFullPath($raw)
    $root = [System.IO.Path]::GetPathRoot($full)
    $trimmed = $full.TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
    if ($trimmed.Length -le $root.TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar).Length) {
        throw (New-HermesUsageError "-Prefix '$raw' must not be a filesystem root")
    }
    return $trimmed
}

# --- temporary directory -------------------------------------------------------------------

# Restrict $Path to the current user (Windows: a protected ACL granting
# only the current user; elsewhere: mode 0700).
function Set-HermesPrivate([string]$Path, [bool]$Directory) {
    if ($IsWindows) {
        $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
        try {
            $sid = $identity.User
        } finally {
            $identity.Dispose()
        }
        if ($Directory) {
            $security = [System.Security.AccessControl.DirectorySecurity]::new()
            $inherit = [System.Security.AccessControl.InheritanceFlags]'ContainerInherit, ObjectInherit'
        } else {
            $security = [System.Security.AccessControl.FileSecurity]::new()
            $inherit = [System.Security.AccessControl.InheritanceFlags]::None
        }
        $security.SetAccessRuleProtection($true, $false)
        $rule = [System.Security.AccessControl.FileSystemAccessRule]::new(
            $sid,
            [System.Security.AccessControl.FileSystemRights]::FullControl,
            $inherit,
            [System.Security.AccessControl.PropagationFlags]::None,
            [System.Security.AccessControl.AccessControlType]::Allow)
        $security.AddAccessRule($rule)
        if ($Directory) {
            [System.IO.FileSystemAclExtensions]::SetAccessControl([System.IO.DirectoryInfo]::new($Path), $security)
        } else {
            [System.IO.FileSystemAclExtensions]::SetAccessControl([System.IO.FileInfo]::new($Path), $security)
        }
    } else {
        $mode = [System.IO.UnixFileMode]'UserRead, UserWrite, UserExecute'
        [System.IO.File]::SetUnixFileMode($Path, $mode)
    }
}

# Create a new, exclusive, private directory below the system temp root.
function New-HermesWorkDir {
    $root = [System.IO.Path]::GetTempPath()
    if (-not [System.IO.Directory]::Exists($root)) {
        throw "the temporary directory '$root' does not exist"
    }
    $name = 'hermes-agent-rs-install-' + [Convert]::ToHexString([System.Security.Cryptography.RandomNumberGenerator]::GetBytes(16)).ToLowerInvariant()
    $path = [System.IO.Path]::Combine($root, $name)
    # Fails when the name exists: the directory is ours alone.
    $null = New-Item -ItemType Directory -Path $path
    try {
        Set-HermesPrivate -Path $path -Directory $true
    } catch {
        Remove-Item -LiteralPath $path -Force
        throw
    }
    return $path
}

function Remove-HermesWorkDir([string]$Path) {
    if ([string]::IsNullOrEmpty($Path) -or -not [System.IO.Directory]::Exists($Path)) { return }
    try {
        Remove-Item -LiteralPath $Path -Recurse -Force
    } catch {
        Write-HermesError "could not remove the temporary directory '$Path': $(Get-HermesErrorMessage $_.Exception); remove it by hand"
    }
}

# --- download -------------------------------------------------------------------------------

# Copy $Source to $Destination, at most $MaxBytes, honouring
# $CancellationToken (the total time limit) and cutting a transfer that
# stays below the stall floor for a whole window. When $ExpectedLength is
# set the byte count must equal it. Returns the byte count.
function Copy-HermesBoundedStream {
    param(
        [System.IO.Stream]$Source,
        [System.IO.Stream]$Destination,
        [long]$MaxBytes,
        [Nullable[long]]$ExpectedLength,
        [System.Threading.CancellationToken]$CancellationToken,
        [string]$What
    )
    $buffer = [byte[]]::new($HermesCopyBufferBytes)
    $total = [long]0
    $windowBytes = [long]0
    $window = [System.Diagnostics.Stopwatch]::StartNew()
    while ($true) {
        if ($CancellationToken.IsCancellationRequested) {
            throw "$What timed out"
        }
        $readCts = [System.Threading.CancellationTokenSource]::CreateLinkedTokenSource($CancellationToken)
        try {
            $readCts.CancelAfter([TimeSpan]::FromSeconds($HermesStallWindowSeconds))
            try {
                $read = $Source.ReadAsync($buffer, 0, $buffer.Length, $readCts.Token).GetAwaiter().GetResult()
            } catch {
                if (Test-HermesCanceled $_.Exception) {
                    if ($CancellationToken.IsCancellationRequested) { throw "$What timed out" }
                    throw "$What stalled: no data for $HermesStallWindowSeconds s"
                }
                throw "$What could not be read: $(Get-HermesInnermostMessage $_.Exception)"
            }
        } finally {
            $readCts.Dispose()
        }
        if ($read -eq 0) { break }
        if ($total + $read -gt $MaxBytes) {
            throw "$What is larger than the $MaxBytes-byte limit"
        }
        $Destination.Write($buffer, 0, $read)
        $total += $read
        $windowBytes += $read
        if ($window.Elapsed.TotalSeconds -ge $HermesStallWindowSeconds) {
            if ($windowBytes -lt $HermesStallFloorBytesPerSecond * $HermesStallWindowSeconds) {
                throw "$What stalled: below $HermesStallFloorBytesPerSecond bytes/s for $HermesStallWindowSeconds s"
            }
            $window.Restart()
            $windowBytes = 0
        }
    }
    $Destination.Flush()
    if ($null -ne $ExpectedLength -and $total -ne $ExpectedLength) {
        throw "$What`: received $total bytes but expected $ExpectedLength"
    }
    return $total
}

# The next URL of a redirect chain; only HTTPS targets are followed.
function Resolve-HermesRedirect([Uri]$Current, [Uri]$Location) {
    if ($Location.IsAbsoluteUri) {
        $next = $Location
    } else {
        $next = [Uri]::new($Current, $Location)
    }
    if ($next.Scheme -cne 'https') {
        throw "refusing to follow a redirect from $Current to the non-HTTPS URL $next"
    }
    return $next
}

# Download $Uri to the new file $Destination over HTTPS only (every
# redirect checked), with a connect timeout, a total time limit, a stall
# floor and a byte cap; the body length must match a declared
# Content-Length.
function Invoke-HermesDownload {
    param(
        [string]$Uri,
        [string]$Destination,
        [long]$MaxBytes,
        [int]$TotalSeconds
    )
    $current = [Uri]::new($Uri)
    if ($current.Scheme -cne 'https') {
        throw "refusing to download from the non-HTTPS URL $Uri"
    }
    $cts = [System.Threading.CancellationTokenSource]::new([TimeSpan]::FromSeconds($TotalSeconds))
    $handler = [System.Net.Http.SocketsHttpHandler]::new()
    $handler.AllowAutoRedirect = $false
    $handler.ConnectTimeout = [TimeSpan]::FromSeconds($HermesConnectTimeoutSeconds)
    $handler.AutomaticDecompression = [System.Net.DecompressionMethods]::None
    $client = [System.Net.Http.HttpClient]::new($handler, $true)
    try {
        $client.Timeout = [System.Threading.Timeout]::InfiniteTimeSpan
        for ($hop = 0; ; $hop++) {
            $request = [System.Net.Http.HttpRequestMessage]::new([System.Net.Http.HttpMethod]::Get, $current)
            $response = $null
            try {
                $request.Headers.UserAgent.ParseAdd($HermesUserAgent)
                try {
                    $response = $client.SendAsync($request, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead, $cts.Token).GetAwaiter().GetResult()
                } catch {
                    if ($cts.IsCancellationRequested) { throw "download of $Uri timed out after $TotalSeconds s" }
                    throw "download of $Uri failed: $(Get-HermesInnermostMessage $_.Exception)"
                }
                $status = [int]$response.StatusCode
                if ($status -in @(301, 302, 303, 307, 308)) {
                    if ($hop -ge $HermesMaxRedirects) {
                        throw "download of $Uri failed: more than $HermesMaxRedirects redirects"
                    }
                    $location = $response.Headers.Location
                    if ($null -eq $location) {
                        throw "download of $Uri failed: HTTP $status redirect without a Location"
                    }
                    $current = Resolve-HermesRedirect -Current $current -Location $location
                    continue
                }
                if ($status -lt 200 -or $status -gt 299) {
                    throw "download of $Uri failed: HTTP $status"
                }
                $length = $response.Content.Headers.ContentLength
                if ($null -ne $length -and $length -gt $MaxBytes) {
                    throw "$Uri is $length bytes, over the $MaxBytes-byte limit"
                }
                $body = $response.Content.ReadAsStream($cts.Token)
                try {
                    $out = [System.IO.FileStream]::new($Destination, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
                    try {
                        $null = Copy-HermesBoundedStream -Source $body -Destination $out -MaxBytes $MaxBytes -ExpectedLength $length -CancellationToken $cts.Token -What $Uri
                    } finally {
                        $out.Dispose()
                    }
                } finally {
                    $body.Dispose()
                }
                return
            } finally {
                if ($null -ne $response) { $response.Dispose() }
                $request.Dispose()
            }
        }
    } finally {
        $client.Dispose()
        $cts.Dispose()
    }
}

# The single SHA256SUMS line for this target: @{ Asset; Sha256; Version }.
# Lines are `<digest>  <name>`; exactly one must name a
# hermes-agent-rs-<version>-<target>.zip, with a stable version and a
# lowercase 64-hex digest.
function Select-HermesSumLine([string]$SumsPath, [string]$Target) {
    $strict = [System.Text.UTF8Encoding]::new($false, $true)
    try {
        $text = $strict.GetString([System.IO.File]::ReadAllBytes($SumsPath))
    } catch {
        throw "$HermesSumsName is not valid UTF-8 text"
    }
    $suffix = "-$Target.zip"
    $found = [System.Collections.Generic.List[string]]::new()
    foreach ($rawLine in $text.Split("`n")) {
        $line = $rawLine.TrimEnd("`r")
        $separator = $line.IndexOf('  ', [StringComparison]::Ordinal)
        if ($separator -lt 0) { continue }
        $name = $line.Substring($separator + 2)
        if ($name.Length -ge $HermesAssetPrefix.Length + $suffix.Length -and
            $name.StartsWith($HermesAssetPrefix, [StringComparison]::Ordinal) -and
            $name.EndsWith($suffix, [StringComparison]::Ordinal)) {
            $found.Add($line)
        }
    }
    if ($found.Count -eq 0) {
        throw "no $HermesSumsName line names a $Target archive in the latest release. The release may still be uploading or may not support this platform; rerun later."
    }
    if ($found.Count -ne 1) {
        throw "$($found.Count) $HermesSumsName lines name a $Target archive; expected exactly one. Refusing to guess. $HermesRerunAdvice"
    }
    $line = $found[0]
    $separator = $line.IndexOf('  ', [StringComparison]::Ordinal)
    $digest = $line.Substring(0, $separator)
    $asset = $line.Substring($separator + 2)
    $version = $asset.Substring($HermesAssetPrefix.Length, $asset.Length - $HermesAssetPrefix.Length - $suffix.Length)
    if (-not (Test-HermesStableVersion $version)) {
        throw "$HermesSumsName names version '$version', which is not a stable MAJOR.MINOR.PATCH release"
    }
    if (-not (Test-HermesLowerSha256 $digest)) {
        throw "the $HermesSumsName digest for $asset is not 64 lowercase hexadecimal characters"
    }
    return [pscustomobject]@{ Asset = $asset; Sha256 = $digest; Version = $version }
}

# --- local bundle ---------------------------------------------------------------------------

# Copy the -Bundle file into the private directory (so it cannot change
# between the digest check, the extraction and the install) and return
# the copy's path.
function Copy-HermesLocalBundle([string]$Bundle, [string]$WorkDir, [string]$Target) {
    $here = (Get-Location -PSProvider FileSystem).ProviderPath
    $full = [System.IO.Path]::GetFullPath($Bundle, $here)
    $info = [System.IO.FileInfo]::new($full)
    if (-not $info.Exists) {
        throw "-Bundle '$Bundle' is not a regular file"
    }
    $base = $info.Name
    $suffix = "-$Target.zip"
    if ($base.StartsWith($HermesAssetPrefix, [StringComparison]::Ordinal) -and $base.EndsWith('.zip', [StringComparison]::Ordinal)) {
        if (-not ($base.Length -ge $HermesAssetPrefix.Length + $suffix.Length -and $base.EndsWith($suffix, [StringComparison]::Ordinal))) {
            throw "-Bundle '$base' is not a $Target bundle"
        }
        $version = $base.Substring($HermesAssetPrefix.Length, $base.Length - $HermesAssetPrefix.Length - $suffix.Length)
        if (-not (Test-HermesStableVersion $version)) {
            throw "-Bundle names version '$version', which is not a stable MAJOR.MINOR.PATCH release"
        }
    } elseif (-not $base.EndsWith('.zip', [StringComparison]::OrdinalIgnoreCase)) {
        $base = "$HermesAssetPrefix$Target-bundle.zip"
    }
    if ($info.Length -gt $HermesArchiveMaxBytes) {
        throw "-Bundle is $($info.Length) bytes, over the $HermesArchiveMaxBytes-byte limit"
    }
    $copy = [System.IO.Path]::Combine($WorkDir, $base)
    $in = [System.IO.FileStream]::new($full, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        $out = [System.IO.FileStream]::new($copy, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        try {
            $null = Copy-HermesBoundedStream -Source $in -Destination $out -MaxBytes $HermesArchiveMaxBytes -ExpectedLength $null -CancellationToken ([System.Threading.CancellationToken]::None) -What '-Bundle'
        } finally {
            $out.Dispose()
        }
    } finally {
        $in.Dispose()
    }
    return $copy
}

# --- verify, extract, run --------------------------------------------------------------------

function Get-HermesFileSha256([string]$Path) {
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

# Stream the single bin/hermes-agent.exe entry of the verified archive to
# $Destination. Nothing else is extracted.
function Expand-HermesAgent([string]$Archive, [string]$Destination, [string]$AssetName) {
    $zip = [System.IO.Compression.ZipFile]::OpenRead($Archive)
    try {
        $found = @($zip.Entries | Where-Object { $_.FullName -ceq $HermesAgentEntry })
        if ($found.Count -ne 1) {
            throw "$AssetName must contain exactly one $HermesAgentEntry entry (found $($found.Count))"
        }
        $entry = $found[0]
        if ($entry.Length -lt 1) {
            throw "$HermesAgentEntry in $AssetName is empty"
        }
        if ($entry.Length -gt $HermesAgentMaxBytes) {
            throw "$HermesAgentEntry in $AssetName is $($entry.Length) bytes, over the $HermesAgentMaxBytes-byte limit"
        }
        $in = $entry.Open()
        try {
            $out = [System.IO.FileStream]::new($Destination, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
            try {
                $null = Copy-HermesBoundedStream -Source $in -Destination $out -MaxBytes $HermesAgentMaxBytes -ExpectedLength $entry.Length -CancellationToken ([System.Threading.CancellationToken]::None) -What "$HermesAgentEntry in $AssetName"
            } finally {
                $out.Dispose()
            }
        } finally {
            $in.Dispose()
        }
    } finally {
        $zip.Dispose()
    }
    Set-HermesAgentExecutable $Destination
}

# Windows runs any .exe; Unix hosts reach this only under the offline
# tests (the host guard refuses them), where the copy must be executable.
function Set-HermesAgentExecutable([string]$Path) {
    if (-not $IsWindows) {
        [System.IO.File]::SetUnixFileMode($Path, [System.IO.UnixFileMode]'UserRead, UserWrite, UserExecute')
    }
}

# Run the private agent copy with exactly $Arguments; its output goes to
# the console and its exit status is returned.
function Invoke-HermesAgent([string]$Path, [string[]]$Arguments) {
    & $Path @Arguments | Out-Host
    return [int]$LASTEXITCODE
}

# --- managed prefix (uninstall) --------------------------------------------------------------

# Attributes of $Path without following a link, or $null when it is absent.
function Get-HermesAttributes([string]$Path) {
    try {
        return [System.IO.File]::GetAttributes($Path)
    } catch [System.IO.FileNotFoundException], [System.IO.DirectoryNotFoundException] {
        return $null
    }
}

# $Path must exist as a plain directory or regular file (per $Kind) and
# must not be a reparse point: no symlink, junction or mount point.
function Assert-HermesPlainItem([string]$Path, [ValidateSet('Directory', 'File')][string]$Kind) {
    $attributes = Get-HermesAttributes $Path
    if ($null -eq $attributes) {
        throw "'$Path' does not exist"
    }
    if ($attributes.HasFlag([System.IO.FileAttributes]::ReparsePoint)) {
        throw "'$Path' is a reparse point (a link or junction); refusing to follow it"
    }
    $isDirectory = $attributes.HasFlag([System.IO.FileAttributes]::Directory)
    if ($Kind -eq 'Directory' -and -not $isDirectory) {
        throw "'$Path' is not a directory"
    }
    if ($Kind -eq 'File' -and $isDirectory) {
        throw "'$Path' is not a regular file"
    }
}

# Parse a small JSON file strictly: regular file, capped size, strict
# UTF-8, no comments or trailing commas. The caller disposes the result.
function Read-HermesJsonFile([string]$Path, [long]$MaxBytes) {
    Assert-HermesPlainItem -Path $Path -Kind File
    $stream = [System.IO.FileStream]::new($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        $buffer = [System.IO.MemoryStream]::new()
        try {
            $null = Copy-HermesBoundedStream -Source $stream -Destination $buffer -MaxBytes $MaxBytes -ExpectedLength $null -CancellationToken ([System.Threading.CancellationToken]::None) -What "'$Path'"
            $bytes = $buffer.ToArray()
        } finally {
            $buffer.Dispose()
        }
    } finally {
        $stream.Dispose()
    }
    $options = [System.Text.Json.JsonDocumentOptions]::new()
    $options.MaxDepth = $HermesJsonMaxDepth
    try {
        $text = [System.Text.UTF8Encoding]::new($false, $true).GetString($bytes)
        return [System.Text.Json.JsonDocument]::Parse($text, $options)
    } catch {
        throw "'$Path' is malformed: $(Get-HermesErrorMessage $_.Exception)"
    }
}

# The properties of a JSON object as name -> JsonElement. Every name in
# $Required must be present; a duplicate name, or (unless $AllowUnknown)
# a name outside $Required + $Optional, is an error.
function Get-HermesJsonFields {
    param(
        [System.Text.Json.JsonElement]$Element,
        [string[]]$Required,
        [string[]]$Optional = @(),
        [bool]$AllowUnknown = $false,
        [string]$What
    )
    if ($Element.ValueKind -ne [System.Text.Json.JsonValueKind]::Object) {
        throw "$What is not a JSON object"
    }
    $fields = [System.Collections.Generic.Dictionary[string, System.Text.Json.JsonElement]]::new([StringComparer]::Ordinal)
    foreach ($property in $Element.EnumerateObject()) {
        if ($fields.ContainsKey($property.Name)) {
            throw "$What has the field '$($property.Name)' twice"
        }
        if (-not $AllowUnknown -and $property.Name -cnotin $Required -and $property.Name -cnotin $Optional) {
            throw "$What has the unknown field '$($property.Name)'"
        }
        $fields[$property.Name] = $property.Value
    }
    foreach ($name in $Required) {
        if (-not $fields.ContainsKey($name)) {
            throw "$What has no '$name' field"
        }
    }
    return , $fields
}

function Get-HermesJsonString([System.Text.Json.JsonElement]$Element, [string]$What) {
    if ($Element.ValueKind -ne [System.Text.Json.JsonValueKind]::String) {
        throw "$What is not a string"
    }
    return $Element.GetString()
}

# A JSON number written exactly as a decimal integer (no fraction,
# exponent or sign), as serde reads an unsigned integer field.
function Get-HermesJsonUnsigned([System.Text.Json.JsonElement]$Element, [string]$What) {
    $raw = $Element.GetRawText()
    $value = [uint64]0
    if ($Element.ValueKind -ne [System.Text.Json.JsonValueKind]::Number -or
        $raw -cnotmatch '\A(0|[1-9][0-9]*)\z' -or
        -not [uint64]::TryParse($raw, [ref]$value)) {
        throw "$What is not an unsigned integer"
    }
    return $value
}

# A generation identity { version, sha256 } validated like
# managed::Generation::dir_name: stable version, lowercase 64-hex digest.
function Read-HermesGeneration([System.Text.Json.JsonElement]$Element, [string]$What) {
    $fields = Get-HermesJsonFields -Element $Element -Required @('version', 'sha256') -What $What
    $version = Get-HermesJsonString $fields['version'] "$What version"
    $digest = Get-HermesJsonString $fields['sha256'] "$What sha256"
    if (-not (Test-HermesStableVersion $version)) {
        throw "$What has version '$version', which is not MAJOR.MINOR.PATCH"
    }
    if (-not (Test-HermesLowerSha256 $digest)) {
        throw "$What has digest '$digest', which is not 64 lowercase hexadecimal characters"
    }
    return [pscustomobject]@{ Version = $version; Sha256 = $digest }
}

# owner.json must be exactly {"schema":1,"owner":"hermes-agent-rs"}.
function Assert-HermesOwner([string]$PrefixPath) {
    $path = [System.IO.Path]::Combine($PrefixPath, $HermesOwnerName)
    $attributes = Get-HermesAttributes $path
    if ($null -eq $attributes) {
        throw "no managed Hermes Agent installation found at '$PrefixPath' (no $HermesOwnerName); nothing was removed"
    }
    $document = Read-HermesJsonFile -Path $path -MaxBytes $HermesOwnerMaxBytes
    try {
        $fields = Get-HermesJsonFields -Element $document.RootElement -Required @('schema', 'owner') -What "'$path'"
        $schema = Get-HermesJsonUnsigned $fields['schema'] "'$path' schema"
        $owner = Get-HermesJsonString $fields['owner'] "'$path' owner"
    } finally {
        $document.Dispose()
    }
    if ($schema -ne 1 -or $owner -cne $HermesOwnerValue) {
        throw "'$path' does not mark a Hermes Agent RS prefix (schema $schema, owner '$owner'); nothing was removed"
    }
}

# The selected (current) generation from selection.json, validated like
# managed::read_selection: schema 1, no unknown or duplicate fields, both
# identities in grammar, previous distinct from current.
function Read-HermesSelection([string]$PrefixPath) {
    $path = [System.IO.Path]::Combine($PrefixPath, $HermesSelectionName)
    try {
        $document = Read-HermesJsonFile -Path $path -MaxBytes $HermesSelectionMaxBytes
        try {
            $what = "'$path'"
            $fields = Get-HermesJsonFields -Element $document.RootElement -Required @('schema', 'current') -Optional @('previous') -What $what
            $schema = Get-HermesJsonUnsigned $fields['schema'] "$what schema"
            if ($schema -ne 1) {
                throw "$what has schema $schema, expected 1"
            }
            $current = Read-HermesGeneration $fields['current'] "$what current release"
            if ($fields.ContainsKey('previous') -and $fields['previous'].ValueKind -ne [System.Text.Json.JsonValueKind]::Null) {
                $previous = Read-HermesGeneration $fields['previous'] "$what previous release"
                if ($previous.Version -ceq $current.Version -and $previous.Sha256 -ceq $current.Sha256) {
                    throw "$what names the same release as current and previous"
                }
            }
        } finally {
            $document.Dispose()
        }
    } catch {
        $message = Get-HermesErrorMessage $_.Exception
        if (-not $message.Contains($HermesSelectionName)) {
            $message = "'$path': $message"
        }
        throw "$message; nothing was removed"
    }
    return $current
}

# Check the literal chain prefix\releases\<gen>\payload\bin\hermes-agent.exe
# (and payload\share\manifest.json when $WithManifest): plain directories
# and regular files only. Returns @{ Agent; Manifest } paths.
function Get-HermesGenerationPaths([string]$PrefixPath, [string]$GenerationName, [bool]$WithManifest) {
    $releases = [System.IO.Path]::Combine($PrefixPath, $HermesReleasesDir)
    $generation = [System.IO.Path]::Combine($releases, $GenerationName)
    $payload = [System.IO.Path]::Combine($generation, $HermesPayloadDir)
    $bin = [System.IO.Path]::Combine($payload, 'bin')
    $agent = [System.IO.Path]::Combine($bin, $HermesAgentFileName)
    foreach ($directory in @($PrefixPath, $releases, $generation, $payload, $bin)) {
        Assert-HermesPlainItem -Path $directory -Kind Directory
    }
    Assert-HermesPlainItem -Path $agent -Kind File
    $manifest = $null
    if ($WithManifest) {
        $share = [System.IO.Path]::Combine($payload, 'share')
        Assert-HermesPlainItem -Path $share -Kind Directory
        $manifest = [System.IO.Path]::Combine($share, 'manifest.json')
        Assert-HermesPlainItem -Path $manifest -Kind File
    }
    return [pscustomobject]@{ Agent = $agent; Manifest = $manifest }
}

# The manifest entry for bin/hermes-agent.exe: @{ Sha256; Size }.
function Read-HermesManifestAgent([string]$ManifestPath) {
    $what = "the bundle manifest '$ManifestPath'"
    $document = Read-HermesJsonFile -Path $ManifestPath -MaxBytes $HermesManifestMaxBytes
    try {
        $fields = Get-HermesJsonFields -Element $document.RootElement -Required @('schema_version', 'files') -AllowUnknown $true -What $what
        $schema = Get-HermesJsonUnsigned $fields['schema_version'] "$what schema_version"
        if ($schema -ne 1) {
            throw "$what has schema_version $schema, expected 1"
        }
        $files = $fields['files']
        if ($files.ValueKind -ne [System.Text.Json.JsonValueKind]::Array) {
            throw "$what files is not an array"
        }
        $found = [System.Collections.Generic.List[object]]::new()
        foreach ($file in $files.EnumerateArray()) {
            $entry = Get-HermesJsonFields -Element $file -Required @('path', 'sha256', 'size') -AllowUnknown $true -What "an entry of $what"
            $path = Get-HermesJsonString $entry['path'] "a path in $what"
            if ($path -ceq $HermesAgentEntry) {
                $digest = Get-HermesJsonString $entry['sha256'] "the $HermesAgentEntry digest in $what"
                if ($digest -cnotmatch '\A[0-9A-Fa-f]{64}\z') {
                    throw "$what lists $HermesAgentEntry with a malformed digest"
                }
                $size = Get-HermesJsonUnsigned $entry['size'] "the $HermesAgentEntry size in $what"
                $found.Add([pscustomobject]@{ Sha256 = $digest.ToLowerInvariant(); Size = $size })
            }
        }
    } finally {
        $document.Dispose()
    }
    if ($found.Count -ne 1) {
        throw "$what must list $HermesAgentEntry exactly once (found $($found.Count))"
    }
    return $found[0]
}

# The agent to run, from selection.json: the selected generation's
# payload agent, verified against its manifest entry.
function Find-HermesSelectedAgent([string]$PrefixPath) {
    $current = Read-HermesSelection $PrefixPath
    $paths = Get-HermesGenerationPaths -PrefixPath $PrefixPath -GenerationName "$($current.Version)-$($current.Sha256)" -WithManifest $true
    $expected = Read-HermesManifestAgent $paths.Manifest
    $length = [System.IO.FileInfo]::new($paths.Agent).Length
    if ([uint64]$length -ne $expected.Size) {
        throw "'$($paths.Agent)' does not match its manifest entry ($length bytes, the manifest says $($expected.Size)); nothing was removed"
    }
    $actual = Get-HermesFileSha256 $paths.Agent
    if ($actual -cne $expected.Sha256) {
        throw "'$($paths.Agent)' does not match its manifest entry (sha256 $actual, the manifest says $($expected.Sha256)); nothing was removed"
    }
    return [pscustomobject]@{ Path = $paths.Agent; Sha256 = $expected.Sha256 }
}

# The agent to run after an interrupted removal: the first payload agent
# listed in remove.json that is still on disk, verified against the digest
# the journal recorded. (The removal deletes selection.json first, so it
# cannot be relied on here.)
function Find-HermesJournalAgent([string]$PrefixPath) {
    $path = [System.IO.Path]::Combine($PrefixPath, $HermesJournalName)
    $what = "the removal journal '$path'"
    $candidates = [System.Collections.Generic.List[object]]::new()
    $document = Read-HermesJsonFile -Path $path -MaxBytes $HermesJournalMaxBytes
    try {
        $fields = Get-HermesJsonFields -Element $document.RootElement -Required @('schema', 'entries') -What $what
        $schema = Get-HermesJsonUnsigned $fields['schema'] "$what schema"
        if ($schema -ne 1) {
            throw "$what has schema $schema, expected 1"
        }
        $entries = $fields['entries']
        if ($entries.ValueKind -ne [System.Text.Json.JsonValueKind]::Array) {
            throw "$what entries is not an array"
        }
        foreach ($item in $entries.EnumerateArray()) {
            $entry = Get-HermesJsonFields -Element $item -Required @('path', 'sha256') -What "an entry of $what"
            $relative = Get-HermesJsonString $entry['path'] "a path in $what"
            $digest = Get-HermesJsonString $entry['sha256'] "a digest in $what"
            if (-not (Test-HermesLowerSha256 $digest)) {
                throw "$what lists '$relative' with a malformed digest"
            }
            foreach ($segment in $relative.Split('/')) {
                if ($segment.Length -eq 0 -or $segment -ceq '.' -or $segment -ceq '..' -or $segment -cmatch '[\\:]') {
                    throw "$what lists the path '$relative', which is not a prefix-relative path"
                }
            }
            if ($relative -cmatch '\Areleases/(?<version>[^/-]+)-(?<sha>[0-9a-f]{64})/payload/bin/hermes-agent\.exe\z' -and
                (Test-HermesStableVersion $Matches['version'])) {
                $candidates.Add([pscustomobject]@{ Generation = "$($Matches['version'])-$($Matches['sha'])"; Sha256 = $digest })
            }
        }
    } finally {
        $document.Dispose()
    }
    foreach ($candidate in $candidates) {
        $agent = [System.IO.Path]::Combine($PrefixPath, $HermesReleasesDir, $candidate.Generation, $HermesPayloadDir, 'bin', $HermesAgentFileName)
        if ($null -eq (Get-HermesAttributes $agent)) { continue }
        $paths = Get-HermesGenerationPaths -PrefixPath $PrefixPath -GenerationName $candidate.Generation -WithManifest $false
        $actual = Get-HermesFileSha256 $paths.Agent
        if ($actual -cne $candidate.Sha256) {
            throw "'$($paths.Agent)' does not match the digest $what recorded (sha256 $actual, recorded $($candidate.Sha256)); nothing more was removed"
        }
        return [pscustomobject]@{ Path = $paths.Agent; Sha256 = $candidate.Sha256 }
    }
    throw "$what lists no hermes-agent.exe that is still on disk to finish the uninstall with. Copy hermes-agent.exe out of a Hermes Agent RS release ZIP to a folder outside '$PrefixPath' and run it as: hermes-agent.exe uninstall --yes --prefix '$PrefixPath'"
}

# Copy the verified agent into the private directory and check the copy's
# digest again (the private copy is what runs).
function Copy-HermesVerifiedAgent([string]$Source, [string]$Sha256, [string]$Destination) {
    $in = [System.IO.FileStream]::new($Source, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::Read)
    try {
        $out = [System.IO.FileStream]::new($Destination, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        try {
            $null = Copy-HermesBoundedStream -Source $in -Destination $out -MaxBytes $HermesAgentMaxBytes -ExpectedLength $null -CancellationToken ([System.Threading.CancellationToken]::None) -What "'$Source'"
        } finally {
            $out.Dispose()
        }
    } finally {
        $in.Dispose()
    }
    $actual = Get-HermesFileSha256 $Destination
    if ($actual -cne $Sha256) {
        throw "'$Source' changed while it was being copied (sha256 $actual, expected $Sha256); nothing was removed"
    }
    Set-HermesAgentExecutable $Destination
}

# --- operations ------------------------------------------------------------------------------

function Invoke-HermesInstall([string]$PrefixPath, [string]$Bundle, [string]$Sha256, [string]$WorkDir) {
    if ($Bundle) {
        $remote = $false
        $expected = $Sha256.ToLowerInvariant()
        $archive = Copy-HermesLocalBundle -Bundle $Bundle -WorkDir $WorkDir -Target $HermesTarget
        $assetName = [System.IO.Path]::GetFileName($archive)
    } else {
        $remote = $true
        $sums = [System.IO.Path]::Combine($WorkDir, $HermesSumsName)
        try {
            Invoke-HermesDownload -Uri "$HermesReleaseBaseUrl/$HermesSumsName" -Destination $sums -MaxBytes $HermesSumsMaxBytes -TotalSeconds $HermesSumsMaxSeconds
        } catch {
            throw "could not download $HermesSumsName for the latest release: $(Get-HermesErrorMessage $_.Exception)"
        }
        $selected = Select-HermesSumLine -SumsPath $sums -Target $HermesTarget
        $expected = $selected.Sha256
        $assetName = $selected.Asset
        Write-HermesInfo "Downloading $assetName"
        $archive = [System.IO.Path]::Combine($WorkDir, $assetName)
        try {
            Invoke-HermesDownload -Uri "$HermesReleaseBaseUrl/$assetName" -Destination $archive -MaxBytes $HermesArchiveMaxBytes -TotalSeconds $HermesArchiveMaxSeconds
        } catch {
            throw "could not download $assetName`: $(Get-HermesErrorMessage $_.Exception). $HermesRerunAdvice"
        }
    }

    if ([System.IO.FileInfo]::new($archive).Length -eq 0) {
        throw "$assetName is empty"
    }
    $actual = Get-HermesFileSha256 $archive
    if ($actual -cne $expected) {
        if ($remote) {
            throw "SHA-256 mismatch for $assetName (expected $expected, got $actual). $HermesRerunAdvice"
        }
        throw "SHA-256 mismatch for -Bundle (expected $expected, got $actual). Nothing was installed."
    }

    $agent = [System.IO.Path]::Combine($WorkDir, $HermesAgentFileName)
    Expand-HermesAgent -Archive $archive -Destination $agent -AssetName $assetName
    $code = Invoke-HermesAgent -Path $agent -Arguments @('install', '--bundle', $archive, '--sha256', $expected, '--prefix', $PrefixPath)
    if ($code -ne 0) {
        Write-HermesError "hermes-agent install failed (exit $code)"
        return $code
    }

    $bin = [System.IO.Path]::Combine($PrefixPath, 'bin')
    Write-HermesInfo ''
    Write-HermesInfo 'Hermes Agent RS is installed.'
    Write-HermesInfo "Add this directory to your PATH: $bin"
    Write-HermesInfo "  for this PowerShell session: `$env:Path = '$($bin.Replace("'", "''"))' + [IO.Path]::PathSeparator + `$env:Path"
    Write-HermesInfo '  to keep it, add it under Settings > System > About > Advanced system settings > Environment Variables > Path (your user variables)'
    Write-HermesInfo 'Then run: hermes-agent setup'
    Write-HermesInfo 'Optional, after setup, to keep the gateway running for this user: hermes-agent gateway install'
    return 0
}

# Read-only: validate the managed prefix and return the verified agent
# to run (@{ Path; Sha256 }) — from the removal journal when an earlier
# uninstall was interrupted, else from the selection.
function Find-HermesUninstallAgent([string]$PrefixPath) {
    if ($null -eq (Get-HermesAttributes $PrefixPath)) {
        throw "no managed Hermes Agent installation found at '$PrefixPath'; nothing was removed"
    }
    Assert-HermesPlainItem -Path $PrefixPath -Kind Directory
    Assert-HermesOwner $PrefixPath
    $journal = [System.IO.Path]::Combine($PrefixPath, $HermesJournalName)
    if ($null -ne (Get-HermesAttributes $journal)) {
        Write-HermesInfo "Resuming the interrupted uninstall recorded in $journal"
        return (Find-HermesJournalAgent $PrefixPath)
    }
    return (Find-HermesSelectedAgent $PrefixPath)
}

# Run a private copy of the verified agent as `uninstall --yes --prefix`,
# so Windows can delete the original executables. When the agent stops
# part-way (a running Hermes Agent holds a file open) it keeps its
# journal, which this leaves in place for the rerun.
function Invoke-HermesUninstall([string]$PrefixPath, [object]$Source, [string]$WorkDir) {
    $agent = [System.IO.Path]::Combine($WorkDir, $HermesAgentFileName)
    Copy-HermesVerifiedAgent -Source $Source.Path -Sha256 $Source.Sha256 -Destination $agent
    $code = Invoke-HermesAgent -Path $agent -Arguments @('uninstall', '--yes', '--prefix', $PrefixPath)
    if ($code -eq 0) {
        return 0
    }
    $journal = [System.IO.Path]::Combine($PrefixPath, $HermesJournalName)
    if ($null -ne (Get-HermesAttributes $journal)) {
        $quoted = $PrefixPath.Replace("'", "''")
        Write-HermesError ("the uninstall stopped before it finished (exit $code), most likely because a Hermes Agent program is still running from '$PrefixPath' and Windows cannot delete a running program. " +
            "Its progress is kept in $journal. Please close every Hermes Agent window and process (Get-Process hermes-* lists them), " +
            "then rerun: pwsh -NoProfile -File install.ps1 -Uninstall -Prefix '$quoted'")
    } else {
        Write-HermesError "hermes-agent uninstall failed (exit $code)"
    }
    return $code
}

# --- main ------------------------------------------------------------------------------------

# Parse and validate arguments, run the operation, clean the private
# directory, and return the exit status (the agent's own on both
# operations; 1 for a refusal; 2 for a usage error).
function Invoke-HermesInstallScript {
    [CmdletBinding()]
    param(
        [string]$Prefix,
        [string]$Bundle,
        [string]$Sha256,
        [switch]$Uninstall,
        [switch]$Help
    )
    $bound = $PSBoundParameters
    $workDir = $null
    try {
        if ($Help) {
            Write-HermesUsage
            return 0
        }
        $bundleGiven = $bound.ContainsKey('Bundle')
        $shaGiven = $bound.ContainsKey('Sha256')
        if ($Uninstall -and ($bundleGiven -or $shaGiven)) {
            throw (New-HermesUsageError '-Uninstall does not take -Bundle or -Sha256')
        }
        if ($bundleGiven -ne $shaGiven) {
            throw (New-HermesUsageError '-Bundle and -Sha256 must be given together')
        }
        if ($bundleGiven) {
            if ([string]::IsNullOrEmpty($Bundle)) {
                throw (New-HermesUsageError '-Bundle needs a non-empty path')
            }
            if ($Sha256 -cnotmatch '\A[0-9A-Fa-f]{64}\z') {
                throw (New-HermesUsageError '-Sha256 must be 64 hexadecimal characters')
            }
        }
        $prefixPath = Resolve-HermesPrefix -Prefix $Prefix -Given $bound.ContainsKey('Prefix')

        Assert-HermesHost

        if ($Uninstall) {
            $source = Find-HermesUninstallAgent $prefixPath
            $workDir = New-HermesWorkDir
            return (Invoke-HermesUninstall -PrefixPath $prefixPath -Source $source -WorkDir $workDir)
        }

        $workDir = New-HermesWorkDir
        return (Invoke-HermesInstall -PrefixPath $prefixPath -Bundle $Bundle -Sha256 $Sha256 -WorkDir $workDir)
    } catch {
        if ($_.FullyQualifiedErrorId -like "$HermesUsageErrorId*") {
            Write-HermesError $_.Exception.Message
            Write-HermesError "run 'install.ps1 -Help' for usage"
            return $HermesExitUsage
        }
        Write-HermesError (Get-HermesErrorMessage $_.Exception)
        return $HermesExitFailure
    } finally {
        Remove-HermesWorkDir $workDir
    }
}

# Run unless dot-sourced (the offline tests dot-source this file to reach
# its functions). As a script file the status becomes the process exit
# code; as a script block it is left in $LASTEXITCODE, so the caller's
# session is never closed.
if ($MyInvocation.InvocationName -ne '.') {
    $hermesExitCode = Invoke-HermesInstallScript @PSBoundParameters
    if ($PSCommandPath) {
        exit $hermesExitCode
    }
    $global:LASTEXITCODE = $hermesExitCode
}
