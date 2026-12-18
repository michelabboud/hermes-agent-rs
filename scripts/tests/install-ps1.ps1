#Requires -Version 7.4
<#
Offline tests for scripts/install.ps1 (plan task I17a).

What runs:
  1. A syntax gate: both this file and install.ps1 must parse with no
     errors ([System.Management.Automation.Language.Parser]::ParseFile).
  2. The real host guard, which must refuse anything that is not x64
     Windows (asserted only on non-Windows hosts).
  3. Offline fixtures against the dot-sourced script. No case touches
     the network: the download seam (Invoke-HermesDownload) is replaced
     by one that serves fixture files through the script's own bounded
     stream copy, and the host guard is replaced by a no-op so the
     Windows-only flow runs here too.

The release archive is a disposable ZIP whose bin/hermes-agent.exe is a
sentinel. On Unix hosts the sentinel is a real executable shell script
that the script's own `& $exe` line runs; it records $0, its SHA-256,
its argv and (for install) the SHA-256 of the bundle it was handed. On
Windows a shell script cannot run as an .exe, so the agent invocation
seam (Invoke-HermesAgent) is replaced by a recorder writing the same
record; everything up to the invocation is the real code. "Never
executed" is asserted as "record absent".

Every temporary path contains spaces, including the system temp root
the script creates its private directory under, so quoting defects fail
loudly here.

Usage: pwsh -NoProfile -File scripts/tests/install-ps1.ps1
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ScriptUnderTest = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..' 'install.ps1'))
$TestFile = $PSCommandPath

$Version = '1.2.3'
$Target = 'x86_64-pc-windows-msvc'
$Asset = "hermes-agent-rs-$Version-$Target.zip"
$Latest = 'https://github.com/michelabboud/hermes-agent-rs/releases/latest/download'

$script:Passed = 0
$script:Failed = 0
$script:Skipped = 0

function Write-Result([string]$Status, [string]$Name, [string]$Detail = '') {
    if ($Detail) {
        [Console]::Out.WriteLine("$Status  $Name  ($Detail)")
    } else {
        [Console]::Out.WriteLine("$Status  $Name")
    }
}

function Invoke-Case([string]$Name, [scriptblock]$Body) {
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        & $Body
        $script:Passed++
        Write-Result 'PASS' $Name "$($clock.ElapsedMilliseconds) ms"
    } catch {
        $script:Failed++
        Write-Result 'FAIL' $Name $_.Exception.Message
    }
}

function Assert-True([bool]$Condition, [string]$Message) {
    if (-not $Condition) { throw "assertion failed: $Message" }
}

function Assert-Equal($Expected, $Actual, [string]$Message) {
    if ($Expected -cne $Actual) {
        throw "assertion failed: $Message (expected '$Expected', got '$Actual')"
    }
}

function Exit-WithSummary {
    [Console]::Out.WriteLine('')
    [Console]::Out.WriteLine("install-ps1 tests: $($script:Passed) passed, $($script:Failed) failed, $($script:Skipped) skipped")
    if ($script:Failed -gt 0) { exit 1 }
    exit 0
}

# --- 1. syntax gate --------------------------------------------------------------

foreach ($file in @($TestFile, $ScriptUnderTest)) {
    $label = "parses: $([System.IO.Path]::GetFileName($file))"
    Invoke-Case $label {
        Assert-True (Test-Path -LiteralPath $file -PathType Leaf) "$file exists"
        $tokens = $null
        $errors = $null
        [void][System.Management.Automation.Language.Parser]::ParseFile($file, [ref]$tokens, [ref]$errors)
        $messages = @($errors | ForEach-Object { "line $($_.Extent.StartLineNumber): $($_.Message)" })
        Assert-True ($messages.Count -eq 0) ("parse errors: " + ($messages -join '; '))
    }
}
if ($script:Failed -gt 0) {
    # Nothing below can run without a parseable script.
    Exit-WithSummary
}

# The script run as a file: top-level dispatch and the process exit code.
# A usage error is reported before the host guard, so this holds on any
# host and touches nothing.
Invoke-Case 'run as a file: usage error exits 2, -Help exits 0' {
    $pwsh = (Get-Process -Id $PID).Path
    $null = & $pwsh -NoProfile -NonInteractive -File $ScriptUnderTest -Sha256 ('ab' * 32) 2>&1
    Assert-Equal 2 $LASTEXITCODE '-Sha256 without -Bundle'
    $help = & $pwsh -NoProfile -NonInteractive -File $ScriptUnderTest -Help 2>&1
    Assert-Equal 0 $LASTEXITCODE '-Help'
    Assert-True ((@($help) -join "`n").Contains('-Uninstall')) 'help text printed'
}

# --- fixture root ------------------------------------------------------------------

$Root = Join-Path ([System.IO.Path]::GetTempPath()) ("install ps1 tests " + [Convert]::ToHexString([System.Security.Cryptography.RandomNumberGenerator]::GetBytes(6)).ToLowerInvariant())
$null = New-Item -ItemType Directory -Path $Root
$TempRoot = Join-Path $Root 'system temp with spaces'
$null = New-Item -ItemType Directory -Path $TempRoot
$Serve = Join-Path $Root 'served files'
$null = New-Item -ItemType Directory -Path $Serve
$Record = Join-Path $Root 'sentinel record.txt'

$savedEnv = @{}
foreach ($name in @('TMPDIR', 'TMP', 'TEMP', 'FIXTURE_RECORD', 'FIXTURE_EXIT', 'FIXTURE_TOUCH', 'LOCALAPPDATA')) {
    $savedEnv[$name] = [Environment]::GetEnvironmentVariable($name)
}
# The script's private directory goes under the system temp root; point
# that root at a path with spaces for every case.
$env:TMPDIR = $TempRoot
$env:TMP = $TempRoot
$env:TEMP = $TempRoot
$env:FIXTURE_RECORD = $Record

function Restore-Environment {
    foreach ($name in $savedEnv.Keys) {
        [Environment]::SetEnvironmentVariable($name, $savedEnv[$name])
    }
}

# --- helpers ---------------------------------------------------------------------

function Get-Sha256Hex([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-BytesSha256Hex([byte[]]$Bytes) {
    [Convert]::ToHexString([System.Security.Cryptography.SHA256]::HashData($Bytes)).ToLowerInvariant()
}

# Sentinel bytes. On Unix a runnable shell script; on Windows opaque
# bytes the recorder identifies by digest.
$SentinelText = @'
#!/bin/sh
# install-ps1 test sentinel: records how it was run.
rec=${FIXTURE_RECORD:?}
{
    printf 'self=%s\n' "$0"
    printf 'self_sha=%s\n' "$(sha256sum <"$0" | cut -d' ' -f1)"
    for a in "$@"; do printf 'arg=%s\n' "$a"; done
    if [ "${1:-}" = install ]; then
        printf 'bundle_sha=%s\n' "$(sha256sum <"$3" | cut -d' ' -f1)"
    fi
} >"$rec"
if [ -n "${FIXTURE_TOUCH:-}" ]; then
    printf '%s' '{"schema":1,"entries":[]}' >"$FIXTURE_TOUCH"
fi
exit "${FIXTURE_EXIT:-0}"
'@
$SentinelBytes = [System.Text.Encoding]::UTF8.GetBytes($SentinelText.Replace("`r`n", "`n"))
$SentinelSha = Get-BytesSha256Hex $SentinelBytes

# record -> @{ self; self_sha; args = @(); bundle_sha }
function Read-Record {
    if (-not (Test-Path -LiteralPath $Record)) { return $null }
    $parsed = @{ self = $null; self_sha = $null; args = [System.Collections.Generic.List[string]]::new(); bundle_sha = $null }
    foreach ($line in [System.IO.File]::ReadAllLines($Record)) {
        $key, $value = $line -split '=', 2
        if ($key -ceq 'arg') { $parsed.args.Add($value) } else { $parsed[$key] = $value }
    }
    return $parsed
}

function Reset-Record {
    if (Test-Path -LiteralPath $Record) { Remove-Item -LiteralPath $Record }
    $env:FIXTURE_EXIT = $null
    $env:FIXTURE_TOUCH = $null
}

# Build a ZIP at $Path from an ordered list of @{ Name; Bytes }.
function New-Zip([string]$Path, [object[]]$Entries) {
    $stream = [System.IO.File]::Open($Path, [System.IO.FileMode]::CreateNew)
    try {
        $zip = [System.IO.Compression.ZipArchive]::new($stream, [System.IO.Compression.ZipArchiveMode]::Create)
        try {
            foreach ($entry in $Entries) {
                $item = $zip.CreateEntry($entry.Name)
                $out = $item.Open()
                try { $out.Write([byte[]]$entry.Bytes, 0, $entry.Bytes.Length) } finally { $out.Dispose() }
            }
        } finally { $zip.Dispose() }
    } finally { $stream.Dispose() }
}

function New-ReleaseZip([string]$Path, [byte[]]$Agent = $SentinelBytes) {
    New-Zip $Path @(
        @{ Name = 'bin/hermes-agent.exe'; Bytes = $Agent },
        @{ Name = 'bin/hermes-gateway.exe'; Bytes = [System.Text.Encoding]::UTF8.GetBytes('gateway') },
        @{ Name = 'share/release.json'; Bytes = [System.Text.Encoding]::UTF8.GetBytes("{`"schema`":1,`"version`":`"$Version`",`"target`":`"$Target`"}") }
    )
}

function Set-ServedFiles([hashtable]$Files) {
    Get-ChildItem -LiteralPath $Serve -Force | Remove-Item -Force
    foreach ($name in $Files.Keys) {
        $source = $Files[$name]
        if ($source -is [byte[]]) {
            [System.IO.File]::WriteAllBytes((Join-Path $Serve $name), $source)
        } else {
            Copy-Item -LiteralPath $source -Destination (Join-Path $Serve $name)
        }
    }
}

function Set-Sums([string[]]$Lines) {
    [System.IO.File]::WriteAllText((Join-Path $Serve 'SHA256SUMS'), (($Lines -join "`n") + "`n"))
}

# --- load the script and replace its seams -----------------------------------------

. $ScriptUnderTest

# Keep the real guard for its own test.
$RealHostGuard = ${function:Assert-HermesHost}
function Assert-HermesHost { }

$script:Messages = [System.Collections.Generic.List[string]]::new()
function Write-HermesError([string]$Message) { $script:Messages.Add("error: $Message") }
function Write-HermesInfo([string]$Message) { $script:Messages.Add($Message) }

$script:Requested = [System.Collections.Generic.List[string]]::new()
$script:ServeContentLength = $null
# Serves $Serve/<basename> through the script's real bounded copy; a
# missing file is a 404. No network is ever opened.
function Invoke-HermesDownload([string]$Uri, [string]$Destination, [long]$MaxBytes, [int]$TotalSeconds) {
    $script:Requested.Add($Uri)
    if (-not $Uri.StartsWith("$Latest/", [StringComparison]::Ordinal)) {
        throw "test download seam: unexpected URL $Uri"
    }
    $name = $Uri.Substring($Latest.Length + 1)
    $source = Join-Path $Serve $name
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "download of $Uri failed: HTTP 404"
    }
    $length = if ($null -ne $script:ServeContentLength) { $script:ServeContentLength } else { (Get-Item -LiteralPath $source).Length }
    $in = [System.IO.File]::OpenRead($source)
    try {
        $out = [System.IO.FileStream]::new($Destination, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        try {
            $null = Copy-HermesBoundedStream -Source $in -Destination $out -MaxBytes $MaxBytes -ExpectedLength $length -CancellationToken ([System.Threading.CancellationToken]::None) -What $Uri
        } finally { $out.Dispose() }
    } finally { $in.Dispose() }
}

if ($IsWindows) {
    # A shell script cannot run as an .exe on Windows: record instead.
    function Invoke-HermesAgent([string]$Path, [string[]]$Arguments) {
        $lines = [System.Collections.Generic.List[string]]::new()
        $lines.Add("self=$Path")
        $lines.Add("self_sha=$(Get-Sha256Hex $Path)")
        foreach ($a in $Arguments) { $lines.Add("arg=$a") }
        if ($Arguments.Count -ge 3 -and $Arguments[0] -ceq 'install') {
            $lines.Add("bundle_sha=$(Get-Sha256Hex $Arguments[2])")
        }
        [System.IO.File]::WriteAllLines($env:FIXTURE_RECORD, $lines)
        if ($env:FIXTURE_TOUCH) { [System.IO.File]::WriteAllText($env:FIXTURE_TOUCH, '{"schema":1,"entries":[]}') }
        if ($env:FIXTURE_EXIT) { return [int]$env:FIXTURE_EXIT }
        return 0
    }
}

function Reset-Run {
    Reset-Record
    $script:Messages.Clear()
    $script:Requested.Clear()
    $script:ServeContentLength = $null
}

function Get-MessageText { $script:Messages -join "`n" }

function Assert-NotExecuted([string]$Why) {
    Assert-True (-not (Test-Path -LiteralPath $Record)) "sentinel must never run: $Why"
}

function Assert-TempClean {
    $left = @(Get-ChildItem -LiteralPath $TempRoot -Force)
    Assert-True ($left.Count -eq 0) ("script temp directories left behind: " + (($left | ForEach-Object Name) -join ', '))
}

# The private directory the agent saw its argument in: <temp root>/hermes-agent-rs-install-<32 hex>.
$TempDirPattern = '^' + [regex]::Escape($TempRoot) + '[\\/]hermes-agent-rs-install-[0-9a-f]{32}$'

$Prefix = Join-Path $Root 'my prefix with spaces'

try {

# --- 2. host guard ---------------------------------------------------------------

if (-not $IsWindows) {
    Invoke-Case 'host guard refuses a non-Windows host' {
        $refused = $false
        try { & $RealHostGuard } catch {
            $refused = $true
            Assert-True ($_.Exception.Message -like '*x64 Windows*') "message names x64 Windows: $($_.Exception.Message)"
        }
        Assert-True $refused 'guard threw'
    }
} else {
    $script:Skipped++
    Write-Result 'SKIP' 'host guard refuses a non-Windows host' 'running on Windows'
}

# --- 3. install: local bundle ------------------------------------------------------

$BundleDir = Join-Path $Root 'bundle dir'
$null = New-Item -ItemType Directory -Path $BundleDir
$GoodZip = Join-Path $BundleDir $Asset
New-ReleaseZip $GoodZip
$GoodSha = Get-Sha256Hex $GoodZip

Invoke-Case 'local bundle with the right digest runs the sentinel with exact install args' {
    Reset-Run
    $code = Invoke-HermesInstallScript -Bundle $GoodZip -Sha256 $GoodSha.ToUpperInvariant() -Prefix $Prefix
    Assert-Equal 0 $code 'exit code'
    $rec = Read-Record
    Assert-True ($null -ne $rec) 'sentinel ran'
    Assert-Equal $SentinelSha $rec.self_sha 'the executed program is the verified entry'
    Assert-Equal 7 $rec.args.Count 'argument count'
    Assert-Equal 'install' $rec.args[0] 'arg 0'
    Assert-Equal '--bundle' $rec.args[1] 'arg 1'
    Assert-Equal '--sha256' $rec.args[3] 'arg 3'
    Assert-Equal $GoodSha $rec.args[4] 'arg 4 is the lowercase digest'
    Assert-Equal '--prefix' $rec.args[5] 'arg 5'
    Assert-Equal $Prefix $rec.args[6] 'arg 6 is the prefix, spaces intact'
    $bundleDir = [System.IO.Path]::GetDirectoryName($rec.args[2])
    Assert-True ($bundleDir -match $TempDirPattern) "bundle is a private copy under the temp root: $($rec.args[2])"
    Assert-Equal $Asset ([System.IO.Path]::GetFileName($rec.args[2])) 'bundle keeps its release name'
    Assert-Equal $GoodSha $rec.bundle_sha 'the agent received the verified bytes'
    Assert-Equal $bundleDir ([System.IO.Path]::GetDirectoryName($rec.self)) 'the agent ran from the same private directory'
    Assert-TempClean
    $text = Get-MessageText
    Assert-True ($text.Contains([System.IO.Path]::Combine($Prefix, 'bin'))) 'PATH instruction names <prefix>/bin'
    Assert-True ($text.Contains('hermes-agent setup')) 'setup instruction printed'
}

Invoke-Case 'local bundle with a wrong digest never runs the sentinel' {
    Reset-Run
    $wrong = 'ab' * 32
    $code = Invoke-HermesInstallScript -Bundle $GoodZip -Sha256 $wrong -Prefix $Prefix
    Assert-Equal 1 $code 'exit code'
    Assert-NotExecuted 'wrong digest'
    Assert-True ((Get-MessageText).Contains('SHA-256 mismatch')) "mismatch reported: $(Get-MessageText)"
    Assert-TempClean
}

Invoke-Case 'agent exit status is preserved' {
    Reset-Run
    $env:FIXTURE_EXIT = '7'
    $code = Invoke-HermesInstallScript -Bundle $GoodZip -Sha256 $GoodSha -Prefix $Prefix
    Assert-Equal 7 $code 'exit code passes through'
    Assert-True ($null -ne (Read-Record)) 'sentinel ran'
    Assert-True (-not (Get-MessageText).Contains('is installed')) 'no success text after a failure'
    Assert-TempClean
}

Invoke-Case 'archive without bin/hermes-agent.exe is refused' {
    Reset-Run
    $zip = Join-Path $BundleDir 'no-agent.zip'
    New-Zip $zip @(@{ Name = 'bin/other.exe'; Bytes = $SentinelBytes })
    $code = Invoke-HermesInstallScript -Bundle $zip -Sha256 (Get-Sha256Hex $zip) -Prefix $Prefix
    Assert-Equal 1 $code 'exit code'
    Assert-NotExecuted 'missing entry'
    Assert-True ((Get-MessageText).Contains('exactly one bin/hermes-agent.exe')) (Get-MessageText)
    Assert-TempClean
}

Invoke-Case 'archive with a duplicate bin/hermes-agent.exe is refused' {
    Reset-Run
    $zip = Join-Path $BundleDir 'dup-agent.zip'
    New-Zip $zip @(
        @{ Name = 'bin/hermes-agent.exe'; Bytes = $SentinelBytes },
        @{ Name = 'bin/hermes-agent.exe'; Bytes = $SentinelBytes }
    )
    $code = Invoke-HermesInstallScript -Bundle $zip -Sha256 (Get-Sha256Hex $zip) -Prefix $Prefix
    Assert-Equal 1 $code 'exit code'
    Assert-NotExecuted 'duplicate entry'
    Assert-TempClean
}

Invoke-Case 'archive with an empty bin/hermes-agent.exe is refused' {
    Reset-Run
    $zip = Join-Path $BundleDir 'empty-agent.zip'
    New-Zip $zip @(@{ Name = 'bin/hermes-agent.exe'; Bytes = [byte[]]::new(0) })
    $code = Invoke-HermesInstallScript -Bundle $zip -Sha256 (Get-Sha256Hex $zip) -Prefix $Prefix
    Assert-Equal 1 $code 'exit code'
    Assert-NotExecuted 'empty entry'
    Assert-TempClean
}

Invoke-Case 'release-named bundle for another target is refused' {
    Reset-Run
    $zip = Join-Path $BundleDir "hermes-agent-rs-$Version-x86_64-unknown-linux-gnu.zip"
    New-ReleaseZip $zip
    $code = Invoke-HermesInstallScript -Bundle $zip -Sha256 (Get-Sha256Hex $zip) -Prefix $Prefix
    Assert-Equal 1 $code 'exit code'
    Assert-NotExecuted 'wrong target'
}

Invoke-Case 'usage: -Bundle without -Sha256, -Uninstall with -Bundle, relative prefix, bad digest' {
    Reset-Run
    Assert-Equal 2 (Invoke-HermesInstallScript -Bundle $GoodZip) '-Bundle alone'
    Assert-Equal 2 (Invoke-HermesInstallScript -Sha256 $GoodSha) '-Sha256 alone'
    Assert-Equal 2 (Invoke-HermesInstallScript -Uninstall -Bundle $GoodZip -Sha256 $GoodSha -Prefix $Prefix) '-Uninstall with -Bundle'
    Assert-Equal 2 (Invoke-HermesInstallScript -Bundle $GoodZip -Sha256 $GoodSha -Prefix 'relative prefix') 'relative prefix'
    Assert-Equal 2 (Invoke-HermesInstallScript -Bundle $GoodZip -Sha256 'xyz' -Prefix $Prefix) 'malformed digest'
    $dotted = [System.IO.Path]::Combine($Root, 'a', '..', 'b')
    Assert-Equal 2 (Invoke-HermesInstallScript -Bundle $GoodZip -Sha256 $GoodSha -Prefix $dotted) 'prefix with ..'
    Assert-NotExecuted 'usage errors'
    Assert-TempClean
}

Invoke-Case 'default prefix is %LOCALAPPDATA%\HermesAgentRs' {
    $env:LOCALAPPDATA = Join-Path $Root 'local app data'
    try {
        Assert-Equal (Join-Path $env:LOCALAPPDATA 'HermesAgentRs') (Resolve-HermesPrefix -Prefix '' -Given $false) 'default prefix'
        $env:LOCALAPPDATA = 'relative'
        $refused = $false
        try { $null = Resolve-HermesPrefix -Prefix '' -Given $false } catch { $refused = $true }
        Assert-True $refused 'a relative LOCALAPPDATA is refused'
    } finally { $env:LOCALAPPDATA = $savedEnv['LOCALAPPDATA'] }
}

# --- 4. install: remote (SHA256SUMS protocol) ------------------------------------------

Invoke-Case 'remote: one matching sum line, digest equal -> sentinel runs; exact URLs' {
    Reset-Run
    Set-ServedFiles @{ $Asset = $GoodZip }
    Set-Sums @(
        "$('11' * 32)  hermes-agent-rs-$Version-x86_64-unknown-linux-gnu.zip",
        "$GoodSha  $Asset",
        "$('22' * 32)  hermes-agent-rs-$Version-aarch64-apple-darwin.zip"
    )
    $code = Invoke-HermesInstallScript -Prefix $Prefix
    Assert-Equal 0 $code 'exit code'
    Assert-Equal 2 $script:Requested.Count 'two downloads'
    Assert-Equal "$Latest/SHA256SUMS" $script:Requested[0] 'sums URL'
    Assert-Equal "$Latest/$Asset" $script:Requested[1] 'asset URL'
    $rec = Read-Record
    Assert-True ($null -ne $rec) 'sentinel ran'
    Assert-Equal $GoodSha $rec.args[4] 'digest argument'
    Assert-Equal $GoodSha $rec.bundle_sha 'verified bytes handed over'
    Assert-TempClean
}

Invoke-Case 'remote: archive bytes differ from SHA256SUMS -> sentinel never runs' {
    Reset-Run
    Set-ServedFiles @{ $Asset = $GoodZip }
    Set-Sums @("$('cd' * 32)  $Asset")
    $code = Invoke-HermesInstallScript -Prefix $Prefix
    Assert-Equal 1 $code 'exit code'
    Assert-NotExecuted 'remote digest mismatch'
    Assert-True ((Get-MessageText).Contains('rerun')) 'rerun advice'
    Assert-TempClean
}

Invoke-Case 'remote: no matching sum line -> refused before any archive download' {
    Reset-Run
    Set-ServedFiles @{ $Asset = $GoodZip }
    Set-Sums @("$GoodSha  hermes-agent-rs-$Version-x86_64-unknown-linux-gnu.zip")
    Assert-Equal 1 (Invoke-HermesInstallScript -Prefix $Prefix) 'exit code'
    Assert-Equal 1 $script:Requested.Count 'only SHA256SUMS fetched'
    Assert-NotExecuted 'missing sum'
}

Invoke-Case 'remote: duplicate matching sum lines -> refused' {
    Reset-Run
    Set-ServedFiles @{ $Asset = $GoodZip }
    Set-Sums @("$GoodSha  $Asset", "$GoodSha  hermes-agent-rs-9.9.9-$Target.zip")
    Assert-Equal 1 (Invoke-HermesInstallScript -Prefix $Prefix) 'exit code'
    Assert-Equal 1 $script:Requested.Count 'only SHA256SUMS fetched'
    Assert-NotExecuted 'duplicate sum'
}

Invoke-Case 'remote: prerelease version or uppercase digest in SHA256SUMS -> refused' {
    Reset-Run
    Set-ServedFiles @{ $Asset = $GoodZip }
    Set-Sums @("$GoodSha  hermes-agent-rs-1.2.3-rc.1-$Target.zip")
    Assert-Equal 1 (Invoke-HermesInstallScript -Prefix $Prefix) 'prerelease'
    Reset-Run
    Set-Sums @("$($GoodSha.ToUpperInvariant())  $Asset")
    Assert-Equal 1 (Invoke-HermesInstallScript -Prefix $Prefix) 'uppercase digest'
    Reset-Run
    Set-Sums @("$GoodSha  hermes-agent-rs-01.2.3-$Target.zip")
    Assert-Equal 1 (Invoke-HermesInstallScript -Prefix $Prefix) 'leading zero'
    Assert-NotExecuted 'bad sum line'
}

Invoke-Case 'remote: missing archive (404) -> refused with rerun advice' {
    Reset-Run
    Set-ServedFiles @{}
    Set-Sums @("$GoodSha  $Asset")
    Assert-Equal 1 (Invoke-HermesInstallScript -Prefix $Prefix) 'exit code'
    Assert-True ((Get-MessageText).Contains('rerun')) 'rerun advice'
    Assert-NotExecuted '404'
    Assert-TempClean
}

Invoke-Case 'remote: body shorter than Content-Length -> refused' {
    Reset-Run
    Set-ServedFiles @{ $Asset = $GoodZip }
    Set-Sums @("$GoodSha  $Asset")
    $script:ServeContentLength = (Get-Item -LiteralPath $GoodZip).Length + 10
    Assert-Equal 1 (Invoke-HermesInstallScript -Prefix $Prefix) 'exit code'
    Assert-NotExecuted 'length mismatch'
    Assert-TempClean
}

# --- 5. download primitives --------------------------------------------------------------

Invoke-Case 'bounded copy refuses a body over its cap' {
    $in = [System.IO.MemoryStream]::new([byte[]]::new(100))
    $out = [System.IO.MemoryStream]::new()
    $refused = $false
    try {
        $null = Copy-HermesBoundedStream -Source $in -Destination $out -MaxBytes 99 -ExpectedLength $null -CancellationToken ([System.Threading.CancellationToken]::None) -What 'fixture'
    } catch { $refused = $_.Exception.Message -like '*limit*' }
    Assert-True $refused 'over-cap body refused'
    Assert-True ($out.Length -le 99) 'never wrote past the cap'
}

Invoke-Case 'bounded copy honours cancellation (the total time limit)' {
    $in = [System.IO.MemoryStream]::new([byte[]]::new(10))
    $out = [System.IO.MemoryStream]::new()
    $cts = [System.Threading.CancellationTokenSource]::new()
    $cts.Cancel()
    $refused = $false
    try {
        $null = Copy-HermesBoundedStream -Source $in -Destination $out -MaxBytes 100 -ExpectedLength $null -CancellationToken $cts.Token -What 'fixture'
    } catch { $refused = $_.Exception.Message -like '*timed out*' }
    Assert-True $refused 'cancelled copy reports a timeout'
}

Invoke-Case 'redirects are followed only to https' {
    $base = [Uri]'https://github.com/a/b'
    Assert-Equal 'https://objects.example/x' (Resolve-HermesRedirect -Current $base -Location ([Uri]'https://objects.example/x')).AbsoluteUri 'absolute https'
    Assert-Equal 'https://github.com/c' (Resolve-HermesRedirect -Current $base -Location ([Uri]::new('/c', [UriKind]::Relative))).AbsoluteUri 'relative'
    $refused = $false
    try { $null = Resolve-HermesRedirect -Current $base -Location ([Uri]'http://objects.example/x') } catch { $refused = $true }
    Assert-True $refused 'http redirect refused'
}

# --- 6. uninstall ------------------------------------------------------------------------

$GenSha = 'e3' * 32

function New-PrefixFixture {
    param(
        [string]$At,
        [string]$SelectionJson = $null,
        [byte[]]$Agent = $SentinelBytes,
        [string]$ManifestSha = $null
    )
    if (Test-Path -LiteralPath $At) { Remove-Item -LiteralPath $At -Recurse -Force }
    $gen = Join-Path $At 'releases' "$Version-$GenSha"
    $bin = Join-Path $gen 'payload' 'bin'
    $share = Join-Path $gen 'payload' 'share'
    $null = New-Item -ItemType Directory -Path $bin
    $null = New-Item -ItemType Directory -Path $share
    [System.IO.File]::WriteAllText((Join-Path $At 'owner.json'), '{"schema":1,"owner":"hermes-agent-rs"}')
    if (-not $SelectionJson) {
        $SelectionJson = "{`"schema`":1,`"current`":{`"version`":`"$Version`",`"sha256`":`"$GenSha`"},`"previous`":null}"
    }
    [System.IO.File]::WriteAllText((Join-Path $At 'selection.json'), $SelectionJson)
    [System.IO.File]::WriteAllBytes((Join-Path $bin 'hermes-agent.exe'), $Agent)
    if (-not $ManifestSha) { $ManifestSha = Get-BytesSha256Hex $Agent }
    $manifest = @"
{
  "schema_version": 1,
  "files": [
    { "path": "bin/hermes-agent.exe", "sha256": "$ManifestSha", "size": $($Agent.Length), "executable": false },
    { "path": "bin/hermes-gateway.exe", "sha256": "$('00' * 32)", "size": 7, "executable": false }
  ]
}
"@
    [System.IO.File]::WriteAllText((Join-Path $share 'manifest.json'), $manifest)
    if (-not $IsWindows) {
        # What the managed stage leaves on Unix: an executable payload.
        [System.IO.File]::SetUnixFileMode((Join-Path $bin 'hermes-agent.exe'), [System.IO.UnixFileMode]'UserRead, UserWrite, UserExecute')
    }
}

Invoke-Case 'uninstall under a prefix with spaces runs a temp copy with exact args' {
    Reset-Run
    New-PrefixFixture -At $Prefix
    $code = Invoke-HermesInstallScript -Uninstall -Prefix $Prefix
    Assert-Equal 0 $code 'exit code'
    $rec = Read-Record
    Assert-True ($null -ne $rec) 'temp agent ran'
    Assert-Equal $SentinelSha $rec.self_sha 'the verified payload agent ran'
    Assert-Equal 4 $rec.args.Count 'argument count'
    Assert-Equal 'uninstall' $rec.args[0] 'arg 0'
    Assert-Equal '--yes' $rec.args[1] 'arg 1'
    Assert-Equal '--prefix' $rec.args[2] 'arg 2'
    Assert-Equal $Prefix $rec.args[3] 'arg 3 is the prefix, spaces intact'
    Assert-True ([System.IO.Path]::GetDirectoryName($rec.self) -match $TempDirPattern) "ran from the private temp directory, not the prefix: $($rec.self)"
    Assert-TempClean
}

Invoke-Case 'uninstall: generation path traversal in selection.json is refused' {
    $escapes = @(
        "{`"schema`":1,`"current`":{`"version`":`"../../../outside`",`"sha256`":`"$GenSha`"},`"previous`":null}",
        "{`"schema`":1,`"current`":{`"version`":`"$Version`",`"sha256`":`"../../$('a' * 58)`"},`"previous`":null}",
        "{`"schema`":1,`"current`":{`"version`":`"1.2.3\\..\\..`",`"sha256`":`"$GenSha`"},`"previous`":null}",
        "{`"schema`":1,`"current`":{`"version`":`"$Version`",`"sha256`":`"$($GenSha.ToUpperInvariant())`"},`"previous`":null}",
        "{`"schema`":1,`"current`":{`"version`":`"$Version`",`"sha256`":`"$GenSha`",`"path`":`"..`"},`"previous`":null}",
        "{`"schema`":2,`"current`":{`"version`":`"$Version`",`"sha256`":`"$GenSha`"},`"previous`":null}",
        "{`"schema`":1,`"current`":{`"version`":`"$Version`",`"sha256`":`"$GenSha`"},`"previous`":{`"version`":`"$Version`",`"sha256`":`"$GenSha`"}}"
    )
    foreach ($json in $escapes) {
        Reset-Run
        New-PrefixFixture -At $Prefix -SelectionJson $json
        $code = Invoke-HermesInstallScript -Uninstall -Prefix $Prefix
        Assert-Equal 1 $code "exit code for $json"
        Assert-NotExecuted "selection $json"
        Assert-True ((Get-MessageText).Contains('selection.json')) "refusal names selection.json: $(Get-MessageText)"
    }
    Assert-TempClean
}

Invoke-Case 'uninstall: payload agent that does not match its manifest is refused' {
    Reset-Run
    New-PrefixFixture -At $Prefix -ManifestSha ('9f' * 32)
    Assert-Equal 1 (Invoke-HermesInstallScript -Uninstall -Prefix $Prefix) 'exit code'
    Assert-NotExecuted 'manifest mismatch'
    Assert-True ((Get-MessageText).Contains('manifest')) (Get-MessageText)
    Assert-TempClean
}

Invoke-Case 'uninstall: wrong owner marker is refused' {
    Reset-Run
    New-PrefixFixture -At $Prefix
    [System.IO.File]::WriteAllText((Join-Path $Prefix 'owner.json'), '{"schema":1,"owner":"someone-else"}')
    Assert-Equal 1 (Invoke-HermesInstallScript -Uninstall -Prefix $Prefix) 'exit code'
    Assert-NotExecuted 'foreign owner'
}

if (-not $IsWindows) {
    Invoke-Case 'uninstall: a link in the generation chain is refused' {
        Reset-Run
        $elsewhere = Join-Path $Root 'elsewhere prefix'
        New-PrefixFixture -At $elsewhere
        New-PrefixFixture -At $Prefix
        Remove-Item -LiteralPath (Join-Path $Prefix 'releases') -Recurse -Force
        $null = New-Item -ItemType SymbolicLink -Path (Join-Path $Prefix 'releases') -Target (Join-Path $elsewhere 'releases')
        Assert-Equal 1 (Invoke-HermesInstallScript -Uninstall -Prefix $Prefix) 'exit code'
        Assert-NotExecuted 'linked releases directory'
        Assert-True ((Get-MessageText).Contains('reparse point')) (Get-MessageText)
        Assert-TempClean
    }
} else {
    $script:Skipped++
    Write-Result 'SKIP' 'uninstall: a link in the generation chain is refused' 'creating links needs Developer Mode or elevation on Windows'
}

Invoke-Case 'uninstall: agent reports a file in use -> journal kept, close-and-rerun advice, temp cleaned' {
    Reset-Run
    New-PrefixFixture -At $Prefix
    $journal = Join-Path $Prefix 'remove.json'
    $env:FIXTURE_EXIT = '1'
    $env:FIXTURE_TOUCH = $journal
    $code = Invoke-HermesInstallScript -Uninstall -Prefix $Prefix
    Assert-Equal 1 $code 'agent exit code preserved'
    Assert-True (Test-Path -LiteralPath $journal) 'retry journal left in place'
    $text = Get-MessageText
    Assert-True ($text.Contains('close')) "close-the-process advice: $text"
    Assert-True ($text.Contains('-Uninstall')) "rerun command: $text"
    Assert-TempClean
}

Invoke-Case 'uninstall rerun after an interrupted removal resumes from the journal' {
    Reset-Run
    New-PrefixFixture -At $Prefix
    # The agent deletes selection.json first; a rerun must not need it.
    Remove-Item -LiteralPath (Join-Path $Prefix 'selection.json')
    $agentRel = "releases/$Version-$GenSha/payload/bin/hermes-agent.exe"
    $journal = "{`"schema`":1,`"entries`":[{`"path`":`"selection.json`",`"sha256`":`"$('aa' * 32)`"},{`"path`":`"$agentRel`",`"sha256`":`"$SentinelSha`"}]}"
    [System.IO.File]::WriteAllText((Join-Path $Prefix 'remove.json'), $journal)
    $code = Invoke-HermesInstallScript -Uninstall -Prefix $Prefix
    Assert-Equal 0 $code 'exit code'
    $rec = Read-Record
    Assert-True ($null -ne $rec) 'temp agent ran'
    Assert-Equal $SentinelSha $rec.self_sha 'journal-verified agent ran'
    Assert-Equal 'uninstall' $rec.args[0] 'arg 0'
    Assert-Equal $Prefix $rec.args[3] 'prefix'
    Assert-TempClean
}

Invoke-Case 'uninstall rerun: journal digest mismatch or traversal is refused' {
    Reset-Run
    New-PrefixFixture -At $Prefix
    Remove-Item -LiteralPath (Join-Path $Prefix 'selection.json')
    $agentRel = "releases/$Version-$GenSha/payload/bin/hermes-agent.exe"
    [System.IO.File]::WriteAllText((Join-Path $Prefix 'remove.json'), "{`"schema`":1,`"entries`":[{`"path`":`"$agentRel`",`"sha256`":`"$('77' * 32)`"}]}")
    Assert-Equal 1 (Invoke-HermesInstallScript -Uninstall -Prefix $Prefix) 'digest mismatch'
    Assert-NotExecuted 'journal digest mismatch'
    Reset-Run
    [System.IO.File]::WriteAllText((Join-Path $Prefix 'remove.json'), "{`"schema`":1,`"entries`":[{`"path`":`"releases/../../x/payload/bin/hermes-agent.exe`",`"sha256`":`"$SentinelSha`"}]}")
    Assert-Equal 1 (Invoke-HermesInstallScript -Uninstall -Prefix $Prefix) 'traversal'
    Assert-NotExecuted 'journal traversal'
    Assert-TempClean
}

Invoke-Case 'uninstall: a prefix without a managed install is refused' {
    Reset-Run
    $empty = Join-Path $Root 'not a prefix'
    $null = New-Item -ItemType Directory -Path $empty -Force
    Assert-Equal 1 (Invoke-HermesInstallScript -Uninstall -Prefix $empty) 'exit code'
    Assert-NotExecuted 'no owner marker'
}

} finally {
    Restore-Environment
    Remove-Item -LiteralPath $Root -Recurse -Force
}

Exit-WithSummary
