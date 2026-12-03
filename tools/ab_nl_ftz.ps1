#requires -Version 4
# Windows Server 2012 R2 / Windows PowerShell; no Python needed to run the solver.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Package,
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$SourceOut,
    [Parameter(Mandatory=$true)][string]$Work,
    [ValidateRange(2,2147483647)][int]$Steps = 8,
    [ValidateRange(1,2147483647)][int]$ControlSteps = 1,
    [switch]$Reverse,
    [switch]$SkipZero,
    [switch]$Profile
)
$ErrorActionPreference = 'Stop'
$inv = [Globalization.CultureInfo]::InvariantCulture

# src/checkpoint.cpp: MSVC x64 little-endian HeaderV8 (176), V9 (+56), V10 (+16).
function Read-Header([IO.Stream]$stream) {
    $stream.Position = 0
    $r = New-Object IO.BinaryReader($stream)
    if ([Text.Encoding]::ASCII.GetString($r.ReadBytes(8)) -cne 'UPPECKPT') { throw 'Bad checkpoint magic' }
    $v = $r.ReadInt32()
    $size = @{8=176; 9=232; 10=248}[$v]
    if (!$size) { throw "Unsupported checkpoint v$v" }
    $h = @{ Version=$v; Nt=$r.ReadInt32(); First=$r.ReadInt32(); Opt=$r.ReadInt32(); Thz=$r.ReadInt32();
            Dc=$r.ReadInt32(); Stage=$r.ReadInt32(); KwNext=$r.ReadInt32(); Step=$r.ReadInt64() }
    $stream.Position = 72
    $h.Imax = $r.ReadDouble()
    $nO = $r.ReadUInt64(); $nT = $r.ReadUInt64()
    if ($nO -eq 0 -or $nT -eq 0 -or $stream.Length -ne ($size + 16 * ([decimal]$nO + $nT) + 8)) {
        throw 'Checkpoint has empty THz/optical fields or wrong length'
    }
    foreach ($key in 'Focus','Z0','Energy','Radius','ThzStart','DcRef','PrevZ','PrevDe','Qe') { $h[$key] = $r.ReadDouble() }
    $h.Active = $h.Opt
    if ($v -ge 9) { $stream.Position = 180; $h.Active = $r.ReadInt32() }
    if ($v -ge 10) { $stream.Position = 240; $h.Cap = $r.ReadDouble() }
    return $h
}

function Assert-F100($h) {
    if ($h.Step -lt 1 -or $h.Stage -ne 1 -or $h.Nt -ne 1048576 -or $h.First -ne 14000 -or
        $h.Opt -ne 6000 -or $h.Active -ne 6000 -or $h.Thz -ne 15000 -or $h.Dc -ne 5 -or
        $h.Focus -ne 100 -or $h.Z0 -ne 24.18 -or $h.Energy -ne 0.006 -or $h.ThzStart -ne 84 -or
        $h.DcRef -ne 92.05 -or ($h.Version -ge 10 -and $h.Cap -ne 2.2e14)) {
        throw 'Not the fixed-grid f100 shifted-sine THz resume configuration'
    }
}

function Numbers([string]$line) {
    foreach ($word in ($line.Trim() -split '\s+')) { [double]::Parse($word,$inv) }
}

function Matches-Double([double]$a,[double]$b) {
    # Framework 4.x decimal parsing of the solver's shortest-roundtrip text can
    # differ from the native parser by an ulp; don't require identical bits.
    return ($a -eq $b -or [Math]::Abs($a - $b) -le 3e-15 * [Math]::Max([Math]::Abs($a),[Math]::Abs($b)))
}

function Assert-History($dir,$h) {
    # iz counts completed steps; scalar z is the START of a step (prev_z_cm), not checkpoint z.
    # Phase-indexed histories such as DC have fewer records; never pad or truncate them.
    $previous = $null
    foreach ($name in 'Imax','Nemax','Energy','Den','Plasma','DC') {
        $rows = [IO.File]::ReadAllLines((Join-Path $dir ($name + '.dat')))
        if ($name -eq 'Imax') {
            if (!$rows.Length -or $rows.Length -gt $h.Step) { throw 'Imax.dat is empty or ahead of the checkpoint' }
            $previous = $rows.Length
        }
        if ($name -ne 'DC' -and $rows.Length -ne $previous) { throw "$name.dat and Imax.dat have different lengths" }
        if (!$rows.Length) {
            if ($h.PrevZ -gt 84 + 1e-10) { throw "$name.dat is empty after THz steps" }
            continue
        }
        $last = @(Numbers $rows[-1])
        if (!(Matches-Double $last[0] $h.PrevZ) -or ($name -eq 'Imax' -and !(Matches-Double $last[1] $h.Imax)) -or
            ($name -eq 'Plasma' -and (!(Matches-Double $last[1] $h.PrevDe) -or !(Matches-Double $last[2] $h.Qe)))) {
            throw "$name.dat does not end at the checkpoint's last accepted diagnostics"
        }
    }
}

function Assert-Pinning([string]$log) {
    if (!(Select-String -LiteralPath $log -Pattern '^\s*Threads: 40 \([^)]+\), pinned to physical cores\s*$' -Quiet)) {
        throw "40 physically pinned workers not confirmed in $log"
    }
}

function Assert-SkipDiagnostics([string]$log,[int]$skip,[long]$first,[int]$length) {
    # Each record must stand on its own. Never borrow counters from another RK or step.
    $required = ('rk R_nl threads skip_zero_plasma ionized_rows current_source_rows ohm_rows ' +
                 'fft_ifft_calls fft_P_calls fft_J_calls fft_Ohm_calls fft_calls ' +
                 'skipped_current_rows skipped_fft_J skipped_fft_Ohm').Split(' ')
    $step = $first - 1
    $rk = 2
    foreach ($line in [IO.File]::ReadLines($log)) {
        if ($line -match '^\s*Step (\d+)\s*$') {
            if ($rk -ne 2 -or [long]$Matches[1] -ne $step + 1) { throw "Incomplete/out-of-order RK records before $line in $log" }
            $step++
            $rk = 0
        } elseif ($line -match '^\s*NL diagnostics:') {
            $c = @{}
            foreach ($m in [regex]::Matches($line,'(?<!\S)(\w+)=(\d+)(?!\S)')) {
                $c.Add($m.Groups[1].Value,[long]$m.Groups[2].Value)
            }
            foreach ($key in $required) {
                if (!$c.ContainsKey($key)) { throw "Missing $key in $log at step ${step}: $line" }
            }
            $rk++
            $r = $c.R_nl
            $j = if ($skip) { $c.current_source_rows } else { $r }
            $ohm = if ($skip) { $c.ohm_rows } else { $r }
            if ($step -lt $first -or $rk -gt 2 -or $c.rk -ne $rk -or $c.threads -ne 40 -or
                $c.skip_zero_plasma -ne $skip -or $r -lt 1 -or $c.ionized_rows -gt $r -or
                $c.current_source_rows -gt $r -or $c.ohm_rows -gt $r -or
                $c.fft_ifft_calls -ne $r -or $c.fft_P_calls -ne $r -or $c.fft_J_calls -ne $j -or
                $c.fft_Ohm_calls -ne $ohm -or $c.fft_calls -ne (2*$r + $j + $ohm) -or
                $c.skipped_current_rows -ne ($r - $j) -or $c.skipped_fft_J -ne ($r - $j) -or
                $c.skipped_fft_Ohm -ne ($r - $ohm)) { throw "Invalid RK/skip/FFT counters in $log at step ${step}: $line" }
        }
    }
    if ($rk -ne 2 -or $step -ne $first + $length - 1) { throw "Missing paired RK diagnostics in $log" }
}

function Start-Arm([string]$label,[int]$length) {
    $dir = Join-Path $workPath $label
    $res = [IO.Directory]::CreateDirectory((Join-Path $dir 'res')).FullName
    foreach ($f in [IO.Directory]::GetFiles($seed)) {
        $copy = Join-Path $res ([IO.Path]::GetFileName($f))
        [IO.File]::Copy($f,$copy)
        [IO.File]::SetAttributes($copy,[IO.FileAttributes]::Normal)
    }
    $arm = @{off='0'; on='1'; inherited=$null}[$label]
    $mode = if ($SkipZero) { '0' } else { $arm }
    $skip = if ($SkipZero) { $arm } else { '0' }
    [Environment]::SetEnvironmentVariable('UPPE_NL_FTZ',$mode,'Process')
    $env:UPPE_NL_SKIP_ZERO_PLASMA = $skip
    $stop = $h.Step + [long]$length
    $outCkpt = Join-Path $dir 'out.bin'
    $log = Join-Path $dir 'log.txt'
    # Distinguish newly appended snapshot ledger records even when two z planes
    # floor to the same centi-cm. kw_next is the loader's actual schedule cursor.
    $ledger = Join-Path $seed 'snapshots.txt'
    $oldSnaps = if ([IO.File]::Exists($ledger)) { [IO.File]::ReadAllLines($ledger).Length } else { 0 }
    [IO.File]::WriteAllText((Join-Path $dir 'resume-info.txt'),"$($h.Step) $($h.KwNext) $oldSnaps`r`n")
    $argv = @('--z0','24.18','--thz-start','84','--resume',$ckptPath,'--z-max','105.01','--max-dz','0.1',
              '--ne-dz-max','2.2e14','--dc-z-ref','92.05','--thz-radius-mm','22.5','--kw-z',((85..105) -join ','),
              '--kw-format','bin','--nl-eps','1e-9','--data-dir','.', '--out-dir',$dir,'--checkpoint',$outCkpt,
              '--threads','40','--affinity','cores','--max-steps',$stop.ToString($inv))
    # Start-Process joins its argument list on old PowerShell. All paths here are absolute,
    # non-root files/dirs without trailing slashes; quotes cannot occur in a Windows file name.
    $command = ($argv | ForEach-Object { '"' + $_ + '"' }) -join ' '
    [IO.File]::WriteAllText((Join-Path $dir 'command.txt'),
        "UPPE_NL_FTZ=$mode`r`nUPPE_NL_SKIP_ZERO_PLASMA=$skip`r`nUPPE_NL_PROFILE=$profileMode`r`n`"$exe`" $command`r`n")
    Write-Host "$label : step $($h.Step) -> $stop ; $log"
    $proc = Start-Process -FilePath $exe -ArgumentList $command -WorkingDirectory $pkg -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError (Join-Path $dir 'stderr.txt')
    if ($proc.ExitCode -ne 75) { throw "$label exited $($proc.ExitCode), expected 75. See log.txt and stderr.txt in $dir" }
    $result = [IO.File]::OpenRead($outCkpt)
    try { $end = Read-Header $result } finally { $result.Dispose() }
    if ($end.Step -ne $stop -or $end.Stage -ne 1) { throw "$label stopped early at $($end.Step), expected $stop" }
    Assert-Pinning $log
    $requested = if ($null -eq $mode) { 'inherited' } else { $mode }
    $active = switch ($requested) { '0' {'0'} '1' {'40'} 'inherited' {'\d+'} }
    foreach ($pattern in "NL FTZ/DAZ: requested=$requested, threads=40\s*$",
                          "NL MXCSR active: ftz=$active/40 daz=$active/40 underflow_mask=40/40\s*$",
                          'NL MXCSR restored: 40/40') {
        if (!(Select-String -LiteralPath $log -Pattern $pattern -Quiet)) {
            throw "$label did not confirm the requested mode/team/restoration. See $log"
        }
    }
    if ($SkipZero) {
        if (!(Select-String -LiteralPath $log -Pattern "^\s*NL skip_zero_plasma=$skip\s*$" -Quiet)) {
            throw "$label did not confirm the skip mode. Check the executable in $pkg."
        }
        if ($Profile) { Assert-SkipDiagnostics $log ([int]$skip) $h.Step $length }
    }
}

$pkg = (Get-Item -LiteralPath $Package).FullName
$exe = (Get-Item -LiteralPath (Join-Path $pkg 'uppe_thz_dc.exe')).FullName
foreach ($table in 'N2.dat','O2.dat') { $null = Get-Item -LiteralPath (Join-Path $pkg $table) }
$ckptPath = (Get-Item -LiteralPath $Checkpoint).FullName
$source = (Get-Item -LiteralPath $SourceOut).FullName.TrimEnd('\')
$workPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Work).TrimEnd('\')
if ((Test-Path -LiteralPath $workPath) -or $workPath.StartsWith($source + '\',[StringComparison]::OrdinalIgnoreCase)) {
    throw 'Work must be a NEW directory outside SourceOut. Never reuse partial results.'
}
if ($SkipZero -and $PSBoundParameters.ContainsKey('ControlSteps')) { throw 'ControlSteps applies only to the FTZ experiment' }
if (!$SkipZero -and $ControlSteps -gt $Steps) { throw 'ControlSteps cannot exceed Steps' }
$sourceRes = Join-Path $source 'res'
if (Get-Process -Name 'uppe_thz_dc' -ErrorAction SilentlyContinue) { throw 'Stop the other solver before benchmarking' }
$envNames = 'UPPE_HANKEL_FTZ','UPPE_NL_FTZ','UPPE_NL_SKIP_ZERO_PLASMA','UPPE_NL_PROFILE','UPPE_NL_DENORMAL_DIAG','OMP_DYNAMIC'
$saved = @{}
foreach ($n in $envNames) { $saved[$n] = [Environment]::GetEnvironmentVariable($n,'Process') }
# Deny writes, deletes and replacements for ALL arms. The solver independently verifies its native checksum.
$inputStream = [IO.File]::Open($ckptPath,'Open','Read','Read')
try {
    $h = Read-Header $inputStream
    Assert-F100 $h
    $env:UPPE_HANKEL_FTZ = '1'
    $env:OMP_DYNAMIC = 'FALSE'
    $profileMode = if ($Profile) { '1' } elseif ($SkipZero) { '0' } else { $null }
    [Environment]::SetEnvironmentVariable('UPPE_NL_PROFILE',$profileMode,'Process')
    [Environment]::SetEnvironmentVariable('UPPE_NL_DENORMAL_DIAG',$null,'Process')
    $null = New-Item -ItemType Directory -Path $workPath
    $seed = [IO.Directory]::CreateDirectory((Join-Path $workPath 'source-res')).FullName
    foreach ($f in [IO.Directory]::GetFiles($sourceRes)) { [IO.File]::Copy($f,(Join-Path $seed ([IO.Path]::GetFileName($f)))) }
    Assert-History $seed $h
    $pinLog = Join-Path $workPath 'threads.txt'
    $p = Start-Process -FilePath $exe -ArgumentList '--threads 40 --affinity cores --threads-info' `
        -WorkingDirectory $pkg -NoNewWindow -Wait -PassThru -RedirectStandardOutput $pinLog
    if ($p.ExitCode -ne 0) { throw "Thread probe failed ($($p.ExitCode))" }
    Assert-Pinning $pinLog
    $id = (Get-FileHash -LiteralPath $ckptPath -Algorithm SHA256).Hash
    $binId = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash
    $experiment = if ($SkipZero) { 'strict zero plasma (NL FTZ=0)' } else { 'NL FTZ (skip zero plasma=0)' }
    [IO.File]::WriteAllText((Join-Path $workPath 'inputs.txt'),
        "checkpoint=$ckptPath`r`nsha256=$id`r`nversion=$($h.Version) S=$($h.Step)`r`nsource=$source`r`nexe=$exe`r`nexe_sha256=$binId`r`nexperiment=$experiment; reverse=$Reverse; Hankel FTZ=1; UPPE_NL_PROFILE=$profileMode; denormal diagnostics unset; OMP_DYNAMIC=FALSE`r`n")
    $order = if ($Reverse) { 'on','off' } else { 'off','on' }
    foreach ($label in $order) { Start-Arm $label $Steps }
    if (!$SkipZero) { Start-Arm 'inherited' $ControlSteps }
} finally {
    $inputStream.Dispose()
    foreach ($n in $envNames) { [Environment]::SetEnvironmentVariable($n,$saved[$n],'Process') }
}
if ($SkipZero) { Write-Host "Skip off/on reached their requested absolute step. Compare $workPath (see ab_skip_zero.txt)." }
else { Write-Host "All three runs reached their requested absolute step. Compare off/on under $workPath (see ab_nl_ftz.txt)." }
