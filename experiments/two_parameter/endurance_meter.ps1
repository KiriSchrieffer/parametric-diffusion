[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$RunDir,
    [int]$ParentPid = 0,
    [int]$MaxSamples = 0
)

# Sample locally with Windows PowerShell 5.1 on the measurement host.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture
$RunDir = [IO.Path]::GetFullPath($RunDir)
[void][IO.Directory]::CreateDirectory($RunDir)
$utf8 = New-Object Text.UTF8Encoding($false)
$statePath = Join-Path $RunDir 'status.json'
$stopPath = Join-Path $RunDir 'meter.stop'
$errorPath = Join-Path $RunDir 'meter_errors.log'
$csvPath = Join-Path $RunDir 'telemetry.csv'

# Read status via a handle that does not block the controller's atomic rename.
function Read-Status {
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = [IO.File]::Open($statePath, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
    try {
        $reader = [IO.StreamReader]::new($stream, [Text.Encoding]::UTF8)
        try { return ($reader.ReadToEnd() | ConvertFrom-Json) } finally { $reader.Dispose() }
    } finally { $stream.Dispose() }
}

function Add-MeterError([string]$source, [string]$message) {
    # A persistently unavailable counter should not produce a second log per second.
    if ($lastError[$source] -ne $message) {
        [IO.File]::AppendAllText($errorPath, ('{0:o} {1}: {2}' -f [DateTime]::UtcNow, $source, $message) + [Environment]::NewLine, $utf8)
        $lastError[$source] = $message
    }
}

# GetSystemTimes gives processor TIME (busy fraction), independent of CPU frequency.
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class EnduranceHostCounters {
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool GetSystemTimes(out ulong idle, out ulong kernel, out ulong user);
    [StructLayout(LayoutKind.Sequential)]
    public struct MemoryStatus {
        public uint Length, Load;
        public ulong PhysicalBytes, AvailableBytes, PageBytes, AvailablePageBytes,
                     VirtualBytes, AvailableVirtualBytes, ExtendedVirtualBytes;
    }
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool GlobalMemoryStatusEx(ref MemoryStatus status);
}
'@
$meterClass = 'Win32_PerfRawData_PowerMeterCounter_EnergyMeter'
$meterFilter = "Name='RAPL_Package0_PKG'"
$sessionId = [Guid]::NewGuid().ToString('N')
$clock = [Diagnostics.Stopwatch]::StartNew()
$nextTick = 0.0
$previousEnergy = $null
$previousMeterTime = $null
$previousTotal = $null
$previousIdle = $null
$previousObserved = $null
$frequency = $null
$frequencyAt = -10
$samples = 0
$lastError = @{}
$workerTimes = @{}
$parent = if ($ParentPid -gt 0) { [Diagnostics.Process]::GetProcessById($ParentPid) }
$header = 'utc,monotonic_s,stage,batch,energy_pwh,meter_time_ms,package_w,cpu_pct,worker_cpu_s,available_mib,frequency_mhz,frequency_age_s,worker_count,meter_interval_s,observation_interval_s,flags,meter_session'
# One active writer. A restarted logger receives a distinct session ID.
$file = [IO.File]::Open($csvPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::Write, [IO.FileShare]::Read)
try {
    $length = $file.Seek(0, [IO.SeekOrigin]::End)
    $writer = [IO.StreamWriter]::new($file, $utf8)
    $writer.AutoFlush = $true
    if ($length -eq 0) { $writer.WriteLine($header) }
    while ($true) {
        $flags = [Collections.Generic.List[string]]::new()
        $state = $null
        if ([IO.File]::Exists($statePath)) {
            try { $state = Read-Status } catch { $flags.Add('status_unreadable') }
        }
        $stage = if ($null -ne $state.stage) { [string]$state.stage } else { 'initial' }
        $batch = if ($null -ne $state.batch) { [string]$state.batch } else { [string]$state.batch_id }
        $energy = $null
        $meterTime = $null
        $watts = $null
        $meterInterval = $null
        try {
            $raw = Get-CimInstance -ClassName $meterClass -Filter $meterFilter -Property Energy,Time
            if ($null -eq $raw.Energy -or $null -eq $raw.Time) { throw 'Package meter has no raw Energy/Time instance' }
            $energy = [decimal]$raw.Energy
            $meterTime = [decimal]$raw.Time
            if ($null -ne $previousEnergy) {
                $deltaTime = $meterTime - $previousMeterTime
                $deltaEnergy = $energy - $previousEnergy
                if ($deltaTime -gt 0 -and $deltaEnergy -ge 0) {
                    $meterInterval = [double]$deltaTime / 1000
                    # pWh to watts for a measured interval expressed in milliseconds.
                    $watts = [Math]::Round([double]$deltaEnergy * 0.0000036 / [double]$deltaTime, 6)
                    if ($meterInterval -gt 1.6) { $flags.Add('meter_gap') }
                    if ($watts -eq 0) { $flags.Add('zero_energy') }
                } elseif ($deltaTime -eq 0 -and $deltaEnergy -eq 0) {
                    $flags.Add('stale_meter')
                } else { $flags.Add('meter_discontinuity') }
            } else { $flags.Add('first_energy') }
            $previousEnergy = $energy
            $previousMeterTime = $meterTime
        } catch { $flags.Add('meter_error'); Add-MeterError 'energy' $_.Exception.Message }
        $observed = $clock.Elapsed.TotalSeconds
        $utc = [DateTime]::UtcNow.ToString('o')
        $interval = if ($null -ne $previousObserved) { [Math]::Round($observed - $previousObserved, 6) }
        $previousObserved = $observed
        if ($interval -gt 1.6) { $flags.Add('observation_gap') }

        [uint64]$idleTicks = 0
        [uint64]$kernelTicks = 0
        [uint64]$userTicks = 0
        $cpu = $null
        if ([EnduranceHostCounters]::GetSystemTimes([ref]$idleTicks, [ref]$kernelTicks, [ref]$userTicks)) {
            $total = $kernelTicks + $userTicks
            if ($null -ne $previousTotal -and $total -gt $previousTotal) {
                $cpu = [Math]::Round(100.0 * (1.0 - ($idleTicks - $previousIdle) / [double]($total - $previousTotal)), 3)
            }
            $previousTotal = $total
            $previousIdle = $idleTicks
        } else { $flags.Add('cpu_error') }
        $memory = New-Object 'EnduranceHostCounters+MemoryStatus'
        $memory.Length = [Runtime.InteropServices.Marshal]::SizeOf($memory)
        $available = if ([EnduranceHostCounters]::GlobalMemoryStatusEx([ref]$memory)) {
            [Math]::Round($memory.AvailableBytes / 1MB, 2)
        } else { $flags.Add('memory_error') }

        if ($observed - $frequencyAt -ge 5) {
            $frequencyAt = $observed
            $frequency = $null
            try {
                $freqRow = Get-CimInstance -ClassName Win32_PerfFormattedData_Counters_ProcessorInformation -Filter "Name='_Total'" -Property ProcessorFrequency
                if ($null -ne $freqRow -and $freqRow.ProcessorFrequency -gt 0) { $frequency = $freqRow.ProcessorFrequency }
            } catch { Add-MeterError 'frequency' $_.Exception.Message }
        }
        $frequencyAge = if ($null -ne $frequency) { [Math]::Round($observed - $frequencyAt, 3) }
        $workerCount = 0
        foreach ($workerId in $state.worker_pids) {
            $process = $null
            try {
                $process = [Diagnostics.Process]::GetProcessById([int]$workerId)
                $workerKey = '{0}-{1}' -f $workerId, $process.StartTime.ToUniversalTime().Ticks
                $workerTimes[$workerKey] = $process.TotalProcessorTime.TotalSeconds
                $workerCount++
            } catch { $flags.Add('worker_pid_unavailable') } finally { if ($process) { $process.Dispose() } }
        }
        $workerSeconds = 0.0
        foreach ($seconds in $workerTimes.Values) { $workerSeconds += $seconds }
        $fields = @($utc, [Math]::Round($observed, 6), $stage, $batch, $energy, $meterTime, $watts, $cpu,
            [Math]::Round($workerSeconds, 6), $available, $frequency, $frequencyAge, $workerCount,
            $meterInterval, $interval, ($flags -join '|'), $sessionId)
        $line = foreach ($field in $fields) {
            $value = [string]$field
            if ($value -match '[,"\r\n]') { '"' + $value.Replace('"', '""') + '"' } else { $value }
        }
        $writer.WriteLine(($line -join ','))
        $samples++
        if ([IO.File]::Exists($stopPath) -or ($parent -and $parent.HasExited) -or ($MaxSamples -gt 0 -and $samples -ge $MaxSamples)) { break }
        $nextTick += 1.0
        if ($clock.Elapsed.TotalSeconds -gt $nextTick) {
            $nextTick = [Math]::Floor($clock.Elapsed.TotalSeconds) + 1
        }
        $delayMs = [int][Math]::Max(0, 1000 * ($nextTick - $clock.Elapsed.TotalSeconds))
        if ($delayMs -gt 0) { Start-Sleep -Milliseconds $delayMs }
    }
} finally {
    if ($writer) { $writer.Dispose() }
    $file.Dispose()
    if ($parent) { $parent.Dispose() }
}
