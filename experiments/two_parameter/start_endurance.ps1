param(
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$RunId,
    [switch]$Execute
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..\..')).FullName
$out = Join-Path $root "results\endurance\runs\$RunId"
$task = "PD-Endurance-$RunId"
$shell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'

if (!$Execute) {
    if ((Test-Path -LiteralPath $out) -or (Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue)) {
        throw "This run ID is already in use: $RunId"
    }
    $argsText = '-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File "{0}" -RunId "{1}" -Execute' -f $PSCommandPath, $RunId
    $action = New-ScheduledTaskAction -Execute $shell -Argument $argsText -WorkingDirectory $root
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType S4U -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 18) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings | Out-Null
    Start-ScheduledTask -TaskName $task
    Get-ScheduledTask -TaskName $task | Select-Object TaskName,State | ConvertTo-Json -Compress
    return
}

$null = New-Item -ItemType Directory -Path $out
$startUTC = [DateTime]::UtcNow
$code = 1
try {
    Set-Location -LiteralPath $root
    Add-Type -TypeDefinition 'using System.Runtime.InteropServices; public class PDSleep { [DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags); }'
    if (![PDSleep]::SetThreadExecutionState([uint32]2147483649)) { throw 'Could not keep the system awake during the experiment' }
    $program = Join-Path $root 'runtime-31210\python.exe'
    $script = Join-Path $PSScriptRoot 'endurance.py'
    $started = Start-Process -FilePath $program -ArgumentList ('-B -u "{0}" --run-dir "{1}"' -f $script,$out) -WorkingDirectory $root -RedirectStandardOutput (Join-Path $out 'controller.stdout.log') -RedirectStandardError (Join-Path $out 'controller.stderr.log') -WindowStyle Hidden -PassThru -Wait
    $code = $started.ExitCode
} catch {
    $_ | Out-String | Out-File (Join-Path $out 'launcher-error.txt') -Encoding utf8
} finally {
    if ('PDSleep' -as [type]) { [void][PDSleep]::SetThreadExecutionState([uint32]2147483648) }
    $finishUTC = [DateTime]::UtcNow
    $events = @()
    $eventError = $null
    try {
        $events = @(Get-WinEvent -FilterHashtable @{LogName='System';StartTime=$startUTC.ToLocalTime();EndTime=$finishUTC.ToLocalTime()} -ErrorAction Stop |
            Where-Object { $_.ProviderName -eq 'Microsoft-Windows-WHEA-Logger' -or ($_.ProviderName -eq 'Microsoft-Windows-Kernel-Power' -and $_.Id -eq 41) -or ($_.ProviderName -eq 'EventLog' -and $_.Id -eq 6008) } |
            Select-Object TimeCreated,ProviderName,Id,LevelDisplayName,Message)
    } catch {
        if ($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*') { $eventError = $_.Exception.Message }
    }
    $record = [ordered]@{started_utc=$startUTC.ToString('o');ended_utc=$finishUTC.ToString('o');exit_code=$code;event_query_error=$eventError;system_events=$events}
    $tmp = Join-Path $out 'host-finish.tmp'
    $record | ConvertTo-Json -Depth 5 | Out-File -LiteralPath $tmp -Encoding utf8
    Move-Item -LiteralPath $tmp -Destination (Join-Path $out 'host-finish.json')
    $summary = Join-Path $PSScriptRoot 'endurance_summary.py'
    $summarized = Start-Process -FilePath (Join-Path $root 'runtime-31210\python.exe') -ArgumentList ('-B "{0}" "{1}"' -f $summary,$out) -WorkingDirectory $root -RedirectStandardOutput (Join-Path $out 'summary.stdout.log') -RedirectStandardError (Join-Path $out 'summary.stderr.log') -WindowStyle Hidden -PassThru -Wait
    $summaryCode = $summarized.ExitCode
    @{controller_exit=$code;summary_exit=$summaryCode;utc=[DateTime]::UtcNow.ToString('o')} | ConvertTo-Json -Compress | Out-File -LiteralPath $tmp -Encoding utf8
    Move-Item -LiteralPath $tmp -Destination (Join-Path $out 'host-finalized.json')
    if ($code -eq 0 -and $summaryCode -ne 0) { $code = $summaryCode }
}
exit $code
