$ErrorActionPreference = 'Stop'
# M8 Extended Dream: 32-episode paired campaign (2 waves, 12 threads total)
# All arms start from the same archived incumbent and fresh folders (episode 1, seed schedule 1..32).
$root = 'C:\Users\jdwetwork\GrokBot-Transfer\Reports\genesis-doom-nightmare\m8_extended_dream_20261221'
$exe  = Join-Path $root 'hs_doom_genesis_m8_dream.exe'
$inc  = Join-Path $root 'archive_incumbent\incumbent_weights.gnck'
$wad  = 'C:\Users\jdwetwork\Downloads\DoomInfinite-play\DOOM.WAD'
$log  = Join-Path $root 'campaign_runner.log'

Add-Type -Namespace Win32Show -Name Native -MemberDefinition @'
[DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
[DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
'@

function Write-Log([string]$msg) {
    $line = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + '  ' + $msg
    Add-Content -LiteralPath $log -Value $line
}

function Start-Arm([string]$name, [string]$dreamArgs, [bool]$visible) {
    $dir = Join-Path $root $name
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    $common = '--wad "' + $wad + '" --save-dir "' + $dir + '" --load-weights "' + $inc + '" --episodes 32 --ep-tics 4200 --eval-tics 1400 --dream-lr 0.0025 --threads 6 --m7-all --sensory-all --damage-shaping --ammo-shaping --combat-shaping --dream-archive-rejected 32'
    $argline = $common + ' ' + $dreamArgs
    if (-not $visible) { $argline = $argline + ' --headless' }
    Set-Content -LiteralPath (Join-Path $dir 'cmdline.txt') -Value ('"' + $exe + '" ' + $argline)
    $p = Start-Process -FilePath $exe -ArgumentList $argline -WorkingDirectory $root -RedirectStandardOutput (Join-Path $dir 'stdout.log') -RedirectStandardError (Join-Path $dir 'stderr.log') -PassThru
    Write-Log ($name + ' started, PID ' + $p.Id + ', visible=' + $visible + ' :: ' + $argline)
    if ($visible) {
        $shown = $false
        for ($i = 0; $i -lt 120; $i++) {
            Start-Sleep -Milliseconds 500
            $p.Refresh()
            if ($p.HasExited) { break }
            if ($p.MainWindowHandle -ne [IntPtr]::Zero) {
                Start-Sleep -Seconds 2
                $p.Refresh()
                [void][Win32Show.Native]::ShowWindow($p.MainWindowHandle, 4)   # SW_SHOWNOACTIVATE
                $shown = $true
                Write-Log ($name + ' window shown without activation (SW_SHOWNOACTIVATE), hwnd=' + $p.MainWindowHandle)
                break
            }
        }
        if (-not $shown) { Write-Log ($name + ' WARNING: no main window found to show') }
    }
    return $p
}

Write-Log 'campaign start'
$incHash = (Get-FileHash -LiteralPath $inc -Algorithm SHA256).Hash
Write-Log ('incumbent sha256 ' + $incHash)

# Wave 1
$w1a = Start-Arm 'arm_d120_32ep' '--dream-mode d120' $true
$w1b = Start-Arm 'arm_d30_32ep'  '--dream-mode d30'  $false
Wait-Process -Id $w1a.Id, $w1b.Id -ErrorAction SilentlyContinue
$w1a.Refresh(); $w1b.Refresh()
Write-Log ('wave 1 finished: arm_d120_32ep exit=' + $w1a.ExitCode + ', arm_d30_32ep exit=' + $w1b.ExitCode)

# Wave 2
$w2a = Start-Arm 'arm_d60_32ep'       '--dream-mode d60'                        $true
$w2b = Start-Arm 'arm_d60_opt11_32ep' '--dream-mode d60 --dream-opt-steps 11'   $false
Wait-Process -Id $w2a.Id, $w2b.Id -ErrorAction SilentlyContinue
$w2a.Refresh(); $w2b.Refresh()
Write-Log ('wave 2 finished: arm_d60_32ep exit=' + $w2a.ExitCode + ', arm_d60_opt11_32ep exit=' + $w2b.ExitCode)
Write-Log 'campaign complete'
