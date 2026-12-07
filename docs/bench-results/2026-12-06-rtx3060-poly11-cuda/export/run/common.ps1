# Shared helpers for the 2026-12-06 <host> job (dot-sourced).
$J='<job>'
$env:STRATA_INSTALL_DIR='<strata>\install'   # explicit: otherwise Strata adopts the old 0.2.8 install remembered in the user settings
$env:STRATA_DATA_DIR='<strata>'; $env:STRATA_UPDATE_FEED='https://github.com/Niko1221/Strata/releases/download/v0.2.28'
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONDONTWRITEBYTECODE='1'
$STRATA='<strata>\terminal\current\bin\strata.cmd'
function Log($m){ "$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ss') $m" }
# GPU free check before a load: no compute (C) process in nvidia-smi, utilisation < 10 %, no known game/VR process.
function GpuBusy {
  $t = (nvidia-smi) -join "`n"
  $c = @([regex]::Matches($t, '\|\s+\d+\s+N/A\s+N/A\s+(\d+)\s+C\s+(\S+)') | % { "$($_.Groups[1].Value) $($_.Groups[2].Value)" })
  $u = [int](nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits).Trim()
  $g = @(Get-Process | ? { $_.ProcessName -match '^(steam|OVRServer_x64|RobloxPlayerBeta|javaw|Minecraft.*|bf\d+|FortniteClient.*|r5apex|cs2|VRChat)$' } | % ProcessName)
  $why = @(); if($c.Count){ $why += "compute: $($c -join ', ')" }; if($u -ge 10){ $why += "util $u %" }; if($g.Count){ $why += "apps: $($g -join ',')" }
  return ($why -join '; ')
}
function GpuLine { (nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader) }
function MemAvailMiB { [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024) }
