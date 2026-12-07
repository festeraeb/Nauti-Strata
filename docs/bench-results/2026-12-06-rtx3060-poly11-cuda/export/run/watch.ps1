# watch.ps1 DIR OWNERPID: every 2 s GPU memory/util, every 5 s MemAvailable; MemAvailable < 4096 MiB -> LOWMEM.txt and stop the owned server tree only.
param([string]$Dir,[int]$Owner)
while($true){
  $t=Get-Date -Format 'HH:mm:ss'
  "$t " + (nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits) | Add-Content "$Dir\vram.txt"
  if([int]((Get-Date).Second) % 5 -lt 2){
    $m=[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024); "$t $m" | Add-Content "$Dir\memavail.txt"
    if($m -lt 4096){ "$t MemAvailable $m MiB < 4096" | Set-Content "$Dir\LOWMEM.txt"; if($Owner){ & taskkill.exe /PID $Owner /T /F | Out-Null }; break }
  }
  if(Test-Path "$Dir\.stopwatch"){ break }
  Start-Sleep 2
}
