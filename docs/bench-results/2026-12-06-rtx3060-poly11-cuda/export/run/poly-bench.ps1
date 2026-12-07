# PolyStrata v0.2.20-poly.11 official run on the RTX 3060: the config setup.py wrote (unedited, default 32K context), server on 127.0.0.1:8099.
# Card-level package check on the first load, then: strata_bench.py --clients 2 --long; needle_bench.py 32K (10/50/90); ladder 8k,16k,32k
# (48k/60k do not fit the 32K context); polystrata.py benchmark. Stop rules: OOM, CUDA error, crash, garbage output, MemAvailable < 4 GiB.
. <job>\scripts\common.ps1
$PT='<poly11>\terminal'; $PY="$PT\.venv\Scripts\python.exe"; $CFG="$PT\strata-qwen4-ud-q4_k_xl.json"
$ELOG="$PT\strata-qwen4-ud-q4_k_xl.log"; $URL='http://127.0.0.1:8099'
$R="$J\results"; $N='P11-qwen4-ud-q4kxl'; $d="$R\$N"
foreach($s in 'setup','A','needle','metrics','journal','verify','polybench'){ New-Item -ItemType Directory -Force "$d\$s" | Out-Null }
"PolyStrata poly.11 setup.py --family qwen4 --yes (official, unedited: UD-Q4_K_XL recommended, context 32768 recommended, embedded MTP, conversation cache auto)" | Set-Content "$d\LABEL.txt"
$STOP=0; $t0=Get-Date
function Fail($m){ Log $m; Add-Content "$R\FAILURES-raw.txt" "$(Get-Date -Format s) $m" }
function Health { try { Invoke-RestMethod "$URL/health" -TimeoutSec 5 } catch { $null } }
function Get-Json($p){ try { (Invoke-WebRequest "$URL$p" -UseBasicParsing -TimeoutSec 20).Content } catch { "ERROR $($_.Exception.Message)" } }
function Tool($name,$out,[string[]]$argv){
  if($script:STOP){ Log "skip $name (stopped)"; return }
  Log "== $name"; $p=Start-Process -FilePath $PY -ArgumentList $argv -WorkingDirectory $PT -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError "$out.err"; $null=$p.Handle
  if(-not $p.WaitForExit(5400000)){ & taskkill.exe /PID $p.Id /T /F | Out-Null; Fail "TIMEOUT ${N}: $name over 90 min (tool stopped)"; $rc=124 } else { $rc=$p.ExitCode }
  if((Test-Path "$out.err") -and (Get-Item "$out.err").Length -gt 0){ Add-Content $out "`n--- stderr ---"; Get-Content "$out.err" | Add-Content $out }; Remove-Item "$out.err" -ErrorAction SilentlyContinue
  Log "$name exit $rc"; "$name,$rc" | Add-Content "$d\tools-index.csv"
  if($rc -ne 0 -and $rc -ne 124){ Fail "NOTE ${N}: $name exit $rc (recorded)" }
  $h=Health; if(-not ($h -and $h.loaded)){ Fail "FAILED ${N}: server not loaded after $name (crash) (stop rule)"; $script:STOP=1 }
  if(Test-Path "$d\LOWMEM.txt"){ Fail "FAILED ${N}: $(Get-Content $d\LOWMEM.txt) (stop rule)"; $script:STOP=1 }
}
Log "start; $(GpuLine); MemAvail $(MemAvailMiB) MiB"
if(Health){ Fail "FAILED ${N}: port 8099 already answers before the start"; exit 2 }
$q=Get-Process strata-q4-lite,strata -ErrorAction SilentlyContinue; if($q){ Fail "FAILED ${N}: a Strata engine is running ($($q.Id -join ',')); never both loaded"; exit 2 }
$b=GpuBusy; if($b){ Fail "FAILED ${N}: GPU busy before the load: $b"; exit 3 }
"$(Get-Date -Format s) $(GpuLine)" | Set-Content "$d\journal\gpu-before-load.txt"
Copy-Item $CFG,"$PT\run-qwen4-ud-q4_k_xl.bat" "$d\setup\"
if(Test-Path $ELOG){ Move-Item $ELOG "$ELOG.before-$(Get-Date -Format HHmmss)" }
$srv=Start-Process -FilePath $PY -ArgumentList @("$PT\serve\server.py","--engine","strata","--config",$CFG,"--port","8099") -WorkingDirectory $PT -NoNewWindow -PassThru -RedirectStandardOutput "$d\journal\server.txt" -RedirectStandardError "$d\journal\server-stderr.txt"
Log "server pid $($srv.Id)"; $srv.Id | Set-Content "$J\poly-server.pid"
$w=Start-Process powershell.exe -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',"$J\scripts\watch.ps1",$d,$srv.Id) -WindowStyle Hidden -PassThru
$ok=$false; $ls=Get-Date
for($i=0;$i -lt 900;$i++){ $h=Health; if($h -and $h.loaded){ $ok=$true; break }; if($srv.HasExited){ break }; Start-Sleep 2 }
$loadS=[int]((Get-Date)-$ls).TotalSeconds
if(-not $ok){ Fail "FAILED ${N}: did not reach /health loaded in $loadS s (no load); server exited=$($srv.HasExited)"; $STOP=1 }
else {
  Log "loaded in $loadS s"; ($h | ConvertTo-Json -Compress) | Set-Content "$d\metrics\health.json"
  Get-Json '/metrics' | Set-Content "$d\metrics\before.json"; Copy-Item "$d\metrics\before.json" "$d\experts-at-load.txt"
  # card-level package check on the first load
  $cc="$d\verify\card-check.txt"
  "# card-level package check, $(Get-Date -Format o), first load of poly.11's Windows CUDA 13 engine on the RTX 3060 (sm_86)" | Set-Content $cc
  "engine BUILD.json: " + ((Get-Content "$PT\engine-poly\BUILD.json" -Raw) -replace '\s+',' ') | Add-Content $cc
  "load to /health loaded: $loadS s" | Add-Content $cc
  "health: " + ($h | ConvertTo-Json -Compress) | Add-Content $cc
  "--- engine log, load lines:" | Add-Content $cc
  Get-Content $ELOG -ErrorAction SilentlyContinue | Select-String -Pattern 'engine started|loaded in|routed experts|CUDA|cuda|sm_|device|VRAM|expert cache|conversation cache|draft|MTP|threads' | Select -First 25 | % { "$_" } | Add-Content $cc
  "--- short chat (temperature 0, max_tokens 64, thinking off):" | Add-Content $cc
  $body='{"messages":[{"role":"user","content":"Reply with exactly the word: ready"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
  try { $c=Invoke-WebRequest "$URL/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -UseBasicParsing -TimeoutSec 300; $c.Content | Add-Content $cc; $reply=(($c.Content | ConvertFrom-Json).choices[0].message.content) } catch { "ERROR $($_.Exception.Message)" | Add-Content $cc; $reply='' }
  "reply: [$reply]" | Add-Content $cc
  "--- engine log error scan so far:" | Add-Content $cc
  $e=Get-Content $ELOG -ErrorAction SilentlyContinue | Select-String -Pattern 'out of memory|cudaError|CUDA error|illegal|segmentation|access violation|abort|fatal' | Select -First 5 | % { "$_" }
  if($e){ $e | Add-Content $cc } else { "none" | Add-Content $cc }
  if($reply -notmatch '(?i)ready'){ Fail "FAILED ${N}: card check chat reply not 'ready' ([$reply]) (garbage-output stop rule)"; $STOP=1 }
  if($e){ Fail "FAILED ${N}: error line in engine log at load (stop rule)"; $STOP=1 }
  Tool 'strata_bench' "$d\A\strata_bench.txt" @('-u','tools\strata_bench.py','--url',$URL,'--clients','2','--long','--out',"$d\A")
  Tool 'needle' "$d\needle\needle.txt" @('-u','tools\needle_bench.py','--url',$URL,'--out',"$d\needle\needle.json")
  Tool 'needle-ladder' "$d\needle\ladder.txt" @('-u','tools\needle_bench.py','--url',$URL,'--lengths','8k,16k,32k','--depths','10,50,90','--out',"$d\needle\ladder.json")
  Tool 'polystrata-benchmark' "$d\polybench\polystrata-benchmark.txt" @('-u','polystrata.py','benchmark','--model','qwen4-35b-a3b-ud-q4_k_xl','--port','8099','--json',"$d\polybench\polystrata-benchmark.json")
  Get-Json '/metrics' | Set-Content "$d\metrics\after.json"; ((Health) | ConvertTo-Json -Compress) | Set-Content "$d\metrics\health-after.json"
}
# stop: the owned server tree only
if(-not $srv.HasExited){ & taskkill.exe /PID $srv.Id /T | Out-Null; if(-not $srv.WaitForExit(60000)){ & taskkill.exe /PID $srv.Id /T /F | Out-Null } }
New-Item "$d\.stopwatch" -ItemType File -Force | Out-Null; Start-Sleep 4
Copy-Item $ELOG "$d\engine.log" -ErrorAction SilentlyContinue
Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=$t0} -ErrorAction SilentlyContinue | ? { $_.ProviderName -match 'nvlddmkm|Display|WHEA|Resource-Exhaustion|Kernel-Power|Application Popup' -or $_.LevelDisplayName -match 'Critical|Error' } | % { "{0} {1} {2} {3}" -f $_.TimeCreated.ToString('s'),$_.ProviderName,$_.Id,($_.Message -replace '\s+',' ').Substring(0,[Math]::Min(200,($_.Message -replace '\s+',' ').Length)) } | Set-Content "$d\journal\system.txt"
$e=Get-Content "$d\engine.log","$d\journal\server.txt","$d\journal\server-stderr.txt" -ErrorAction SilentlyContinue | Select-String -Pattern 'out of memory|cudaError|CUDA error|illegal address|segmentation|access violation|Traceback' | Select -First 8 | % { "$_" }
$e | Set-Content "$d\error-scan.txt"; if($e){ Fail "FAILED ${N}: OOM/CUDA/crash line in logs (see error-scan.txt) (stop rule)" }
Log "server stopped; leftover: $((Get-Process strata-poly -ErrorAction SilentlyContinue | % Id) -join ',')"; Log "$(GpuLine); done stop=$STOP"
