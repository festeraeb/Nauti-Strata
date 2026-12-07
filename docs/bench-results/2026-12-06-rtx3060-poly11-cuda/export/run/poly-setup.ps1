# poly.11 setup.py, unedited: --family qwen4 with its own defaults (size, context, drafting) on this PC; server on 127.0.0.1:8099; no start.
$ErrorActionPreference='Continue'
$P='<poly11>'; $PT="$P\terminal"; $D='<poly11-data>'; $J='<job>'
$m="$D\models\qwen4-UD-Q4_K_XL"; New-Item -ItemType Directory -Force $m | Out-Null
foreach($i in 1,2){ $n="Qwen4-35B-A3B-UD-Q4_K_XL-0000$i-of-00002.gguf"; if(-not (Test-Path "$m\$n")){ New-Item -ItemType HardLink -Path "$m\$n" -Target "<inference>\qwen4-20261203\models\UD-Q4_K_XL\$n" | Out-Null }; "linked $n" }
$env:STRATA_POLY_PREBUILT_URL='<job>/pkg/'
$env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTHONIOENCODING='utf-8'
Set-Location $PT
"setup start $(Get-Date -Format o)"
& "$PT\.venv\Scripts\python.exe" -u setup.py --family qwen4 --yes --no-start --data-dir $D --host 127.0.0.1 --port 8099 2>&1 | % { "$_" }
"setup exit $LASTEXITCODE $(Get-Date -Format o)"
Get-ChildItem $PT -Filter strata-*.json | % { "--- $($_.Name)"; Get-Content $_.FullName -Raw }
Get-ChildItem $PT -Filter run-*.* | % Name
