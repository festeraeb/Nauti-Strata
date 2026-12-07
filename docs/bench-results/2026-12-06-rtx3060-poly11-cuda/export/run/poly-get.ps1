# PolyStrata v0.2.20-poly.11: source of tag commit 7cef9524 and the Windows CUDA 13 engine package, verified; unpack; venv.
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'
$J='<job>'; $dl="$J\dl"; $pkg="$J\pkg"; New-Item -ItemType Directory -Force $dl,$pkg | Out-Null
$P='<poly11>'
$asset='strata-poly-windows-x64-2b4f42c548a8bd87.zip'; $want='a15a184b385a1c84d26f7cbbe066ce39b2781100b4e61cc7a23bb6bc797c1b93'; $wantBytes=90339077
if(-not (Test-Path "$pkg\$asset")){ & curl.exe -L --fail --retry 3 --silent --show-error "https://github.com/simplexai-labs/PolyStrata/releases/download/v0.2.20-poly.11/$asset" -o "$pkg\$asset"; if($LASTEXITCODE){throw "asset download failed"} }
$h=(Get-FileHash "$pkg\$asset" -Algorithm SHA256).Hash.ToLower(); $n=(Get-Item "$pkg\$asset").Length
"asset $asset bytes $n sha256 $h"
if($h -ne $want -or $n -ne $wantBytes){ throw "ASSET MISMATCH" }; "asset verified against the release notes"
$src="$dl\PolyStrata-7cef9524.zip"
if(-not (Test-Path $src)){ & curl.exe -L --fail --retry 3 --silent --show-error "https://codeload.github.com/simplexai-labs/PolyStrata/zip/7cef9524a6e938cc12a62da17e0380333938b05d" -o $src; if($LASTEXITCODE){throw "source download failed"} }
"source zip sha256 " + (Get-FileHash $src -Algorithm SHA256).Hash.ToLower() + " bytes " + (Get-Item $src).Length
if(Test-Path $P){ throw "$P exists already" }
$tmp="$dl\unz"; if(Test-Path $tmp){ Remove-Item -Recurse -Force $tmp }; New-Item -ItemType Directory $tmp | Out-Null
Push-Location $tmp; & C:\Windows\System32\tar.exe -xf $src; $rc=$LASTEXITCODE; Pop-Location; if($rc){throw "unpack failed $rc"}
$top=Get-ChildItem $tmp -Directory | Select -First 1; Move-Item $top.FullName $P; Remove-Item $tmp
foreach($f in 'terminal\setup.py','terminal\polystrata.py','terminal\tools\strata_bench.py','terminal\tools\needle_bench.py'){ (Get-FileHash "$P\$f" -Algorithm SHA256).Hash.ToLower() + "  $f" }
& D:\Tools\Python312\python.exe -m venv "$P\terminal\.venv"; if($LASTEXITCODE){throw "venv failed"}
& "$P\terminal\.venv\Scripts\python.exe" --version
"files: " + (Get-ChildItem $P -Recurse -File).Count
