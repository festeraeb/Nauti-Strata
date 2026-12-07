# PolyStrata poly.11 package check, part 1 (no model load): installed engine vs the verified asset, BUILD.json, PE imports, --help.
$ErrorActionPreference='Continue'
$PT='<poly11>\terminal'; $E="$PT\engine-poly"; $J='<job>'
$z="$J\pkg\strata-poly-windows-x64-2b4f42c548a8bd87.zip"; "asset sha256 " + (Get-FileHash $z).Hash.ToLower()
$u="$J\pkg\unz"; if(Test-Path $u){ Remove-Item -Recurse -Force $u }; New-Item -ItemType Directory $u | Out-Null
Push-Location $u; & C:\Windows\System32\tar.exe -xf $z; Pop-Location
$same=0; $diff=@()
Get-ChildItem $u -Recurse -File | % { $rel=$_.FullName.Substring($u.Length+1); $t=Join-Path $E $rel
  if((Test-Path $t) -and (Get-FileHash $t).Hash -eq (Get-FileHash $_.FullName).Hash){ $same++ } else { $diff+=$rel } }
"engine-vs-asset: $same files identical, $($diff.Count) differ/missing: $($diff -join ', ')"
"installed engine-poly files:"; Get-ChildItem $E -File | % { "  {0}  {1}  {2}" -f (Get-FileHash $_.FullName).Hash.ToLower(),$_.Length,$_.Name }
"BUILD.json: " + ((Get-Content "$E\BUILD.json" -Raw) -replace '\s+',' ')
Remove-Item -Recurse -Force $u
$env:EXTRA_DIRS="$PT\.venv\Lib\site-packages\nvidia\cu13\bin\x86_64"
Get-ChildItem $env:EXTRA_DIRS | % { "cuda lib: $($_.Name) $($_.Length)" }
& "$PT\.venv\Scripts\python.exe" -I "$J\scripts\pe_deps.py" "$E\strata-poly.exe" "$E\strata-vision.exe" (Get-ChildItem $E -Filter *.dll | % FullName)
"--- strata-poly.exe --help (PATH + CUDA lib dir):"
$env:PATH="$env:EXTRA_DIRS;$env:PATH"
& "$E\strata-poly.exe" --help 2>&1 | Select -First 40 | % { "$_" }; "--help exit $LASTEXITCODE"
& "$E\strata-vision.exe" --version 2>&1 | Select -First 5 | % { "$_" }; "strata-vision --version exit $LASTEXITCODE"
