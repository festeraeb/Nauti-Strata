PolyStrata v0.2.20-poly.11 (tag 7cef9524) Windows x64 CUDA package check, 2026-12-06
Release asset: strata-poly-windows-x64-2b4f42c548a8bd87.zip, 90,339,077 bytes,
  sha256 a15a184b385a1c84d26f7cbbe066ce39b2781100b4e61cc7a23bb6bc797c1b93 (matches the release notes)
Source zip sha256 4dc66ce0f133f194e1d798104d7c2be8e46cd1bc3b242bfce01fa2d03b35873b; setup.py, polystrata.py, strata_bench.py and
  needle_bench.py identical to the GitHub tag tarball (source-vs-github-tarball.txt). setup.py run unedited: setup.py --family qwen4 --yes.
Installed engine-poly: 3 files identical to the asset (BUILD.json, strata-poly.exe 8fd58af6..., strata-vision.exe 7c338e47...).
Native engine: strata-poly 0.1.66, CUDA 13.0, archs 75/80/86/89/120, src e46c569f3d3b738d, vision_src ff10911c24d92e04.
CUDA libs from the venv: nvidia-cublas 13.0.2.14, nvidia-cuda-runtime 13.0.96 (cublas64_13, cublasLt64_13, cudart64_13).
Missing DLLs: 0 (PE import walk). strata-poly.exe --help prints usage (exit 2, by design); strata-vision --version exit 0.
setup.py printed "NOT verified" for the package because it was installed from a local folder; the asset was verified by sha256 above.
First load (package check): 46.9 s, /health ok, 3354 of 10496 experts in VRAM (6.5 GiB), 11 CPU threads, 8 GiB conversation cache x4.
Short chat answered "ready" (cold first prompt 42.6 s). Engine log: no error lines.
