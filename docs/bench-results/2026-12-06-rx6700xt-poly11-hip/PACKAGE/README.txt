poly.11 package check on a physical RX 6700 XT (gfx1031), Linux, CT with ROCm from the package (the maintainers did not run the HIP builds on real AMD hardware).
- asset-sha256.txt: the downloaded rdna2 tarball's sha256 equals the release's.
- setup-console-*.txt: setup.py says '[!] could not get a SHA-256 for strata-poly-linux-x64-hip-rdna2-e46c569f3d3b738d.tar.gz from GitHub (offline, rate limited, or not a
  release URL), so it was NOT verified.' That is because setup was pointed at the local, already verified copy (STRATA_POLY_PREBUILT_URL=<poly11-dir>/pkg), which is a
  folder, not a release URL. engine-vs-asset.txt shows the installed engine-poly/ is file-for-file identical to the verified tarball (465 files).
- package-check.txt: BUILD.json, strata-poly --help exit 2 (setup's poly_will_not_start() accepts 0 or 2; that function covers the CUDA tarball, so the same check was
  run by hand for HIP), 0 missing libraries (ldd), glibc 2.41, no strata-vision (BUILD.json vision none; setup: images off on AMD, so no vision smoke test is possible).
- card-check.txt: first load on the card: /health, the engine's load lines, a short chat at temperature 0 (answer 'ready'), error scan of the engine log (empty).
