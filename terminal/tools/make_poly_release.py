"""The ready-made strata-poly for Windows: strata-poly.exe and the image encoder strata-vision.exe, built for other
PCs (STRATA_PORTABLE: the CPU code for AVX2, the MSVC runtime linked in) and for every card from RTX 20 to RTX 50
with CUDA 13.0, the version of the CUDA libraries setup.py installs from pip.  They are zipped with a BUILD.json under
the name setup.py asks the latest release for (poly_asset()), which carries the source_hash() of their source.  The
same definitions as setup's own build (build_engine_poly()): no llama.cpp unless STRATA_GGML_DIR names one.

Run it from terminal\\ on a clean checkout of the commit the release is made from, with setup's Python:

    .venv\\Scripts\\python.exe tools\\make_poly_release.py OUT_DIR [--reuse-build]

and upload OUT_DIR\\strata-poly-windows-x64-<source>.zip to that release.  setup.py checks the download against the
SHA-256 GitHub publishes for the asset.  By default build-poly is wiped before compiling so a release zip never links
stale incremental objects from an earlier header layout (#439, #448, #492); pass --reuse-build for local iteration."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

ARCHS = [75, 80, 86, 89, 120]   # RTX 20, A100 and A-series, RTX 30, RTX 40, RTX 50


def prepare_poly_build_dir(poly: Path, reuse_build: bool) -> None:
    """Clean build-poly by default before a release build so stale incremental objects cannot be linked."""
    if not reuse_build and poly.exists():
        shutil.rmtree(poly)
    poly.mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path, help="output directory for build folders and release zip")
    ap.add_argument("--reuse-build", action="store_true",
                    help="keep an existing build-poly directory instead of doing a clean release compile")
    args = ap.parse_args(argv)
    if not setup.WIN:
        sys.exit(__doc__)
    out = args.out_dir.resolve()
    # the hash covers every file under these paths (source_hash(): tools/ under terminal\, the rest under the engine's
    # tree), so a file git does not have would name a source no clone has
    parts = [str((ROOT if p.startswith("tools/") else setup.engine_src()) / p) for p in (*setup.ENGINE_SOURCES, *setup.VISION_SOURCES)]
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--ignored", "--", *parts],
                           capture_output=True, text=True).stdout
    if dirty.strip():
        sys.exit("the engine sources are not those of a commit:\n" + dirty)
    nvcc, cuda_v = setup.find_nvcc()
    if cuda_v != (13, 0):
        sys.exit(f"CUDA 13.0's nvcc is needed (pip's libraries are 13.0); found {cuda_v}")
    vcvars = setup.find_vcvars(cuda_v)
    defs = ["-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(f"{a}-real" for a in ARCHS), f"-DCMAKE_CUDA_COMPILER={nvcc}",
            *setup.toolkit_root_defs(nvcc), "-DSTRATA_PORTABLE=ON"]
    poly, vis = out / "build-poly", out / "build-vision"   # GBs of CUDA objects for five cards: on OUT_DIR's disk
    prepare_poly_build_dir(poly, reuse_build=args.reuse_build)
    vis.mkdir(parents=True, exist_ok=True)
    setup.cmake_build(setup.engine_src(), poly, "strata-poly", ["-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_BUILD_TESTS=OFF",
                                                                *setup.ggml_defs(setup.llama_override()), *defs], vcvars, poly / "build.bat")
    setup.cmake_build(ROOT / "tools" / "vision", vis, "strata-vision", ["-DSTRATA_VISION_CUDA=ON", *defs], vcvars, vis / "build.bat")
    # Sanity-check that the built binary launches cleanly before packaging it for release.
    chk = subprocess.run([str(poly / setup.POLY_EXE), "--help"], capture_output=True, text=True)
    if chk.returncode != 0:
        sys.exit(f"{poly / setup.POLY_EXE} --help failed (exit {chk.returncode}):\n{chk.stderr}")
    src = setup.source_hash(setup.ENGINE_SOURCES)
    meta = {"source": "release", "version": setup.source_version(), "archs": ARCHS, "cuda": f"{cuda_v[0]}.{cuda_v[1]}",
            "src": src, "vision": "gpu", "vision_src": setup.source_hash(setup.VISION_SOURCES)}
    out.mkdir(parents=True, exist_ok=True)
    z = out / setup.poly_asset()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.write(poly / setup.POLY_EXE, setup.POLY_EXE)
        f.write(vis / "bin" / setup.VEXE, setup.VEXE)
        f.writestr("BUILD.json", json.dumps(meta, indent=1))
    print(f"{z}\n  {z.stat().st_size:,} bytes, sha256 {hashlib.sha256(z.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
