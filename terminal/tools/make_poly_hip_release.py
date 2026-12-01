"""Build and package ready-made Windows AMD HIP strata-poly zips, split by GPU family.

Each family archive stays well under GitHub's 2 GiB per-asset limit and carries the name
setup.py's get_poly_prebuilt_hip() looks up:

    strata-poly-windows-x64-hip-<family>-<src>.zip

where <src> is setup.source_hash(setup.ENGINE_SOURCES).  Run from terminal\\ on a clean
checkout of the release commit:

    python tools\\make_poly_hip_release.py OUT_DIR
    python tools\\make_poly_hip_release.py OUT_DIR --rocm-venv ..\\.rocm-win --families rdna4,rdna3

Build folders stay in OUT_DIR so subsequent runs reuse compiled objects.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
HIP_DIR = Path(__file__).resolve().parent / "hip"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HIP_DIR))

import setup  # noqa: E402
import package_windows as hip_pkg  # noqa: E402
from dll_closure import dll_closure  # noqa: E402
from strata_control import hipblaslt_tuning as ht  # noqa: E402

TWO_GIB = 2 * 1024**3


def _long_path(p: Path) -> Path:
    if os.name != "nt":
        return p
    s = os.path.normpath(os.path.abspath(str(p)))
    if s.startswith("\\\\?\\"):
        return Path(s)
    if s.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + s[2:])
    return Path("\\\\?\\" + s)


def resolve_crt_dir(vcvars: Path | None) -> Path:
    """Locate the MSVC x64 CRT redist directory, querying vcvars64.bat if VCToolsRedistDir is unset."""
    cdir = hip_pkg.crt_dir()
    if cdir is not None:
        return cdir
    if vcvars is not None:
        r = subprocess.run(
            ["cmd", "/V:ON", "/c", f'call "{vcvars}"{setup.vcvars_toolset(vcvars)} >nul && echo !VCToolsRedistDir!'],
            capture_output=True, text=True, check=False,
        )
        base = r.stdout.strip().splitlines()[-1].strip() if r.stdout.strip() else ""
        if base and base not in ("%VCToolsRedistDir%", "!VCToolsRedistDir!"):
            hits = sorted(Path(base, "x64").glob("Microsoft.VC*.CRT"))
            if hits:
                return hits[-1]
    sys.exit("VCToolsRedistDir could not be resolved: install Visual Studio C++ Build Tools (vcvars64.bat)")


def ensure_rocm_root(venv: Path, archs: list[str], rocm_ver: str) -> tuple[Path, str]:
    """Locate (or populate) AMD TheRock ROCm wheels in `venv` covering `archs`; returns (rocm_root, version)."""
    py = venv / "Scripts" / "python.exe"
    if not py.exists():
        print(f"Creating ROCm venv in {venv} ...")
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    rocm_sdk = [str(py), "-m", "rocm_sdk"]
    root: Path | None = None
    probe = subprocess.run(rocm_sdk + ["path", "--root"], capture_output=True, text=True, check=False)
    if probe.returncode == 0 and probe.stdout.strip():
        root = Path(probe.stdout.strip())
    have_ver = setup.rocm_win_version(venv)
    missing_kpack = [] if root is None else [
        a for a in archs if not (root / ".kpack" / f"blas_lib_{a}.kpack").exists()
    ]
    need_install = (
        root is None
        or not (root / "lib" / "llvm" / "bin" / "clang++.exe").exists()
        or bool(missing_kpack)
        or (have_ver is not None and have_ver != rocm_ver)
    )
    if need_install:
        extras = "libraries,devel" + "".join(f",device-{a}" for a in archs)
        print(f"Installing ROCm {rocm_ver} [{extras}] into {venv} ...")
        subprocess.run(
            [str(py), "-m", "pip", "install", "--disable-pip-version-check",
             "--index-url", setup.ROCM_WIN_INDEX, f"rocm[{extras}]=={rocm_ver}"],
            check=True,
        )
        subprocess.run(rocm_sdk + ["init"], check=True)
        got = subprocess.run(rocm_sdk + ["path", "--root"], capture_output=True, text=True, check=True).stdout.strip()
        root = Path(got)
        have_ver = setup.rocm_win_version(venv) or rocm_ver
    if root is None or not (root / "lib" / "llvm" / "bin" / "clang++.exe").exists():
        sys.exit(f"ROCm compiler missing under {root}")
    return root, have_ver or rocm_ver


def check_engine_sources_clean() -> None:
    parts = [str(setup.engine_src() / p) for p in setup.ENGINE_SOURCES]
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--ignored", "--", *parts],
        capture_output=True, text=True, check=True,
    ).stdout
    if dirty.strip():
        sys.exit("the engine sources are not those of a commit:\n" + dirty)


def parse_families(spec: str | None) -> list[str]:
    if not spec:
        return list(setup.POLY_HIP_FAMILIES)
    fams = [x.strip().lower() for x in re.split(r"[;, ]+", spec) if x.strip()]
    bad = [f for f in fams if f not in setup.POLY_HIP_FAMILIES]
    if bad:
        sys.exit(f"unknown family {', '.join(bad)}; valid: {', '.join(setup.POLY_HIP_FAMILIES)}")
    return list(dict.fromkeys(fams))


def default_rocm_venv() -> Path:
    for cand in (REPO_ROOT / setup.ROCM_WIN_VENV, ROOT / setup.ROCM_WIN_VENV):
        if (cand / "Scripts" / "python.exe").exists():
            return cand
    return REPO_ROOT / setup.ROCM_WIN_VENV


def build_family(fam: str, archs: list[str], out: Path, rocm_root: Path, vcvars: Path) -> Path:
    rocm = str(rocm_root).replace("\\", "/")
    bitcode = f"{rocm}/lib/llvm/amdgcn/bitcode"
    os.environ.update({"HIP_PLATFORM": "amd", "HIP_PATH": str(rocm_root), "ROCM_PATH": str(rocm_root)})
    os.environ["PATH"] = os.pathsep.join([
        str(rocm_root / "bin"),
        str(rocm_root / "lib" / "llvm" / "bin"),
        os.environ.get("PATH", ""),
    ])
    bdir = out / f"build-poly-hip-{fam}"
    bdir.mkdir(parents=True, exist_ok=True)
    defs = [
        "-DSTRATA_ENABLE_HIP=ON",
        "-DSTRATA_ENABLE_CUDA=OFF",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_PORTABLE=ON",
        "-DCMAKE_HIP_ARCHITECTURES=" + ";".join(archs),
        f"-DCMAKE_C_COMPILER={rocm}/lib/llvm/bin/clang.exe",
        f"-DCMAKE_CXX_COMPILER={rocm}/lib/llvm/bin/clang++.exe",
        f"-DCMAKE_HIP_COMPILER={rocm}/lib/llvm/bin/clang++.exe",
        f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm}",
        f"-DCMAKE_PREFIX_PATH={rocm}",
        f'-DCMAKE_HIP_FLAGS=--rocm-path="{rocm}" --rocm-device-lib-path="{bitcode}"',
        *setup.ggml_defs(setup.llama_override()),
    ]
    setup.cmake_build(setup.engine_src(), bdir, "strata-poly", defs, vcvars, bdir / "build.bat")
    exe = bdir / setup.POLY_EXE
    if not exe.is_file():
        sys.exit(f"missing built binary {exe}")
    return exe


def package_family(
    fam: str,
    archs: list[str],
    exe: Path,
    rocm_root: Path,
    rocm_ver: str,
    cdir: Path,
    src: str,
    out: Path,
) -> Path:
    rbin = rocm_root / "bin"
    objdump = rocm_root / "lib" / "llvm" / "bin" / "llvm-objdump.exe"
    stage = out / f"stage-poly-hip-{fam}"
    shutil.rmtree(_long_path(stage), ignore_errors=True)
    (stage / "rocm" / "bin").mkdir(parents=True)

    shutil.copy2(exe, stage / setup.POLY_EXE)

    # ROCm DLL closure imported by strata-poly.exe (direct + delay-imported) + amd_comgr.dll
    rocm_dlls = {p.name.lower(): p for p in rbin.glob("*.dll")}
    need: list[str] = []
    todo: list[Path] = [stage / setup.POLY_EXE] + [rbin / d for d in hip_pkg.DYNAMIC if (rbin / d).is_file()]
    crt: set[str] = set()
    while todo:
        f = todo.pop()
        for name in hip_pkg.imports(objdump, f):
            low = name.lower()
            if low in hip_pkg.CRT:
                crt.add(low)
            elif low in rocm_dlls and low not in need:
                need.append(low)
                todo.append(rocm_dlls[low])
    for d in hip_pkg.DYNAMIC:
        if d in rocm_dlls and d not in need:
            need.append(d)
    for d in sorted(need):
        shutil.copy2(rocm_dlls[d], stage / "rocm" / "bin" / rocm_dlls[d].name)
    for d in sorted(crt):
        if (cdir / d).is_file():
            shutil.copy2(cdir / d, stage / "rocm" / "bin" / d)
            shutil.copy2(cdir / d, stage / d)

    # Place amdhip64_*.dll, amd_comgr*.dll, and their PE closure beside strata-poly.exe (ahead of System32)
    roots = sorted(
        f.name for pat in ("amdhip64_*.dll", "amd_comgr*.dll") for f in (stage / "rocm" / "bin").glob(pat)
    )
    for name in dll_closure(stage / "rocm" / "bin", roots):
        shutil.copy2(stage / "rocm" / "bin" / name, stage / name)

    # rocBLAS & hipBLASLt kernel libraries filtered to this family's archs
    lib = stage / "rocm" / "bin" / "rocblas" / "library"
    lib.mkdir(parents=True)
    for f in (rbin / "rocblas" / "library").iterdir():
        m = re.search(r"gfx[0-9a-f]+", f.name)
        if m is None or m.group() in archs:
            if f.is_dir():
                shutil.copytree(_long_path(f), _long_path(lib / f.name))
            else:
                shutil.copy2(_long_path(f), _long_path(lib / f.name))

    lt_src = rbin / "hipblaslt" / "library"
    if lt_src.is_dir():
        lt_dst = stage / "rocm" / "bin" / "hipblaslt" / "library"
        for f in lt_src.iterdir():
            if f.is_dir():
                if f.name in archs:
                    shutil.copytree(_long_path(f), _long_path(lt_dst / f.name))
            else:
                m = re.search(r"gfx[0-9a-f]+", f.name)
                if m is None or m.group() in archs:
                    lt_dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(_long_path(f), _long_path(lt_dst / f.name))

    # rocBLAS device code (.kpack) for this family's archs
    kp = stage / "rocm" / ".kpack"
    kp.mkdir()
    kpack_src = rocm_root / ".kpack"
    for arch in archs:
        for k in hip_pkg.KPACKS:
            f = kpack_src / f"{k}_{arch}.kpack"
            if not f.exists():
                sys.exit(f"missing {f}: install the rocm-sdk-device-{arch} wheel and run rocm-sdk init")
            shutil.copy2(f, kp / f.name)

    # Licenses and NOTICE
    lic = stage / "rocm" / "licenses"
    lic.mkdir()
    for comp in hip_pkg.LICENSES:
        for f in (rocm_root / "share" / "doc" / comp).glob("LICENSE*"):
            shutil.copy2(f, lic / f"{comp}-{f.name}")
    shipped = sorted(p.name for p in (stage / "rocm" / "bin").glob("*.dll"))
    (lic / "NOTICE.txt").write_text(
        hip_pkg.NOTICE.format(rocm=rocm_ver, dlls="\n".join("  " + d for d in shipped)),
        encoding="utf-8",
    )

    # hipBLASLt version & tuning tables
    hlv = setup.hipblaslt_version([str(rbin)])
    meta = {
        "source": "release-hip",
        "backend": "hip",
        "platform": "windows-x64",
        "family": fam,
        "version": setup.source_version(),
        "archs": list(archs),
        "rocm": rocm_ver,
        "hipblaslt_version": hlv,
        "vision": "none",
        "lib_dirs": ["rocm/bin"],
        "src": src,
        "portable": True,
    }
    (stage / "BUILD.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    tables = ht.stage_tables(stage, archs, hlv, ROOT / "tools" / "hip") if hlv else []
    print(f"  [{fam}] hipBLASLt tuning tables: {', '.join(tables) or 'none'}")

    asset = f"strata-poly-windows-x64-hip-{fam}-{src}.zip"
    z = out / asset
    z.unlink(missing_ok=True)
    stage_lp = _long_path(stage)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as f:
        for p in sorted(stage_lp.rglob("*")):
            if p.is_file():
                f.write(p, p.relative_to(stage_lp).as_posix())

    size_b = z.stat().st_size
    sha = hashlib.sha256()
    with z.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha.update(chunk)
    print(f"{z}\n  {size_b:,} bytes ({size_b / 2**20:.1f} MiB), sha256 {sha.hexdigest()}")
    if size_b >= TWO_GIB:
        print(f"WARNING: {z.name} exceeds GitHub's 2 GiB per-asset limit!", file=sys.stderr)
    return z


def main(argv: list[str] | None = None) -> int:
    if not setup.WIN:
        sys.exit("make_poly_hip_release.py builds Windows AMD HIP packages and must run on Windows")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path, help="directory for build folders and output family zips")
    ap.add_argument("--rocm-venv", type=Path, default=None, help="path to TheRock ROCm Python venv (default: .rocm-win)")
    ap.add_argument("--families", default=None, help="comma-separated subset of families (default: all 5)")
    ap.add_argument("--rocm-version", default=None, help=f"ROCm wheel version (default: venv version or {setup.ROCM_WIN_VERSION})")
    a = ap.parse_args(argv)

    check_engine_sources_clean()
    families = parse_families(a.families)
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    venv = (a.rocm_venv.resolve() if a.rocm_venv else default_rocm_venv())
    rocm_ver = a.rocm_version or setup.rocm_win_version(venv) or setup.ROCM_WIN_VERSION
    all_archs = list(dict.fromkeys(arch for fam in families for arch in setup.POLY_HIP_FAMILIES[fam]))

    vcvars = setup.find_vcvars()
    if vcvars is None:
        sys.exit("Visual Studio C++ Build Tools (vcvars64.bat) were not found")
    cdir = resolve_crt_dir(vcvars)
    rocm_root, rocm_ver = ensure_rocm_root(venv, all_archs, rocm_ver)
    src = setup.source_hash(setup.ENGINE_SOURCES)
    print(f"Building Windows HIP strata-poly release: src={src}, rocm={rocm_ver}, families={', '.join(families)}")

    built: list[Path] = []
    for fam in families:
        archs = list(setup.POLY_HIP_FAMILIES[fam])
        print(f"\n=== [{fam}] {', '.join(archs)} ===")
        exe = build_family(fam, archs, out, rocm_root, vcvars)
        built.append(package_family(fam, archs, exe, rocm_root, rocm_ver, cdir, src, out))

    print(f"\nPackaged {len(built)} Windows HIP family zip(s) in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
