"""Refresh the existing f100 release without regenerating its launchers from the f75 template.

Run on the Windows build host: python tools/refresh_f100_subnormal.py
The original ZIP is only replaced after both extracted-package selftests succeed.
Pass --skip-zero to build a separate f100-6mJ-dc5cm-skip-zero.zip from that base.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "win2012-msvc"
NAME = "f100-6mJ-dc5cm-subnormal"
ZIP = ROOT / "dist" / (NAME + ".zip")
REPLACEMENTS = {
    "uppe_thz_dc.exe": BUILD / "uppe_thz_dc.exe",
    "test_simulation_smoke.exe": BUILD / "tests" / "test_simulation_smoke.exe",
    "test_adaptive_simulation.exe": BUILD / "tests" / "test_adaptive_simulation.exe",
    **{f: ROOT / "tools" / f for f in ("ab_nl_ftz.ps1", "ab_nl_ftz.txt", "ab_skip_zero.txt",
                                       "bench_compare.py", "kw_spectrum.py")},
}
BASE = {
    "uppe_thz_dc.exe", "test_simulation_smoke.exe", "test_adaptive_simulation.exe",
    "N2.dat", "O2.dat", "README.txt", "run.bat", "resume.bat", "selftest.bat",
    "uppe_view.exe", "view.bat", "vcomp140.dll",
}
README = """THz nonlinear response: independent FTZ/DAZ experiment
------------------------------------------------------
UPPE_NL_FTZ is unset by default, including in run.bat and resume.bat.
Unset: inherit each worker's FP mode. Set to 0: force gradual underflow.
Set to 1: enable FTZ and DAZ only inside THz nonlinear_response. Both
overrides restore MXCSR before returning. Optical NL and Hankel are independent.
The first THz NL call reports actual worker modes; inherited need not mean off.

Optional diagnostics in cmd.exe (separate runs; disable both for timing):
  rem Per-stage timings for FFTs, Heun and each memcpy.
  set "UPPE_NL_PROFILE=1"
  rem Bitwise scans of all active rows; expensive on the full grid.
  set "UPPE_NL_DENORMAL_DIAG=1"
Set either variable to 0 or unset it to disable. The FFT MXCSR checks observe
the calling thread at the FFT boundary, not the library's internal arithmetic.
wall_s is elapsed NL time per RK stage; thread_s is summed over workers.
Sum mean_thread_s over phases (exclude the aggregate memcpy) for mean_measured_s. wall_minus_mean_s also
includes worker imbalance, unmeasured work and any enabled diagnostic scans.
For a step, sum each timing across its RK stages. The row counts are per
stage: ionized_rows counts final Ne > 0, photocurrent_rows counts rows with
any finite nonzero integrated J (the FFT uses dJ/dt). Copies between internal
buffers are in memcpy; preparation inside centered_backward is in ifft.
See ab_nl_ftz.txt for the isolated checkpoint A/B and results comparison.

Strict zero-plasma skip (THz NL only)
------------------------------------
Normal runs and resumes skip Heun and/or the plasma FFTs by default when
their respective discrete sources are identically zero. Set
UPPE_NL_SKIP_ZERO_PLASMA=0 to disable the skip, or 1 to enable it explicitly.
The inverse THz FFT and forward Kerr FFT still run for every row.
No new threshold, checkpoint format or change to the launchers.
See ab_skip_zero.txt for the two paired experiments on the compute server.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-zero", action="store_true", help="write a separate skip-zero release ZIP")
    args = parser.parse_args()
    release = "f100-6mJ-dc5cm-skip-zero" if args.skip_zero else NAME
    target = ZIP.with_name(release + ".zip")
    if os.name != "nt":
        raise SystemExit("Package selftest requires a Windows build host")
    cache = (BUILD / "CMakeCache.txt").read_text(encoding="utf-8")
    for key, value in (("UPPE_FOCUS_CM", r"100(?:\.0+)?"), ("UPPE_ZSIC_CM", r"24\.180*"),
                       ("UPPE_DC_PROFILE", "SINE_Z0"), ("UPPE_BACKEND", "MKL"),
                       ("MKL_LINK", "static"), ("MKL_THREADING", "sequential")):
        if not re.search(rf"^{key}:[^=\n]+={value}$", cache, re.M):
            raise SystemExit(f"Wrong f100 build configuration: {key}")
    expected = {}
    with tempfile.TemporaryDirectory(dir=ZIP.parent, prefix=".f100-") as tmp:
        tmp = Path(tmp)
        candidate = tmp / target.name
        with zipfile.ZipFile(ZIP) as src, zipfile.ZipFile(candidate, "w", zipfile.ZIP_DEFLATED) as dst:
            original = [e.filename.replace("\\", "/") for e in src.infolist() if not e.is_dir()]
            names = {f"{NAME}/{f}" for f in BASE}
            allowed = names | {f"{NAME}/{f}" for f in REPLACEMENTS}
            if not names <= set(original) <= allowed or len(original) != len(set(original)):
                raise ValueError("Unexpected original ZIP manifest")
            for entry in src.infolist():
                if entry.is_dir():
                    continue
                name = entry.filename.replace("\\", "/").split("/")[1]
                if name in REPLACEMENTS:
                    continue
                data = src.read(entry)
                if name == "README.txt":
                    base = data.split(README.splitlines()[0].encode(), 1)[0].rstrip()
                    data = base + b"\r\n\r\n" + README.replace("\n", "\r\n").encode("ascii")
                dst.writestr(f"{release}/{name}", data)
                expected[name] = hashlib.sha256(data).digest()
            for name, path in REPLACEMENTS.items():
                dst.write(path, f"{release}/{name}")
                expected[name] = hashlib.sha256(path.read_bytes()).digest()
        with zipfile.ZipFile(candidate) as z:
            z.extractall(tmp / "extract")
        package = tmp / "extract" / release
        actual = {f.name: hashlib.sha256(f.read_bytes()).digest() for f in package.iterdir()}
        if actual != expected:
            raise ValueError("Extracted candidate does not match the manifest or file hashes")
        for mode in ("0", "1"):
            env = dict(os.environ, UPPE_NL_FTZ=mode, UPPE_HANKEL_FTZ="1", UPPE_NL_PROFILE="0",
                       UPPE_NL_DENORMAL_DIAG="0")
            env.pop("UPPE_NL_SKIP_ZERO_PLASMA", None)  # exercise the shipped default, regardless of build host env
            print(f"Extracted candidate: selftest.bat with UPPE_NL_FTZ={mode}", flush=True)
            subprocess.run(["cmd.exe", "/d", "/c", "selftest.bat"], cwd=package, env=env, check=True)
        os.replace(candidate, target)
    print(f"{target.name}: SHA-256 {hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
