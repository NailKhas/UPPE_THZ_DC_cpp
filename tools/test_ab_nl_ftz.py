"""Standalone script tests: python -B tools/test_ab_nl_ftz.py (no solver/CMake)."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import bench_compare as bc
import kw_spectrum as kw

TOOLS = Path(__file__).resolve().parent
LD = 2 * 3.1415926536 / 800e-7 * (.3 * (1 - 24.18 / 100))**2


def checkpoint(path, iz, prev, end, version=10, value=1.):
    h = np.zeros(1, bc.HEADERS[version])
    for k, v in dict(magic=b"UPPECKPT", version=version, nt_all=1048576, nR_first=14000, nR_opt=6000,
                     nR_THz=15000, dc_profile=5, stage=1, iz=iz, z=end/LD, Imax=1., nO=2, nT=2,
                     prev_z_cm=prev, kw_next=int(prev >= 85), prev_de=1., qe=2., focus=100., zsic=24.18, energy=.006,
                     thz_start=84., dc_z_ref=92.05).items():
        h[k] = v
    if version >= 9:
        h["nR_active"] = h["nR_reference"] = 6000
    if version >= 10:
        h["ne_dz_max"] = 2.2e14
    payload = h.tobytes() + np.array([value, 1j, 1e-310j, 0], dtype="<c16").tobytes()
    checksum = 0xcbf29ce484222325
    for v in np.frombuffer(payload, dtype="<u8"):
        checksum = ((checksum ^ int(v)) * 0x100000001b3) & ((1 << 64)-1)
    path.write_bytes(payload + checksum.to_bytes(8, "little"))


def spectrum(path, z, v):
    h = np.array([(kw.MAGIC, 2, 3, z, 3e-14, .2, 3e10)], dtype=kw.HEADER)
    with path.open("wb") as stream:
        h.tofile(stream)
        np.array([.5, 2, 30, 2, 10, 300, .5, 1.], dtype="<f8").tofile(stream)
        np.array([[1., 1e-38*v, 3], [4, 5, 6]], dtype="<f4").tofile(stream)


def fixture(path, length, faster=False, legacy=False):
    res = path / "res"
    res.mkdir(parents=True)
    new = [84.99, 85.032, 85.08][:length]
    all_z = [84.9, *new]
    for name, cols in bc.SERIES.items():
        if legacy and name not in ("Imax", "Energy", "Nemax", "Den"):
            continue
        rows = [[z] + list(range(1, 1+len(cols))) for z in all_z]
        np.savetxt(res / (name+".dat"), rows)
    log = ["NL FTZ/DAZ: requested=0, threads=40"]
    for step, z in enumerate(new, 1):
        log.extend([f"Step {step}", f" {z:.7g} Imax = 1"])
        if not legacy:
            log.append("phases hnkT 2 hnkO 1 nl {} fft 1 lin 2 io 0 R_nl 10".format(2 if faster else 4))
        log.append(f"step time {999 if step==1 else 4 if faster else 8} s")
    (path / "log.txt").write_text("\n".join(log))
    checkpoint(path / "out.bin", length+1, new[-1], 85.13 if length == 3 else 85.032,
               8 if legacy else 10, 2 if faster else 1)
    if not legacy:
        # A historical snapshot at the same centi-cm as the first new plane is not new.
        (path/"resume-info.txt").write_text("1 0 1\n")
        (res/"snapshots.txt").write_text("8499\n" + ("8503\n" if length == 3 else ""))
    if length == 3 and not legacy:
        for folder in ("Ne", "Fl", "kw_THz"):
            (res/folder).mkdir()
        for folder in ("Ne", "Fl"):
            np.savetxt(res/folder/"Z8503.dat", [[.1, 1.], [1., 1e-300]])
        spectrum(res/"kw_THz"/"Z8503.kwb", 85.032, 2 if faster else 1)


class Analysis(unittest.TestCase):
    def test_native_layout_and_truncation(self):
        self.assertEqual([v.itemsize for v in bc.HEADERS.values()], [176, 232, 248])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"out.bin"
            for v in (8, 9, 10):
                checkpoint(p, 84, 84.9, 85., v)
                h, x, y = bc.read_fields(p)
                self.assertEqual((h["iz"], x[1], y[0]), (84, 1j, 1e-310j))
                del x, y
            p.write_bytes(p.read_bytes()[:-1])
            with self.assertRaisesRegex(RuntimeError, "size"):
                bc.read_fields(p)

    def test_scaled_fields(self):
        for val in (1e-310, 1e290, np.nextafter(0., 1.)):
            a = np.array([complex(val,val), complex(-val,val)])
            ref, err, rel, _, peak_rel = bc.field_diff(a, a*0).values()
            self.assertEqual(rel, 1)
            self.assertEqual(peak_rel, 1)
            self.assertEqual(err, ref)
            self.assertEqual(err, 2*val)
        a = np.array([0.])
        self.assertEqual(bc.field_diff(a, a+1e-320).values()[1:3], (1e-320, None))
        with self.assertRaisesRegex(ValueError, "NaN"):
            bc.field_diff(a, a+np.nan)

    def test_end_to_end_and_divergence(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for label, length in (("off",3),("on",3),("inherited",1)):
                fixture(d/label, length, faster=label=="on")
            cmd = [sys.executable, "-B", str(TOOLS/"bench_compare.py"), "off=off", "on=on", "--server",
                   "--control", "inherited", "--out", "summary.md"]
            subprocess.run(cmd, cwd=td, capture_output=True, check=True)
            text = (d/"summary.md").read_text()
            for expected in ("2 timed paired steps", "| nl | 2 | 2 | 2 | 2 | 2 | 2 |", "Warm-up only",
                             "Z8503.kwb", "propagating integral".capitalize(), "Plasma/qe (cumulative)",
                             "Ne/Z8503.dat", "E_T", "Shorter control"):
                self.assertIn(expected, text)
            # Missing a scheduled spectrum must fail even when both directories lack it.
            for r in ("off","on"):
                (d/r/"res/kw_THz/Z8503.kwb").unlink()
            fail = subprocess.run(cmd, cwd=td, capture_output=True, text=True)
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("Z8503.kwb", fail.stderr)
            p = d/"on/res/Imax.dat"
            a = np.loadtxt(p)
            a[-2, 0] += 1e-8  # hidden by stdout's 7-digit z
            np.savetxt(p, a)
            fail = subprocess.run(cmd, cwd=td, capture_output=True, text=True)
            self.assertIn("diverged", fail.stderr)

    def test_legacy_cli(self):
        with tempfile.TemporaryDirectory() as td:
            fixture(Path(td)/"A", 3, legacy=True)
            fixture(Path(td)/"B", 3, legacy=True)
            p = subprocess.run([sys.executable, "-B", str(TOOLS/"bench_compare.py"),
                                "A base=A", "B nl-eps 0=B"], cwd=td, capture_output=True, text=True, check=True)
            self.assertIn("2 timed paired steps", p.stdout)
            self.assertIn("Plasma: not available", p.stdout)


# Native child test double (not a solver): exercises Win32 quoting, working directory,
# inherited environment, real exit 75, stderr/stdout, and absolute step handling.
STUB = r'''
using System;
using System.IO;
class Stub {
 static int Main(string[] a) {
   Console.WriteLine(" Threads: 40 (40 by processor group), pinned to physical cores");
   if(Array.IndexOf(a,"--threads-info") >= 0) return 0;
   Func<string,string> arg = k => a[Array.IndexOf(a,k)+1];
   Func<string,string> env = Environment.GetEnvironmentVariable;
   if(env("UPPE_HANKEL_FTZ")!="1" || env("UPPE_NL_PROFILE")!=null || env("UPPE_NL_DENORMAL_DIAG")!=null ||
      arg("--threads")!="40" || arg("--affinity")!="cores" || arg("--thz-radius-mm")!="22.5" ||
      arg("--ne-dz-max")!="2.2e14" || !File.Exists("N2.dat")) return 21;
   var mode=env("UPPE_NL_FTZ")??"inherited";
   var dir=arg("--out-dir");
   if(Path.GetFileName(dir)!=(mode=="0"?"off":mode=="1"?"on":"inherited")) return 22;
   var bytes=File.ReadAllBytes(arg("--resume"));
   try { using(var f=File.Open(arg("--resume"),FileMode.Open,FileAccess.Write)){} return 23; }
   catch(IOException) {}
   File.AppendAllText(Path.Combine(dir,"res","Imax.dat"), "test-only suffix");
   BitConverter.GetBytes(long.Parse(arg("--max-steps"))).CopyTo(bytes,40);
   File.WriteAllBytes(arg("--checkpoint"), bytes);
   int n = mode=="0"?0:40;
   Console.WriteLine(" NL FTZ/DAZ: requested={0}, threads=40",mode);
   Console.WriteLine(" NL MXCSR active: ftz={0}/40 daz={0}/40 underflow_mask=40/40",n);
   Console.WriteLine(" NL MXCSR restored: 40/40");
   Console.Error.WriteLine("separate stderr"); return 75;
 }
}'''


@unittest.skipUnless(os.name == "nt", "Windows PowerShell runner")
class WindowsRunner(unittest.TestCase):
    def test_three_native_processes(self):
        csc = Path(os.environ["SystemRoot"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        with tempfile.TemporaryDirectory(prefix="FTZ path ") as td:
            d = Path(td)
            (d/"stub.cs").write_text(STUB)
            subprocess.run([str(csc), "/nologo", "/out:uppe_thz_dc.exe", "stub.cs"], cwd=d, check=True)
            fixture(d/"frozen", 3)
            ck = d/"frozen/out.bin"
            digest = hashlib.sha256(ck.read_bytes()).digest()
            for f in ("N2.dat","O2.dat"):
                (d/f).touch()
            env = dict(os.environ, UPPE_NL_PROFILE="1", UPPE_NL_DENORMAL_DIAG="1", UPPE_NL_FTZ="invalid")
            cmd = ["powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File", str(TOOLS/"ab_nl_ftz.ps1"),
                   "-Package",td,"-Checkpoint",str(ck),"-SourceOut",str(d/"frozen"),"-Work",str(d/"ab run"),
                   "-Steps","5","-Reverse"]
            def invoke():
                return subprocess.run(cmd, capture_output=True, cwd=d, env=env)
            p = invoke()
            self.assertEqual(p.returncode, 0, (p.stdout,p.stderr))
            self.assertLess(p.stdout.index(b"on :"), p.stdout.index(b"off :"))
            self.assertEqual(hashlib.sha256(ck.read_bytes()).digest(), digest)
            for label, stop in (("off",9),("on",9),("inherited",5)):
                run = d/"ab run"/label
                self.assertEqual(bc.read_fields(run/"out.bin")[0]["iz"], stop)
                self.assertIn("separate stderr", (run/"stderr.txt").read_text())
                self.assertFalse((run/"res/kw_THz/Z8503.kwb").exists())
            self.assertNotEqual(invoke().returncode, 0)  # refuses reuse
            cmd[cmd.index(str(d/"ab run"))] = str(d/"another")
            (d/"frozen/res/Imax.dat").write_text("85.08 999 2\n")
            self.assertNotEqual(invoke().returncode, 0)  # mismatched source history


if __name__ == "__main__":
    unittest.main(verbosity=2)
