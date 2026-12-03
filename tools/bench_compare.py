"""Compare resumes on paired steps/planes. The first label=directory is the reference.

Each directory contains log.txt, out.bin and res/. See ab_nl_ftz.txt for the f100 protocol.
"""
from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

CKPT_V8 = np.dtype(
    [("magic", "S8"), ("version", "<i4"), ("nt_all", "<i4"), ("nR_first", "<i4"), ("nR_opt", "<i4"),
     ("nR_THz", "<i4"), ("dc_profile", "<i4"), ("stage", "<i4"), ("kw_next", "<i4"), ("iz", "<i8"),
     ("clamped_total", "<i8"), ("z", "<f8"), ("z_flag", "<f8"), ("Imax", "<f8"), ("nO", "<u8"), ("nT", "<u8"),
     ("focus", "<f8"), ("zsic", "<f8"), ("energy", "<f8"), ("radius_cm", "<f8"), ("thz_start", "<f8"),
     ("dc_z_ref", "<f8"), ("prev_z_cm", "<f8"), ("prev_de", "<f8"), ("qe", "<f8"), ("kw_hash", "<u8")]
)
CKPT_V9 = np.dtype(
    CKPT_V8.descr
    + [("nR_reference", "<i4"), ("nR_active", "<i4"), ("radial_generation", "<i4"),
       ("radial_stable_count", "<i4"), ("radial_field_lost", "<i4"), ("reserved", "<i4", (3,)),
       ("radial_last_remesh_z_cm", "<f8"), ("radial_previous_z_cm", "<f8"),
       ("radial_previous_field_radius_mm", "<f8")]
)
CKPT_V10 = np.dtype(CKPT_V9.descr + [("ne_peak", "<f8"), ("ne_dz_max", "<f8")])
HEADERS = {8: CKPT_V8, 9: CKPT_V9, 10: CKPT_V10}
SERIES = {"Imax": ("Imax", "I_axis"), "Energy": ("Energy",), "Nemax": ("Ne_max/N0",),
          "Den": ("Den",), "Plasma": ("de/cm", "qe (cumulative)", "Ne_max/cm3", "Imax W/cm2"),
          "DC": ("RK1 kV/cm", "RK2 kV/cm"), "IonFront": ("t_peak fs", "peak/fs")}
PHASES = ("hnkT", "hnkO", "nl", "fft", "lin", "io")
CHUNK = 1 << 19
Z_ATOL = 1e-10  # cm; absolute only, not a physics tolerance


def read_fields(path: Path):
    """Header and read-only memmaps of E_O and E_T of a checkpoint."""
    with path.open("rb") as f:
        prefix = f.read(12)
    if len(prefix) != 12 or prefix[:8] != b"UPPECKPT":
        raise RuntimeError(f"{path}: not a checkpoint")
    version = int.from_bytes(prefix[8:12], "little", signed=True)
    dtype = HEADERS.get(version)
    if dtype is None:
        raise RuntimeError(f"{path}: unsupported checkpoint version {version}")
    h = np.fromfile(path, dtype=dtype, count=1)
    if h.size != 1 or h["magic"][0] != b"UPPECKPT":
        raise RuntimeError(f"{path}: not a checkpoint")
    nO, nT = int(h["nO"][0]), int(h["nT"][0])
    off = dtype.itemsize
    if path.stat().st_size != off + 16 * (nO + nT) + 8:
        raise RuntimeError(f"{path}: size does not match the header")
    def field(offset, n):
        return np.memmap(path, dtype="<c16", mode="r", offset=offset, shape=(n,)) if n else np.empty(0, "<c16")
    E_O = field(off, nO)
    E_T = field(off + 16 * nO, nT)
    return h[0], E_O, E_T


def require(ok, message):
    if not ok:
        raise ValueError(message)


def aligned(a, b, where, tol=Z_ATOL):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape, f"{where}: shape mismatch {a.shape} vs {b.shape}")
    require(np.isfinite(a).all() and np.isfinite(b).all(), f"{where}: nonfinite coordinates")
    bad = np.flatnonzero(~np.isclose(a, b, atol=tol, rtol=0))
    if bad.size:
        i = bad[0]
        raise ValueError(f"{where}: diverged at entry {i}: {a.flat[i]:.17g} vs {b.flat[i]:.17g}")


def fmt(value):
    return "n/a" if value is None else f"{value:.8g}"


class Norm:
    """Block power-of-two scaling before squaring real/imaginary components; shared exponent across blocks."""
    def __init__(self):
        self.exp = None
        self.length = self.peak = 0.

    def add(self, a, shift=0):
        peak = np.max(np.abs(a.real), initial=0.)
        if np.iscomplexobj(a):
            peak = max(peak, np.max(np.abs(a.imag), initial=0.))
        if not peak:
            return
        e = math.frexp(peak)[1]
        # Underflow here can only discard terms negligible relative to the largest component.
        reals = np.ldexp(a.real, -e)
        squares = np.square(reals).sum()
        if np.iscomplexobj(a):
            imags = np.ldexp(a.imag, -e)
            squares += np.square(imags).sum()
            peak = np.hypot(reals, imags).max()
        else:
            peak = math.ldexp(peak, -e)
        e += shift
        new = e if self.exp is None else max(e, self.exp)
        old_scale = 0. if self.exp is None else math.ldexp(1., self.exp - new)
        self.length = math.hypot(self.length * old_scale, math.ldexp(math.sqrt(squares), e - new))
        self.peak = max(self.peak * old_scale, math.ldexp(peak, e - new))
        self.exp = new

    def value(self, key="length", denominator=None):
        d, e = 1., 0
        if denominator is not None:
            if denominator.exp is None:
                return None
            d, e = getattr(denominator, key), denominator.exp
        try:
            return math.ldexp(getattr(self, key) / d, (self.exp or 0) - e)
        except OverflowError:
            return math.inf


class Difference:
    def __init__(self):
        self.ref, self.err = Norm(), Norm()

    def add(self, x, y):
        require(np.isfinite(x).all() and np.isfinite(y).all(), "NaN/Inf in compared values")
        self.ref.add(x)
        with np.errstate(over="ignore"):
            delta = y - x
        if np.isfinite(delta).all():
            self.err.add(delta)
        else:  # Opposite finite doubles near DBL_MAX: defer the factor 2.
            self.err.add(y * .5 - x * .5, shift=1)

    def values(self):
        return (self.ref.value(), self.err.value(), self.err.value(denominator=self.ref),
                self.err.value("peak"), self.err.value("peak", self.ref))


def field_diff(a, b):
    require(a.shape == b.shape, "fields on different grids; no interpolation performed")
    diff = Difference()
    for i in range(0, a.size, CHUNK):
        diff.add(a[i:i + CHUNK], b[i:i + CHUNK])
    return diff


def parse_log(path):
    """Commit a Step record ONLY at 'step time'; printed iz and z are pre-advance."""
    steps, current, modes = [], None, []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if re.fullmatch(r"Step \d+", line):
            require(current is None, f"{path}: incomplete step before {line}")
            current = {"iz": int(line.split()[1])}
        elif line.startswith(("NL FTZ/DAZ:", "NL MXCSR ")):
            modes.append(line)
        elif current is not None:
            if " Imax = " in line:
                current["log_z"] = float(line.split()[0])
            elif line.startswith("phases "):
                t = line.split()
                for p in (*PHASES, "R_nl"):
                    current[p] = float(t[t.index(p) + 1])
                    require(math.isfinite(current[p]) and current[p] >= 0, f"{path}: invalid phase {line}")
            elif line.startswith("step time "):
                current["step"] = float(line.split()[2])
                require(math.isfinite(current["step"]) and current["step"] >= 0, f"{path}: invalid step time")
                steps.append(current)
                current = None
    require(steps and current is None, f"{path}: empty or incomplete step sequence")
    return steps, modes


def read_table(path, cols):
    if not path.stat().st_size:
        return np.empty((0, cols))
    t = np.loadtxt(path, ndmin=2)
    require(t.shape[1] == cols and np.isfinite(t).all(), f"{path}: expected {cols} finite columns")
    return t


class Run:
    def __init__(self, path, server):
        self.path, self.res = path, path / "res"
        self.h, self.opt, self.thz = read_fields(path / "out.bin")
        self.steps, self.modes = parse_log(path / "log.txt")
        self.ids = [s["iz"] for s in self.steps]
        require(self.ids[-1]+1 == self.h["iz"] and all(b == a+1 for a,b in zip(self.ids, self.ids[1:])),
                f"{path}: log/checkpoint step mismatch")
        for key in ("z", "Imax", "qe", "prev_de", "prev_z_cm", "ne_peak", "ne_dz_max"):
            if key in self.h.dtype.names:
                require(np.isfinite(self.h[key]), f"{path}: nonfinite checkpoint {key}")
        imax = read_table(self.res / "Imax.dat", 3)
        require(len(imax) >= len(self.steps), f"{path}: missing scalar history")
        self.z = imax[-len(self.steps):, 0]
        require(np.all(np.diff(self.z) > 0), f"{path}: non-increasing z")
        # stdout prints a float cast to 7 significant digits. Use the appended FP64 z for pairing.
        for s, z in zip(self.steps, self.z):
            require("log_z" in s and math.isclose(s["log_z"], z, rel_tol=7e-7, abs_tol=1e-12),
                    f"{path}: log/scalar z inconsistent at step {s['iz']}")
        aligned(self.z[-1], self.h["prev_z_cm"], f"{path}: final scalar/checkpoint z")
        if server:
            require(len(imax) <= self.h["iz"] and all("nl" in s and s["R_nl"] > 0 for s in self.steps),
                    f"{path}: incomplete f100 history or missing phase diagnostics")
            require(self.modes and self.h["stage"] == 1, f"{path}: not a THz NL FTZ run")
        self.previous_z = imax[-len(self.steps)-1, 0] if len(imax) > len(self.steps) else -math.inf
        self.kw_cursor, self.old_snaps = None, 0
        meta = path / "resume-info.txt"
        if meta.is_file():
            start, self.kw_cursor, self.old_snaps = map(int, meta.read_text().split())
            require(start == self.ids[0] and 0 <= self.kw_cursor <= 21 and self.old_snaps >= 0,
                    f"{meta}: invalid resume cursors")

    def interval(self, table, n=None):
        """Only newly computed diagnostics; never dilute errors with copied history."""
        z = self.z if n is None else self.z[:n]
        return table[(table[:, 0] >= z[0]) & (table[:, 0] <= z[-1])]

    def positions(self, n):
        return {int(z * 100) for z in self.z[:n]}


def pair(ref, run, prefix=False):
    n = len(run.steps)
    require(run.ids == (ref.ids[:n] if prefix else ref.ids), "unpaired absolute step numbers")
    aligned(ref.z[:n], run.z, f"{run.path}: step z_cm starting at iz={run.ids[0]}")
    same_end = n == len(ref.steps)
    for key in ("stage", "nt_all", "nR_opt", "nR_THz", "nR_first", "nO", "nT", "focus", "zsic",
                "radius_cm", "dc_profile", "dc_z_ref", "energy", "thz_start", "kw_hash"):
        require(ref.h[key] == run.h[key], f"{run.path}: incompatible checkpoint {key}")
    # Header z is normalized. Same grid/focus/z0 => same Ldifr for these builds.
    ldifr = 2 * 3.1415926536 / 800e-7 * (.3 * (1 - ref.h["zsic"] / ref.h["focus"])) ** 2
    aligned(ref.h["z"] * ldifr if same_end else ref.z[n], run.h["z"] * ldifr, "post-step checkpoint z_cm")
    if same_end:
        require(ref.h["kw_next"] == run.h["kw_next"], "divergent kw schedule")
    return n


def markdown(lines, columns, rows):
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "---|" * len(columns))
    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")


def timings(lines, label, run, ref):
    body = run.steps[1:]
    lines.extend(["", f"### {label}: {len(body)} timed paired steps (first excluded)", ""])
    if not body:
        lines.append("Warm-up only; no timing estimate.")
        return
    rows = []
    for p in ("step", "nl", "hnkO", "hnkT", "R_nl", "nl/R_nl", "fft", "lin", "io"):
        def values(steps):
            if p == "nl/R_nl":
                return [s["nl"] / s["R_nl"] for s in steps if s.get("R_nl", 0) > 0]
            return [s[p] for s in steps if p in s]
        v = values(body)
        if not v:  # old base binaries do not emit phases
            continue
        require(len(v) == len(body), f"{label}: missing {p} for some paired steps")
        med = statistics.median(v)
        baseline = values(ref.steps[1:len(run.steps)])
        speedup = statistics.median(baseline) / med if med and p in ("nl", "step") and len(baseline) == len(v) else None
        rows.append([p, len(v), *map(fmt, (statistics.mean(v), med, min(v), max(v), speedup))])
    markdown(lines, ("wall s / rows", "n", "mean", "median", "min", "max", "ref/run medians"), rows)
    wall = sum(s["step"] for s in body)
    if wall and all("nl" in s for s in body):
        lines.append(f"\nNL fraction of summed wall time: {sum(s['nl'] for s in body)/wall:.3%}.")


def physical(lines, ref, run, n, server):
    rows = []
    for name, columns in SERIES.items():
        files = [r.res / (name + ".dat") for r in (ref, run)]
        if not all(f.exists() for f in files) and name not in ("Imax", "Nemax", "Energy", "Den") and not server:
            lines.append(f"{name}: not available in both runs.")
            continue
        a, b = [r.interval(read_table(f, 1 + len(columns)), n) for r, f in zip((ref, run), files)]
        aligned(a[:, 0], b[:, 0], f"{name}: sampled z_cm")
        if name not in ("IonFront", "DC") or (server and name == "DC"):
            aligned(a[:, 0], ref.z[:n], f"{name}: missing step")
        if not a.size:
            lines.append(f"{name}: no new samples.")
            continue
        for j, col in enumerate(columns, 1):
            x, y = a[:, j], b[:, j]
            delta = np.abs(x-y)
            # Symmetric pointwise relative error as in the original scalar report.
            scale = np.maximum(np.abs(x), np.abs(y))
            rel = np.divide(delta, scale, out=np.zeros_like(delta), where=scale > 0)
            rows.append([f"{name}/{col}", len(x), *map(fmt, (x[-1], y[-1], delta.max(), rel.max()))])
            if name == "Energy":
                lines.append(f"Energy range on new planes: ref [{fmt(min(x))}, {fmt(max(x))}], "
                             f"run [{fmt(min(y))}, {fmt(max(y))}].")
    markdown(lines, ("series", "n", "last ref", "last run", "max abs diff", "max symmetric rel diff"), rows)


def band_edges(text, upper):
    inner = [float(v) for v in text.split(",") if v]
    edges = [0., *inner, upper]
    require(all(x < y for x, y in zip(edges, edges[1:])), "band cut points must be finite, increasing and interior")
    return edges


def kw_metrics(lines, a, b, f_edges, angle_edges, planes):
    from kw_spectrum import read_kwb  # legacy CI runs may have no spectra

    left, right = read_kwb(a), read_kwb(b)
    h, f, k, kr, x = left
    aligned(h["z_cm"], right[0]["z_cm"], f"{a.name}: kw header z")
    require(any(abs(h["z_cm"]-z) <= Z_ATOL and int(z*100) == int(a.stem[1:]) for z in planes),
            f"{a.name}: kw header z is not its sampled step plane")
    for key in ("nr", "nf", "t0", "a0", "cL"):
        require(h[key] == right[0][key], f"{a.name}: kw header {key} mismatch")
    for v, w in zip(left[1:4], right[1:4]):
        aligned(v, w, f"{a.name}: kw axis", 0)
        require(len(v) > 1 and (v > 0).all() and (np.diff(v) > 0).all(), f"{a.name}: invalid spectral axes")
    # Cylindrical spectral integral proxy: |E|^2 kr dkr df (common constants omitted), not joules.
    # Bin by sin(theta) directly, avoiding an arcsin and undefined angles for evanescent nodes.
    radial_w = kr * np.gradient(kr)
    df = np.gradient(f)
    sin_edges = np.sin(np.deg2rad(angle_edges))
    bands = [(lo, hi, ang) for lo, hi in zip(f_edges, f_edges[1:]) for ang in range(len(sin_edges)-1)]
    diffs = [Difference() for _ in bands]
    counts = np.zeros(len(bands), dtype=np.int64)
    sums = np.zeros((len(bands), 2))
    all_nodes = Difference()
    for i in range(0, len(kr), 64):
        sl = slice(i, i + 64)
        xx, yy = [np.asarray(v[sl], dtype=np.float64) for v in (x, right[-1])]
        require((xx >= 0).all() and (yy >= 0).all(), f"{a.name}: negative kw intensity")
        all_nodes.add(xx, yy)
        for j, (lo, hi, ang) in enumerate(bands):
            col = slice(f.searchsorted(lo), f.searchsorted(hi))
            if col.start == col.stop:
                continue
            r = kr[sl, None]
            mask = (r >= sin_edges[ang] * k[col]) & (r < sin_edges[ang+1] * k[col])
            if not mask.any():
                continue
            xb, yb = xx[:, col][mask], yy[:, col][mask]
            diffs[j].add(xb, yb)
            weights = (radial_w[sl, None] * df[col])[mask]
            sums[j] += (np.sum(weights * xb), np.sum(weights * yb))
            counts[j] += len(xb)
    lines.extend(["", f"{a.name} at z={h['z_cm']:.12g} cm: FP32 intensity, "
                  f"all-node abs/relative L2 = {fmt(all_nodes.values()[1])}/{fmt(all_nodes.values()[2])}.",
                  "Propagating integral (common units; not J), ref/run: " +
                  " / ".join(map(fmt, sums.sum(axis=0))), ""])
    rows = []
    for j, (lo, hi, ang) in enumerate(bands):
        if counts[j]:
            rows.append([f"{lo:g}..{hi:g}", f"{angle_edges[ang]:g}..{angle_edges[ang+1]:g}", counts[j],
                         *map(fmt, diffs[j].values()[1:3]), *map(fmt, sums[j])])
    markdown(lines, ("THz", "deg", "nodes", "abs L2", "rel L2", "ref integral", "run integral"), rows)


def snapshot_files(run, n, folder, ext):
    positions = run.positions(n)
    return {p.name: p for p in (run.res / folder).glob("Z*." + ext)
            if re.fullmatch(r"Z\d+\." + ext, p.name) and int(p.stem[1:]) in positions}


def snapshots(lines, ref, run, n, args):
    for folder, ext in (("Ne", "dat"), ("Fl", "dat"), ("Front", "dat"), ("kw_THz", "kwb")):
        a, b = [snapshot_files(r, n, folder, ext) for r in (ref, run)]
        if a.keys() != b.keys():
            if args.server:
                raise ValueError(f"{folder}: unpaired snapshots: {a.keys() ^ b.keys()}")
            lines.append(f"{folder}: unpaired files omitted: {sorted(a.keys() ^ b.keys())}")
            a = {name: p for name, p in a.items() if name in b}
        if args.server and folder != "Front":
            if folder == "kw_THz":
                cursor = ref.kw_cursor
                if cursor is None:
                    cursor = sum(t <= ref.previous_z for t in range(85,106))
                expected = set()
                for z in ref.z[:n]:
                    if cursor < 21 and 85 + cursor <= z:
                        expected.add(f"Z{int(z*100):04d}.kwb")
                    while cursor < 21 and 85 + cursor <= z:
                        cursor += 1
                if run.kw_cursor is not None:
                    require(run.kw_cursor == ref.kw_cursor and cursor == run.h["kw_next"],
                            "kw cursor disagrees with newly crossed targets")
            else:
                expected = None
                for r in (ref, run):
                    ledger = (r.res / "snapshots.txt").read_text().split()
                    require(len(ledger) >= r.old_snaps, "snapshot ledger truncated during resume")
                    ids = {int(s) for s in ledger[r.old_snaps:]}
                    names = {f"Z{i:04d}.dat" for i in ids & r.positions(n)}
                    require(expected is None or names == expected, "mismatched snapshot ledgers")
                    expected = names
            require(a.keys() == expected, f"{folder}: expected {sorted(expected)}, found {sorted(a)}")
        if not a:
            lines.append(f"{folder}: no paired files on the new planes; not measured.")
        for name in sorted(a):
            if folder == "kw_THz":
                kw_metrics(lines, a[name], b[name], args.freq_edges, args.angle_edges, ref.z[:n])
            else:
                x, y = read_table(a[name], 2), read_table(b[name], 2)
                require(x.size > 0, f"{folder}/{name}: empty profile")
                aligned(x[:, 0], y[:, 0], f"{folder}/{name}: coordinate", 0)
                d = field_diff(x[:, 1], y[:, 1]).values()
                extra = f"; outermost value ref/run = {fmt(x[-1,1])}/{fmt(y[-1,1])}" if folder in ("Ne","Fl") else ""
                lines.append(f"{folder}/{name}: abs/rel L2 {fmt(d[1])}/{fmt(d[2])}; max abs {fmt(d[3])}{extra}.")


def report(args):
    specs = [s.split("=", 1) for s in args.runs]
    require(all(len(s) == 2 and all(s) for s in specs), "expected label=directory arguments")
    runs = [(label, Run(Path(path), args.server)) for label, path in specs]
    ref_label, ref = runs[0]
    for _, run in runs[1:]:
        pair(ref, run)
    lines = [f"Reference: {ref_label}. Paired step IDs {ref.ids[0]}..{ref.ids[-1]}, "
             f"start planes {ref.z[0]:.12g}..{ref.z[-1]:.12g} cm; checkpoint iz={ref.h['iz']}."]
    if args.control:
        control = Run(args.control, args.server)
        pair(ref, control, prefix=True)
        runs.append(("inherited control", control))
    for label, run in runs:
        lines.extend(["", *run.modes])
        timings(lines, label, run, ref)
        if run is ref:
            continue
        different_rows = [s["iz"] for s, t in zip(ref.steps, run.steps)
                          if "R_nl" in s and "R_nl" in t and s["R_nl"] != t["R_nl"]]
        if different_rows:
            lines.append(f"Different R_nl at paired steps {different_rows}: NL workloads differ.")
        lines.extend(["", f"### {label} vs {ref_label}: new physical outputs (warm-up included)", ""])
        physical(lines, ref, run, len(run.steps), args.server)
        if len(run.steps) == len(ref.steps):
            rows = []
            for name, x, y in (("E_O", ref.opt, run.opt), ("E_T", ref.thz, run.thz)):
                rows.append([name, *map(fmt, field_diff(x, y).values())])
            lines.extend(["", "FP64 complex fields (use absolute error when the reference is nearly zero):", ""])
            markdown(lines, ("field", "ref L2", "abs L2 error", "rel L2 error", "max abs error", "rel max"), rows)
            for key in ("qe", "ne_peak", "clamped_total"):
                if key in ref.h.dtype.names and key in run.h.dtype.names:
                    lines.append(f"checkpoint {key} ref/run: {ref.h[key]} / {run.h[key]}")
        else:
            lines.append("Shorter control: no final field comparison at different z.")
        snapshots(lines, ref, run, len(run.steps), args)
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="<label>=<run dir>; first is reference")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--server", action="store_true", help="require f100 history, phases, snapshot and kw schedules")
    ap.add_argument("--control", type=Path, help="additional inherited run on a prefix of the same steps")
    ap.add_argument("--freq-cuts", default="1,5,25", help="interior positive frequency edges, THz")
    ap.add_argument("--angle-cuts", default="5,30", help="interior angle edges in (0,90), degrees")
    args = ap.parse_args()
    try:
        args.freq_edges = band_edges(args.freq_cuts, math.inf)
        args.angle_edges = band_edges(args.angle_cuts, 90.)
        text = report(args)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        print(text)
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"Comparison refused: {exc}")


if __name__ == "__main__":
    main()
