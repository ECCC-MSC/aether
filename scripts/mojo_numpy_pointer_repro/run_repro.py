#!/usr/bin/env python3
"""Driver for numpy_ptr_repro.mojo.

Compares raw ``UnsafePointer`` writeback (legacy, corrupts) against the
supported ``std.python.numpy`` span API (``from_numpy_array`` /
``copy_to_numpy_array``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mojo.importer  # noqa: E402, F401
import numpy_ptr_repro as ker  # noqa: E402

SIZES = (1, 2, 8, 64, 4096, 65536)
VERBOSE = "-v" in sys.argv


def check(name: str, got: np.ndarray, expected: np.ndarray) -> bool:
    ok = np.array_equal(got, expected) and got.dtype == expected.dtype
    if VERBOSE or not ok:
        print(f"\n=== {name} (n={got.size}, dtype={got.dtype}) ===")
        print("expected[:8]:", expected[:8])
        print("got[:8]:     ", got[:8])
    if not ok:
        mism = np.where(got != expected)[0]
        print(f"MISMATCH: {mism.size}/{got.size} indices differ; first={mism[:10]}")
        if got.size and mism.size:
            i = int(mism[0])
            print(f"  got[{i}]={got[i]!r} expected[{i}]={expected[i]!r}")
            print(f"  got.view(np.uint64)[{i}]=0x{np.asarray(got).view(np.uint64)[i]:016x}")
    return ok


def check_stencil(name: str, n: int, fn) -> bool:
    try:
        out = fn(n)
    except Exception as exc:
        print(f"\n=== {name} n={n} RAISED {type(exc).__name__}: {exc}")
        return False
    row = np.asarray(out["row"], dtype=np.int64)
    col = np.asarray(out["col"], dtype=np.int64)
    w = np.asarray(out["weight"], dtype=np.float64)
    exp_row = np.arange(n, dtype=np.int64)
    exp_col = np.arange(n, dtype=np.int64) * 10
    exp_w = np.arange(n, dtype=np.float64) * 0.5
    ok = check(f"{name} row n={n}", row, exp_row)
    ok &= check(f"{name} col n={n}", col, exp_col)
    ok &= check(f"{name} weight n={n}", w, exp_w)
    return ok


def main() -> int:
    print(f"numpy {np.__version__}")
    try:
        import subprocess

        print(subprocess.getoutput("mojo --version").strip())
    except Exception as exc:
        print("mojo --version failed:", exc)

    results: dict[str, list[tuple[int, bool]]] = {}

    def record(label: str, n: int, ok: bool) -> None:
        results.setdefault(label, []).append((n, ok))

    for n in SIZES:
        exp_f = np.arange(n, dtype=np.float64)
        exp_i = np.arange(n, dtype=np.int64)
        exp_w = exp_f * 0.5
        exp_apply = exp_f * 1.25

        for label, fn, exp in (
            ("fill_f64", ker.fill_f64, exp_f),
            ("fill_i64", ker.fill_i64, exp_i),
            ("fill_f64_parallel", ker.fill_f64_parallel, exp_f),
            ("read_one_write_f64", ker.read_one_write_f64, exp_w),
            ("apply_prealloc_pointer", ker.apply_prealloc_pointer, exp_apply),
            ("span_apply_prealloc", ker.span_apply_prealloc, exp_apply),
        ):
            try:
                ok = check(f"{label} n={n}", np.asarray(fn(n)), exp)
            except Exception as exc:
                print(f"\n=== {label} n={n} RAISED {type(exc).__name__}: {exc}")
                ok = False
            record(label, n, ok)

        # Caller-preallocated writeback (target architecture).
        for label, fn in (
            ("span_apply_into", ker.span_apply_into),
            ("span_apply_into_parallel", ker.span_apply_into_parallel),
        ):
            try:
                out = np.empty(n, dtype=np.float64)
                fn(out, n)
                ok = check(f"{label} n={n}", out, exp_apply)
            except Exception as exc:
                print(f"\n=== {label} n={n} RAISED {type(exc).__name__}: {exc}")
                ok = False
            record(label, n, ok)

        try:
            out = ker.two_write_f64(n)
            ok = check(f"two_write_f64 a n={n}", np.asarray(out["a"]), exp_f)
            ok &= check(f"two_write_f64 b n={n}", np.asarray(out["b"]), exp_w)
        except Exception as exc:
            print(f"\n=== two_write_f64 n={n} RAISED {type(exc).__name__}: {exc}")
            ok = False
        record("two_write_f64", n, ok)

        try:
            out = ker.two_write_i64_f64(n)
            ok = check(f"two_write_i64_f64 row n={n}", np.asarray(out["row"]), exp_i)
            ok &= check(
                f"two_write_i64_f64 weight n={n}", np.asarray(out["weight"]), exp_w
            )
        except Exception as exc:
            print(f"\n=== two_write_i64_f64 n={n} RAISED {type(exc).__name__}: {exc}")
            ok = False
        record("two_write_i64_f64", n, ok)

        for label, fn in (
            ("three_write_no_read", ker.three_write_no_read),
            ("stencil_like", ker.stencil_like),
            ("stencil_like_parallel", ker.stencil_like_parallel),
            ("stencil_like_keepalive", ker.stencil_like_keepalive),
            ("stencil_like_list_fx", ker.stencil_like_list_fx),
            ("stencil_like_reacquire", ker.stencil_like_reacquire),
            ("stencil_like_bitcast", ker.stencil_like_bitcast),
            ("span_stencil", ker.span_stencil),
            ("span_stencil_parallel", ker.span_stencil_parallel),
            ("option_c_bulk_dump", ker.option_c_bulk_dump),
            ("option_c_copy_to_numpy", ker.option_c_copy_to_numpy),
        ):
            record(label, n, check_stencil(label, n, fn))

    try:
        ok = check(
            "fill_f64_via_python_index n=8",
            np.asarray(ker.fill_f64_via_python_index(8)),
            np.arange(8, dtype=np.float64),
        )
    except Exception as exc:
        print(f"\n=== python index RAISED {type(exc).__name__}: {exc}")
        ok = False
    record("fill_f64_via_python_index", 8, ok)

    print("\n========== MATRIX (case x n) ==========")
    header = "case".ljust(28) + "".join(str(n).rjust(8) for n in SIZES)
    print(header)
    all_ok = True
    for label, entries in results.items():
        by_n = dict(entries)
        cells = ""
        for n in SIZES:
            if n in by_n:
                cells += ("ok" if by_n[n] else "FAIL").rjust(8)
            else:
                cells += "-".rjust(8)
        print(label.ljust(28) + cells)
        all_ok &= all(ok for _, ok in entries)

    failed = [lab for lab, e in results.items() if not all(ok for _, ok in e)]
    print("\n" + ("ALL OK" if all_ok else f"FAILED cases: {', '.join(failed)}"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
