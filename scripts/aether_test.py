#!/usr/bin/env python3
"""Unified aether test entrypoints (h0 / h / v / all) with deselect support.

Examples::

    pixi run -e dev aether-test h0
    pixi run -e dev aether-test h0 --except yymask
    pixi run -e dev aether-test h
    pixi run -e dev aether-test v
    pixi run -e dev aether-test all
    pixi run -e dev aether-test all --site7
    pixi run -e dev aether-test h2 -- -q -x
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]

_SSM_HINT = (
    "Oracle suites need SSM on PATH (see docs/validation.md). "
    "Prefer: pixi run test-parity (phased r.load.dot)."
)


def _pytest(args: Sequence[str]) -> int:
    cmd = [sys.executable, "-m", "pytest", "-q", *args]
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def _k_except(patterns: Sequence[str]) -> Optional[str]:
    parts = [p.strip() for p in patterns if p.strip()]
    if not parts:
        return None
    # -k 'not a and not b'
    return " and ".join(f"not {p}" for p in parts)


def _run_suite(
    pytest_args: List[str],
    *,
    except_patterns: Sequence[str],
    ignore: Sequence[str],
    extra: Sequence[str],
) -> int:
    args = list(pytest_args)
    for path in ignore:
        args.extend(["--ignore", path])
    k = _k_except(except_patterns)
    if k:
        args.extend(["-k", k])
    args.extend(extra)
    return _pytest(args)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "suite",
        choices=(
            "h0",
            "v0",
            "h1",
            "h2",
            "h3",
            "h",
            "v1v2",
            "v3",
            "v",
            "all",
            "site7",
            "h0v0",
            "pytest-all",
        ),
        help="Test suite to run",
    )
    p.add_argument(
        "--except",
        dest="except_patterns",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Exclude tests matching pytest -k pattern (repeatable)",
    )
    p.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="PATH",
        help="pytest --ignore path (repeatable)",
    )
    p.add_argument(
        "--site7",
        action="store_true",
        help="With suite=all, also run -m site7 (via run_parity_compute.sh)",
    )
    p.add_argument(
        "pytest_args",
        nargs="*",
        default=[],
        help="Extra pytest args (prefer after --)",
    )
    # Avoid REMAINDER eating --except / --ignore: split on --, then parse_known.
    raw = list(argv) if argv is not None else sys.argv[1:]
    if "--" in raw:
        idx = raw.index("--")
        main_args, passthrough = raw[:idx], raw[idx + 1 :]
    else:
        main_args, passthrough = raw, []
    args, unknown = p.parse_known_args(main_args)
    extra = list(args.pytest_args) + list(unknown) + list(passthrough)
    if extra and extra[0] == "--":
        extra = extra[1:]

    suite = args.suite
    ex = args.except_patterns
    ign = args.ignore

    if suite == "h0":
        return _run_suite(
            ["tests/horizontal", "-m", "h0"],
            except_patterns=ex,
            ignore=ign,
            extra=extra,
        )
    if suite == "v0":
        return _run_suite(
            ["tests/vertical", "-m", "v0"],
            except_patterns=ex,
            ignore=ign,
            extra=extra,
        )
    if suite == "h0v0":
        return _run_suite(
            ["tests", "-m", "h0 or v0"],
            except_patterns=ex,
            ignore=ign,
            extra=extra,
        )
    if suite == "pytest-all":
        # No marker filter — oracle/site7 cells skip if SSM / data missing.
        print(
            "Running all collected tests (no -m). "
            "Oracle suites need SSM; prefer test-parity on a compute node.",
            flush=True,
        )
        return _run_suite(
            ["tests"],
            except_patterns=ex,
            ignore=ign,
            extra=extra,
        )
    if suite == "h1":
        print(_SSM_HINT, flush=True)
        return _run_suite(
            ["tests/horizontal/test_grid_parity.py", "-m", "rmn_grid"],
            except_patterns=ex,
            ignore=ign,
            extra=extra,
        )
    if suite == "h2":
        print(_SSM_HINT, flush=True)
        return _run_suite(
            ["tests/horizontal/test_georef_parity.py", "-m", "georef"],
            except_patterns=ex,
            ignore=ign,
            extra=extra,
        )
    if suite == "h3":
        print(_SSM_HINT, flush=True)
        return _run_suite(
            ["tests/horizontal/test_ezscint_parity.py", "-m", "ezscint"],
            except_patterns=ex,
            ignore=ign,
            extra=extra,
        )
    if suite == "h":
        # Three processes: georef → rmn_grid → ezscint (avoid ezscint pollution).
        print(_SSM_HINT, flush=True)
        for part in ("h2", "h1", "h3"):
            rc = main([part, *([f"--except={e}" for e in ex]), *[f"--ignore={i}" for i in ign], "--", *extra])
            if rc != 0:
                return rc
        return 0
    if suite == "v1v2":
        print(_SSM_HINT, flush=True)
        return _run_suite(
            [
                "tests/vertical/test_vertical_parity.py",
                "tests/vertical/test_vertical_v2_cubes.py",
                "tests/vertical/test_vertical_v1_visint.py",
                "-m",
                "vertical",
            ],
            except_patterns=ex,
            ignore=ign,
            extra=extra,
        )
    if suite == "v3":
        print(_SSM_HINT, flush=True)
        return _run_suite(
            ["tests/vertical/test_zref_parity.py", "-m", "georef_vertical"],
            except_patterns=ex,
            ignore=ign,
            extra=extra,
        )
    if suite == "v":
        for part in ("v0", "v1v2", "v3"):
            rc = main([part, *([f"--except={e}" for e in ex]), *[f"--ignore={i}" for i in ign], "--", *extra])
            if rc != 0:
                return rc
        return 0
    if suite == "site7":
        return _run_suite(
            ["tests/horizontal", "-m", "site7"],
            except_patterns=ex,
            ignore=ign,
            extra=extra,
        )
    if suite == "all":
        script = ROOT / "scripts" / "run_parity_compute.sh"
        cmd = ["bash", str(script)]
        if args.site7:
            cmd.append("--site7")
        print("+", " ".join(cmd), flush=True)
        return subprocess.call(cmd, cwd=str(ROOT))

    p.error(f"unknown suite {suite!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
