"""V2 cube parity: aether vs libvgrid Cvgd_levels_8 (optional SSM).

::

    . r.load.dot main/opt/intelcomp/master/inteloneapi-compiler_2025.3.1_amd64-64
    . r.load.dot rpn/libs/20250306/rmn_20.0.8-inteloneapi-2025.0.4_rhel-9-amd64-64
    . r.load.dot rpn/libs/20250306/vgrid_6.9.6.1-inteloneapi-2025.0.4_rhel-9-amd64-64
    . r.load.dot 
    pixi run test-vertical
"""

from __future__ import annotations

import numpy as np
import pytest

from aether.vertical import level_cubes as levels
from aether.vertical import select_ab, select_abc

pytestmark = pytest.mark.vertical

_ATOL = 1e-10


@pytest.mark.parametrize("in_log", [True, False])
@pytest.mark.parametrize("shape", [(1, 1), (3, 2)])
def test_v2_2001_vs_cvgd(in_log, shape):
    from support.vgrid_oracle import require_vgrid, rmn_levels_2001

    require_vgrid()
    ni, nj = shape
    a = np.array([100000.0, 85000.0, 70000.0, 50000.0])
    ip1 = np.array([1000, 850, 700, 500], dtype=np.int32)
    p0 = np.full(ni * nj, 101325.0)
    ref = rmn_levels_2001(a, ip1, p0, in_log=in_log, ni=ni, nj=nj)
    got = levels(2001, a=a, p0=p0, in_log=in_log, n_ij=ni * nj)
    np.testing.assert_allclose(got, ref, rtol=0, atol=_ATOL)


@pytest.mark.parametrize("in_log", [True, False])
@pytest.mark.parametrize("shape", [(1, 1), (2, 2)])
def test_v2_1001_vs_cvgd(in_log, shape):
    from support.vgrid_oracle import require_vgrid, rmn_levels_1001

    require_vgrid()
    ni, nj = shape
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.85, 0.5])
    ip1 = np.array([10000, 8500, 5000], dtype=np.int32)
    rng = np.random.default_rng(0)
    p0 = rng.uniform(95000.0, 102000.0, size=ni * nj)
    ref = rmn_levels_1001(a, b, ip1, p0, in_log=in_log, ni=ni, nj=nj)
    got = levels(1001, a=a, b=b, p0=p0, in_log=in_log)
    np.testing.assert_allclose(got, ref, rtol=0, atol=_ATOL)


@pytest.mark.parametrize("in_log", [True, False])
@pytest.mark.parametrize("shape", [(1, 1), (3, 1)])
def test_v2_5005_vs_cvgd(in_log, shape):
    from support.vgrid_oracle import require_vgrid, rmn_levels_5005

    require_vgrid()
    ni, nj = shape
    pref = 80000.0
    # momentum + thermo tables; request mixed ip1 list
    a_m = np.array([np.log(pref), np.log(pref) - 0.5, np.log(pref) - 1.2])
    b_m = np.array([1.0, 0.7, 0.3])
    ip1_m = np.array([501, 502, 503], dtype=np.int32)
    a_t = np.array([np.log(pref) - 0.1, np.log(pref) - 0.6, np.log(pref) - 1.3])
    b_t = np.array([0.95, 0.65, 0.25])
    ip1_t = np.array([601, 602, 603], dtype=np.int32)
    ip1_list = np.array([501, 602, 503], dtype=np.int32)
    a, b = select_ab(
        ip1_list,
        ip1_m=ip1_m,
        a_m=a_m,
        b_m=b_m,
        ip1_t=ip1_t,
        a_t=a_t,
        b_t=b_t,
    )
    p0 = np.linspace(96000.0, 101000.0, ni * nj)
    ref = rmn_levels_5005(
        a_m,
        b_m,
        ip1_m,
        a_t,
        b_t,
        ip1_t,
        ip1_list,
        p0,
        pref,
        in_log=in_log,
        ni=ni,
        nj=nj,
    )
    got = levels(5005, a=a, b=b, p0=p0, pref=pref, in_log=in_log, ip1=ip1_list)
    np.testing.assert_allclose(got, ref, rtol=0, atol=_ATOL)


def test_vgrid_import_smoke():
    from support.vgrid_oracle import require_vgrid, vgrid_available

    require_vgrid()
    assert vgrid_available()


@pytest.mark.parametrize("in_log", [True, False])
def test_v2_5100_vs_cvgd(in_log):
    from support.vgrid_oracle import require_vgrid, rmn_levels_5100

    require_vgrid()
    pref = 80000.0
    a_m = np.array([np.log(pref), np.log(pref) - 0.5, np.log(pref) - 1.0])
    b_m = np.array([1.0, 0.6, 0.2])
    c_m = np.array([0.0, 0.15, 0.3])
    ip1_m = np.array([701, 702, 703], dtype=np.int32)
    a_t = a_m + 0.05
    b_t = b_m * 0.9
    c_t = c_m * 1.1
    ip1_t = np.array([801, 802, 803], dtype=np.int32)
    ip1_list = np.array([701, 802, 703], dtype=np.int32)
    a, b, c = select_abc(
        ip1_list,
        ip1_m=ip1_m,
        a_m=a_m,
        b_m=b_m,
        c_m=c_m,
        ip1_t=ip1_t,
        a_t=a_t,
        b_t=b_t,
        c_t=c_t,
    )
    p0 = np.array([100000.0, 97000.0, 101000.0])
    p0_ls = np.array([98000.0, 95000.0, 99000.0])
    ref = rmn_levels_5100(
        a_m,
        b_m,
        c_m,
        ip1_m,
        a_t,
        b_t,
        c_t,
        ip1_t,
        ip1_list,
        p0,
        p0_ls,
        pref,
        in_log=in_log,
        ni=3,
        nj=1,
    )
    got = levels(
        5100, a=a, b=b, c=c, p0=p0, p0_ls=p0_ls, pref=pref, in_log=in_log
    )
    np.testing.assert_allclose(got, ref, rtol=0, atol=_ATOL)


def test_v2_4001_vs_cvgd():
    from support.vgrid_oracle import require_vgrid, rmn_levels_4001

    require_vgrid()
    a = np.array([0.0, 120.0, 850.0, 2000.0])
    ip1 = np.array([1, 2, 3, 4], dtype=np.int32)
    ref = rmn_levels_4001(a, ip1, ni=2, nj=2)
    got = levels(4001, a=a, in_log=False, n_ij=4)
    np.testing.assert_allclose(got, ref, rtol=0, atol=_ATOL)


def test_v2_21001_vs_cvgd():
    from support.vgrid_oracle import require_vgrid, rmn_levels_21001

    require_vgrid()
    a_m = np.array([10.0, 20.0, 0.0])
    b_m = np.array([0.5, 0.25, 1.0])
    c_m = np.array([0.1, 0.05, 0.0])
    ip1_m = np.array([901, 902, 903], dtype=np.int32)
    a_t = a_m + 1.0
    b_t = b_m * 0.8
    c_t = c_m + 0.02
    ip1_t = np.array([911, 912, 913], dtype=np.int32)
    ip1_list = np.array([901, 912, 903], dtype=np.int32)
    a, b, c = select_abc(
        ip1_list,
        ip1_m=ip1_m,
        a_m=a_m,
        b_m=b_m,
        c_m=c_m,
        ip1_t=ip1_t,
        a_t=a_t,
        b_t=b_t,
        c_t=c_t,
    )
    zs = np.array([100.0, 150.0])
    zls = np.array([40.0, 55.0])
    ref = rmn_levels_21001(
        a_m, b_m, c_m, ip1_m, a_t, b_t, c_t, ip1_t, ip1_list, zs, zls, ni=2, nj=1
    )
    got = levels(21001, a=a, b=b, c=c, p0=zs, p0_ls=zls, in_log=False)
    np.testing.assert_allclose(got, ref, rtol=0, atol=_ATOL)


def test_v2_21002_vs_cvgd():
    from support.vgrid_oracle import require_vgrid, rmn_levels_21002

    require_vgrid()
    a_m = np.array([5.0, 15.0, 0.0])
    b_m = np.array([0.4, 0.2, 1.0])
    c_m = np.array([0.05, 0.1, 0.0])
    ip1_m = np.array([1001, 1002, 1003], dtype=np.int32)
    a_t = a_m + 0.5
    b_t = b_m * 0.9
    c_t = c_m
    ip1_t = np.array([1011, 1012, 1013], dtype=np.int32)
    a_w = a_m + 2.0
    b_w = b_m * 0.5
    c_w = c_m + 0.01
    ip1_w = np.array([1021, 1022, 1023], dtype=np.int32)
    ip1_list = np.array([1001, 1012, 1023], dtype=np.int32)
    a, b, c = select_abc(
        ip1_list,
        ip1_m=ip1_m,
        a_m=a_m,
        b_m=b_m,
        c_m=c_m,
        ip1_t=ip1_t,
        a_t=a_t,
        b_t=b_t,
        c_t=c_t,
        ip1_w=ip1_w,
        a_w=a_w,
        b_w=b_w,
        c_w=c_w,
    )
    zs = np.array([80.0, 120.0, 160.0])
    zls = np.array([30.0, 45.0, 60.0])
    ref = rmn_levels_21002(
        a_m,
        b_m,
        c_m,
        ip1_m,
        a_t,
        b_t,
        c_t,
        ip1_t,
        a_w,
        b_w,
        c_w,
        ip1_w,
        ip1_list,
        zs,
        zls,
        ni=3,
        nj=1,
    )
    got = levels(21002, a=a, b=b, c=c, p0=zs, p0_ls=zls, in_log=False)
    np.testing.assert_allclose(got, ref, rtol=0, atol=_ATOL)
