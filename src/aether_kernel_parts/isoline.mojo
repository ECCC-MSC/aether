"""Marching-squares segment emit (parallelize over rows). Stitch stays in Python."""

from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array

from aether_kernel_parts.common import _nworkers, _writable_1d


def _ms_t(va: Float64, vb: Float64, lev: Float64) -> Float64:
    var den = vb - va
    var ad = den
    if ad < 0.0:
        ad = -ad
    if ad < 1.0e-20:
        return 0.5
    var t = (lev - va) / den
    if t < 0.0:
        t = 0.0
    if t > 1.0:
        t = 1.0
    return t


def _ms_nseg(bits: Int) -> Int:
    if bits == 0 or bits == 15:
        return 0
    if bits == 5 or bits == 10:
        return 2
    return 1


def _ms_bits(
    v00: Float64, v10: Float64, v11: Float64, v01: Float64, lev: Float64
) -> Int:
    var bits = 0
    if v00 >= lev:
        bits = bits + 1
    if v10 >= lev:
        bits = bits + 2
    if v11 >= lev:
        bits = bits + 4
    if v01 >= lev:
        bits = bits + 8
    return bits


def _ms_edge_xy(
    edge: Int,
    tbot: Float64,
    trgt: Float64,
    ttop: Float64,
    tlft: Float64,
    i0: Float64,
    j0: Float64,
    di: Float64,
) -> Tuple[Float64, Float64]:
    var i1 = i0 + di
    if edge == 0:
        return (i0 + tbot * di, j0)
    if edge == 1:
        return (i1, j0 + trgt)
    if edge == 2:
        return (i0 + ttop * di, j0 + 1.0)
    return (i0, j0 + tlft)


def _ms_pairs(
    bits: Int, mean: Float64, lev: Float64
) -> Tuple[Int, Int, Int, Int, Int]:
    """Returns nseg, e0a, e1a, e0b, e1b (second pair ignored if nseg < 2)."""
    var nseg = _ms_nseg(bits)
    var e0a = 0
    var e1a = 0
    var e0b = 0
    var e1b = 0
    if bits == 1:
        e0a = 3
        e1a = 0
    elif bits == 2:
        e0a = 0
        e1a = 1
    elif bits == 3:
        e0a = 3
        e1a = 1
    elif bits == 4:
        e0a = 1
        e1a = 2
    elif bits == 5:
        if mean >= lev:
            e0a = 3
            e1a = 0
            e0b = 1
            e1b = 2
        else:
            e0a = 0
            e1a = 1
            e0b = 3
            e1b = 2
    elif bits == 6:
        e0a = 0
        e1a = 2
    elif bits == 7:
        e0a = 3
        e1a = 2
    elif bits == 8:
        e0a = 3
        e1a = 2
    elif bits == 9:
        e0a = 0
        e1a = 2
    elif bits == 10:
        if mean >= lev:
            e0a = 0
            e1a = 1
            e0b = 3
            e1b = 2
        else:
            e0a = 3
            e1a = 0
            e0b = 1
            e1b = 2
    elif bits == 11:
        e0a = 1
        e1a = 2
    elif bits == 12:
        e0a = 3
        e1a = 1
    elif bits == 13:
        e0a = 0
        e1a = 1
    elif bits == 14:
        e0a = 3
        e1a = 0
    return (nseg, e0a, e1a, e0b, e1b)


def _isolines_segments_impl(
    z_obj: PythonObject, lev_obj: PythonObject, meta_obj: PythonObject
) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var z = _writable_1d(np, z_obj, np.float64)
    var lev = _writable_1d(np, lev_obj, np.float64)
    var ny = Int(py=meta_obj[0])
    var nx = Int(py=meta_obj[1])
    var periodic = Bool(py=meta_obj[2])
    var nlev = Int(py=lev.shape[0])
    var n_row = ny - 1
    if n_row < 1:
        n_row = 0
    var empty_f = np.zeros(0, dtype=np.float64)
    var empty_i = np.zeros(0, dtype=np.int32)
    if n_row < 1 or nx < 2 or nlev < 1:
        return Python.tuple(empty_f, empty_f, empty_f, empty_f, empty_i)

    var z_s = from_numpy_array[DType.float64](z)
    var lev_s = from_numpy_array[DType.float64](lev)
    var Zp = z_s.unsafe_ptr()
    var Lp = lev_s.unsafe_ptr()
    var nslot = n_row * nlev
    var cnt = np.zeros(nslot, dtype=np.int32)
    var cnt_s = from_numpy_array[DType.int32](cnt)
    var Cp = cnt_s.unsafe_ptr()
    var wrap = periodic and nx >= 2
    var workers = _nworkers(n_row)
    if workers < 1:
        workers = 1
    var chunk = (n_row + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def count_rows(w: Int) {var}:
        var j0 = w * chunk
        var j1 = j0 + chunk
        if j1 > n_row:
            j1 = n_row
        var j = j0
        while j < j1:
            var ilev = 0
            while ilev < nlev:
                var lv = Lp[unsafe_offset=ilev]
                var nseg = 0
                var i = 0
                while i < nx - 1:
                    var i00 = j * nx + i
                    var i10 = j * nx + (i + 1)
                    var i11 = (j + 1) * nx + (i + 1)
                    var i01 = (j + 1) * nx + i
                    var v00 = Zp[unsafe_offset=i00]
                    var v10 = Zp[unsafe_offset=i10]
                    var v11 = Zp[unsafe_offset=i11]
                    var v01 = Zp[unsafe_offset=i01]
                    if v00 == v00 and v10 == v10 and v11 == v11 and v01 == v01:
                        var bits = _ms_bits(v00, v10, v11, v01, lv)
                        nseg = nseg + _ms_nseg(bits)
                    i += 1
                if wrap:
                    var w00 = Zp[unsafe_offset = j * nx + (nx - 1)]
                    var w10 = Zp[unsafe_offset = j * nx]
                    var w11 = Zp[unsafe_offset = (j + 1) * nx]
                    var w01 = Zp[unsafe_offset = (j + 1) * nx + (nx - 1)]
                    if w00 == w00 and w10 == w10 and w11 == w11 and w01 == w01:
                        var bitsw = _ms_bits(w00, w10, w11, w01, lv)
                        nseg = nseg + _ms_nseg(bitsw)
                Cp[unsafe_offset = j * nlev + ilev] = Int32(nseg)
                ilev += 1
            j += 1

    var _pi_count_rows = 0
    while _pi_count_rows < workers:
        count_rows(_pi_count_rows)
        _pi_count_rows += 1

    var prefix = np.zeros(nslot + 1, dtype=np.int32)
    var pre_s = from_numpy_array[DType.int32](prefix)
    var Pp = pre_s.unsafe_ptr()
    var s = 0
    var p = 0
    while p < nslot:
        Pp[unsafe_offset=p] = Int32(s)
        s = s + Int(Cp[unsafe_offset=p])
        p += 1
    Pp[unsafe_offset=nslot] = Int32(s)
    var nseg_all = s
    var i0a = np.zeros(nseg_all, dtype=np.float64)
    var j0a = np.zeros(nseg_all, dtype=np.float64)
    var i1a = np.zeros(nseg_all, dtype=np.float64)
    var j1a = np.zeros(nseg_all, dtype=np.float64)
    var li = np.zeros(nseg_all, dtype=np.int32)
    if nseg_all < 1:
        return Python.tuple(i0a, j0a, i1a, j1a, li)
    var i0_s = from_numpy_array[DType.float64](i0a)
    var j0_s = from_numpy_array[DType.float64](j0a)
    var i1_s = from_numpy_array[DType.float64](i1a)
    var j1_s = from_numpy_array[DType.float64](j1a)
    var li_s = from_numpy_array[DType.int32](li)
    var I0p = i0_s.unsafe_ptr()
    var J0p = j0_s.unsafe_ptr()
    var I1p = i1_s.unsafe_ptr()
    var J1p = j1_s.unsafe_ptr()
    var Lip = li_s.unsafe_ptr()

    def fill_rows(w: Int) {var}:
        var j0 = w * chunk
        var j1 = j0 + chunk
        if j1 > n_row:
            j1 = n_row
        var j = j0
        while j < j1:
            var ilev = 0
            while ilev < nlev:
                var lv = Lp[unsafe_offset=ilev]
                var slot = j * nlev + ilev
                var wcur = Int(Pp[unsafe_offset=slot])
                var i = 0
                while i < nx - 1:
                    var i00 = j * nx + i
                    var i10 = j * nx + (i + 1)
                    var i11 = (j + 1) * nx + (i + 1)
                    var i01 = (j + 1) * nx + i
                    var v00 = Zp[unsafe_offset=i00]
                    var v10 = Zp[unsafe_offset=i10]
                    var v11 = Zp[unsafe_offset=i11]
                    var v01 = Zp[unsafe_offset=i01]
                    if v00 == v00 and v10 == v10 and v11 == v11 and v01 == v01:
                        var bits = _ms_bits(v00, v10, v11, v01, lv)
                        var mean = 0.25 * (v00 + v10 + v11 + v01)
                        var pack = _ms_pairs(bits, mean, lv)
                        var ns = pack[0]
                        if ns > 0:
                            var tbot = _ms_t(v00, v10, lv)
                            var trgt = _ms_t(v10, v11, lv)
                            var ttop = _ms_t(v01, v11, lv)
                            var tlft = _ms_t(v00, v01, lv)
                            var fi0 = Float64(i)
                            var fj0 = Float64(j)
                            var ax, ay = _ms_edge_xy(
                                pack[1], tbot, trgt, ttop, tlft, fi0, fj0, 1.0
                            )
                            var bx, by = _ms_edge_xy(
                                pack[2], tbot, trgt, ttop, tlft, fi0, fj0, 1.0
                            )
                            I0p[unsafe_offset=wcur] = ax
                            J0p[unsafe_offset=wcur] = ay
                            I1p[unsafe_offset=wcur] = bx
                            J1p[unsafe_offset=wcur] = by
                            Lip[unsafe_offset=wcur] = Int32(ilev)
                            wcur += 1
                            if ns > 1:
                                var cx, cy = _ms_edge_xy(
                                    pack[3], tbot, trgt, ttop, tlft, fi0, fj0, 1.0
                                )
                                var dx, dyv = _ms_edge_xy(
                                    pack[4], tbot, trgt, ttop, tlft, fi0, fj0, 1.0
                                )
                                I0p[unsafe_offset=wcur] = cx
                                J0p[unsafe_offset=wcur] = cy
                                I1p[unsafe_offset=wcur] = dx
                                J1p[unsafe_offset=wcur] = dyv
                                Lip[unsafe_offset=wcur] = Int32(ilev)
                                wcur += 1
                    i += 1
                if wrap:
                    var w00 = Zp[unsafe_offset = j * nx + (nx - 1)]
                    var w10 = Zp[unsafe_offset = j * nx]
                    var w11 = Zp[unsafe_offset = (j + 1) * nx]
                    var w01 = Zp[unsafe_offset = (j + 1) * nx + (nx - 1)]
                    if w00 == w00 and w10 == w10 and w11 == w11 and w01 == w01:
                        var bitsw = _ms_bits(w00, w10, w11, w01, lv)
                        var meanw = 0.25 * (w00 + w10 + w11 + w01)
                        var packw = _ms_pairs(bitsw, meanw, lv)
                        var nsw = packw[0]
                        if nsw > 0:
                            var tbotw = _ms_t(w00, w10, lv)
                            var trgtw = _ms_t(w10, w11, lv)
                            var ttopw = _ms_t(w01, w11, lv)
                            var tlftw = _ms_t(w00, w01, lv)
                            var fi0w = Float64(nx - 1)
                            var fj0w = Float64(j)
                            var awx, awy = _ms_edge_xy(
                                packw[1], tbotw, trgtw, ttopw, tlftw, fi0w, fj0w, 1.0
                            )
                            var bwx, bwy = _ms_edge_xy(
                                packw[2], tbotw, trgtw, ttopw, tlftw, fi0w, fj0w, 1.0
                            )
                            I0p[unsafe_offset=wcur] = awx
                            J0p[unsafe_offset=wcur] = awy
                            I1p[unsafe_offset=wcur] = bwx
                            J1p[unsafe_offset=wcur] = bwy
                            Lip[unsafe_offset=wcur] = Int32(ilev)
                            wcur += 1
                            if nsw > 1:
                                var cwx, cwy = _ms_edge_xy(
                                    packw[3], tbotw, trgtw, ttopw, tlftw, fi0w, fj0w, 1.0
                                )
                                var dwx, dwy = _ms_edge_xy(
                                    packw[4], tbotw, trgtw, ttopw, tlftw, fi0w, fj0w, 1.0
                                )
                                I0p[unsafe_offset=wcur] = cwx
                                J0p[unsafe_offset=wcur] = cwy
                                I1p[unsafe_offset=wcur] = dwx
                                J1p[unsafe_offset=wcur] = dwy
                                Lip[unsafe_offset=wcur] = Int32(ilev)
                                wcur += 1
                ilev += 1
            j += 1

    var _pi_fill_rows = 0
    while _pi_fill_rows < workers:
        fill_rows(_pi_fill_rows)
        _pi_fill_rows += 1
    var guard = nseg_all
    if guard < 0:
        raise Error("isolines_segments: impossible")
    return Python.tuple(i0a, j0a, i1a, j1a, li)


def isolines_segments(
    z_obj: PythonObject, lev_obj: PythonObject, meta_obj: PythonObject
) raises -> PythonObject:
    """Trampoline: packed segments ``(i0,j0,i1,j1,level_idx)``."""
    return _isolines_segments_impl(z_obj, lev_obj, meta_obj)
