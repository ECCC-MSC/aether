"""Batch wind-barb CSR emit (matplotlib Barbs geometry, unit staff)."""

from std.math import atan2, cos, floor, sin, sqrt
from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array

from aether_kernel_parts.common import _nworkers, _writable_1d

comptime HALF = 5.0
comptime FULL = 10.0
comptime FLAG = 50.0
comptime LENGTH = 1.0
comptime SPACING = 0.125
comptime HEIGHT = 0.4
comptime WIDTH = 0.25
comptime EMPTY_RAD = 0.15
comptime PI = 3.141592653589793
comptime CIRCLE_RES = 20
comptime EMPTY_NVERT = 42


def _around_even(x: Float64) -> Float64:
    var f = floor(x)
    var frac = x - f
    if frac > 0.5:
        return f + 1.0
    if frac < 0.5:
        return f
    var fi = Int(f)
    if fi % 2 == 0:
        return f
    return f + 1.0


def _count_verts(
    n_flags: Int, n_barb: Int, half_flag: Bool, empty_flag: Bool
) -> Int:
    if empty_flag:
        return EMPTY_NVERT
    var nv = 1 + 3 * n_flags + 3 * n_barb
    if half_flag:
        if n_flags == 0 and n_barb == 0:
            nv = nv + 1
        nv = nv + 3
    return nv


def _barbs_batch_impl(
    u_obj: PythonObject, v_obj: PythonObject, flip_obj: PythonObject
) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var u = _writable_1d(np, u_obj, np.float64)
    var v = _writable_1d(np, v_obj, np.float64)
    var flip = _writable_1d(np, flip_obj, np.uint8)
    var n = Int(py=u.shape[0])
    var n_flags_a = np.zeros(n, dtype=np.int32)
    var n_barbs_a = np.zeros(n, dtype=np.int32)
    var half_a = np.zeros(n, dtype=np.uint8)
    var empty_a = np.zeros(n, dtype=np.uint8)
    var nvert_a = np.zeros(n, dtype=np.int32)
    if n < 1:
        var off0 = np.zeros(1, dtype=np.int32)
        var xz = np.zeros(0, dtype=np.float64)
        return Python.tuple(n_flags_a, n_barbs_a, half_a, empty_a, off0, xz, xz.copy())
    var Uu = from_numpy_array[DType.float64](u).unsafe_ptr()
    var Vv = from_numpy_array[DType.float64](v).unsafe_ptr()
    var Fp = from_numpy_array[DType.uint8](flip).unsafe_ptr()
    var Nf = from_numpy_array[DType.int32](n_flags_a).unsafe_ptr()
    var Nb = from_numpy_array[DType.int32](n_barbs_a).unsafe_ptr()
    var Hf = from_numpy_array[DType.uint8](half_a).unsafe_ptr()
    var Ef = from_numpy_array[DType.uint8](empty_a).unsafe_ptr()
    var Nv = from_numpy_array[DType.int32](nvert_a).unsafe_ptr()
    var workers = _nworkers(n)
    if workers < 1:
        workers = 1
    var chunk = (n + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def count_work(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n:
            i1 = n
        var i = i0
        while i < i1:
            var ui = Uu[unsafe_offset=i]
            var vi = Vv[unsafe_offset=i]
            var mag = sqrt(ui * ui + vi * vi)
            mag = HALF * _around_even(mag / HALF)
            var n_flags = Int(mag / FLAG)
            mag = mag - Float64(n_flags) * FLAG
            var n_barb = Int(mag / FULL)
            mag = mag - Float64(n_barb) * FULL
            var half_flag = mag >= HALF
            var empty_flag = True
            if half_flag or n_flags > 0 or n_barb > 0:
                empty_flag = False
            Nf[unsafe_offset=i] = Int32(n_flags)
            Nb[unsafe_offset=i] = Int32(n_barb)
            if half_flag:
                Hf[unsafe_offset=i] = 1
            else:
                Hf[unsafe_offset=i] = 0
            if empty_flag:
                Ef[unsafe_offset=i] = 1
            else:
                Ef[unsafe_offset=i] = 0
            Nv[unsafe_offset=i] = Int32(
                _count_verts(n_flags, n_barb, half_flag, empty_flag)
            )
            i += 1

    var w_count = 0
    while w_count < workers:
        count_work(w_count)
        w_count += 1

    var offsets = np.zeros(n + 1, dtype=np.int32)
    var off_s = from_numpy_array[DType.int32](offsets)
    var Op = off_s.unsafe_ptr()
    var s = 0
    var p = 0
    while p < n:
        Op[unsafe_offset=p] = Int32(s)
        s = s + Int(Nv[unsafe_offset=p])
        p += 1
    Op[unsafe_offset=n] = Int32(s)
    var nvert_all = s
    var xa = np.zeros(nvert_all, dtype=np.float64)
    var ya = np.zeros(nvert_all, dtype=np.float64)
    if nvert_all < 1:
        return Python.tuple(n_flags_a, n_barbs_a, half_a, empty_a, offsets, xa, ya)
    var Xs = from_numpy_array[DType.float64](xa)
    var Ys = from_numpy_array[DType.float64](ya)
    var Xp = Xs.unsafe_ptr()
    var Yp = Ys.unsafe_ptr()

    def fill_work(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n:
            i1 = n
        var i = i0
        while i < i1:
            var base = Int(Op[unsafe_offset=i])
            var empty_flag = Ef[unsafe_offset=i] != 0
            if empty_flag:
                var k = 0
                while k <= CIRCLE_RES:
                    var theta = (2.0 * PI / Float64(CIRCLE_RES)) * Float64(k) + PI / 2.0
                    Xp[unsafe_offset = base + k] = EMPTY_RAD * cos(theta)
                    Yp[unsafe_offset = base + k] = EMPTY_RAD * sin(theta)
                    k += 1
                var r = 0
                while r <= CIRCLE_RES:
                    var src = CIRCLE_RES - r
                    var dst = CIRCLE_RES + 1 + r
                    Xp[unsafe_offset = base + dst] = Xp[unsafe_offset = base + src]
                    Yp[unsafe_offset = base + dst] = Yp[unsafe_offset = base + src]
                    r += 1
                i += 1
                continue
            var n_flags = Int(Nf[unsafe_offset=i])
            var n_barb = Int(Nb[unsafe_offset=i])
            var half_flag = Hf[unsafe_offset=i] != 0
            var flip_i = Fp[unsafe_offset=i] != 0
            var barb_height = HEIGHT
            if flip_i:
                barb_height = -HEIGHT
            var endx = 0.0
            var endy = 0.0
            var t = 0
            Xp[unsafe_offset = base + t] = endx
            Yp[unsafe_offset = base + t] = endy
            t += 1
            var offset = LENGTH
            var fi = 0
            while fi < n_flags:
                if offset != LENGTH:
                    offset = offset + SPACING / 2.0
                Xp[unsafe_offset = base + t] = endx
                Yp[unsafe_offset = base + t] = endy + offset
                t += 1
                Xp[unsafe_offset = base + t] = endx + barb_height
                Yp[unsafe_offset = base + t] = endy - WIDTH / 2.0 + offset
                t += 1
                Xp[unsafe_offset = base + t] = endx
                Yp[unsafe_offset = base + t] = endy - WIDTH + offset
                t += 1
                offset = offset - (WIDTH + SPACING)
                fi += 1
            var bi = 0
            while bi < n_barb:
                Xp[unsafe_offset = base + t] = endx
                Yp[unsafe_offset = base + t] = endy + offset
                t += 1
                Xp[unsafe_offset = base + t] = endx + barb_height
                Yp[unsafe_offset = base + t] = endy + offset + WIDTH / 2.0
                t += 1
                Xp[unsafe_offset = base + t] = endx
                Yp[unsafe_offset = base + t] = endy + offset
                t += 1
                offset = offset - SPACING
                bi += 1
            if half_flag:
                if offset == LENGTH:
                    Xp[unsafe_offset = base + t] = endx
                    Yp[unsafe_offset = base + t] = endy + offset
                    t += 1
                    offset = offset - 1.5 * SPACING
                Xp[unsafe_offset = base + t] = endx
                Yp[unsafe_offset = base + t] = endy + offset
                t += 1
                Xp[unsafe_offset = base + t] = endx + barb_height / 2.0
                Yp[unsafe_offset = base + t] = endy + offset + WIDTH / 4.0
                t += 1
                Xp[unsafe_offset = base + t] = endx
                Yp[unsafe_offset = base + t] = endy + offset
                t += 1
            var ui = Uu[unsafe_offset=i]
            var vi = Vv[unsafe_offset=i]
            var ang = -(atan2(vi, ui) + PI / 2.0)
            var c = cos(-ang)
            var srot = sin(-ang)
            var q = 0
            while q < t:
                var px = Xp[unsafe_offset = base + q]
                var py = Yp[unsafe_offset = base + q]
                Xp[unsafe_offset = base + q] = c * px - srot * py
                Yp[unsafe_offset = base + q] = srot * px + c * py
                q += 1
            i += 1

    var w_fill = 0
    while w_fill < workers:
        fill_work(w_fill)
        w_fill += 1
    var guard = nvert_all
    if guard < 0:
        raise Error("barbs_batch: impossible")
    return Python.tuple(n_flags_a, n_barbs_a, half_a, empty_a, offsets, xa, ya)


def barbs_batch(
    u_obj: PythonObject, v_obj: PythonObject, flip_obj: PythonObject
) raises -> PythonObject:
    """Trampoline: CSR barb verts at unit staff length."""
    return _barbs_batch_impl(u_obj, v_obj, flip_obj)
