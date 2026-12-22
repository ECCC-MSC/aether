"""PGSM / Spooki FilterDigital separable stencil (X then Y, truncated edges).

Not remap ``stencil.mojo``. Sequential worker loops over leading slabs.
Fortran ``real`` (float32) accumulate.
"""

from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array

from aether_kernel_parts.common import _nworkers, _writable_1d


def stenfilt(
    field_obj: PythonObject,
    fac_obj: PythonObject,
    meta_obj: PythonObject,
) raises -> PythonObject:
    """In-place FilterDigital on C-order ``(n_leading, ny, nx)`` flattened field.

    ``fac_obj`` is ``(half+1, 2*half+1)`` float32 flattened row-major.
    ``meta_obj`` = ``(n_leading, ny, nx, half, npass)``.
    """
    var np = Python.import_module("numpy")
    var field = _writable_1d(np, field_obj, np.float32)
    var fac = _writable_1d(np, fac_obj, np.float32)
    var n_leading = Int(py=meta_obj[0])
    var ny = Int(py=meta_obj[1])
    var nx = Int(py=meta_obj[2])
    var half = Int(py=meta_obj[3])
    var npass = Int(py=meta_obj[4])
    var n_cell = ny * nx
    var fac_stride = 2 * half + 1
    if n_leading < 1 or ny < 1 or nx < 1 or npass < 1:
        return Python.none()

    var field_s = from_numpy_array[DType.float32](field)
    var fac_s = from_numpy_array[DType.float32](fac)
    var Fp = field_s.unsafe_ptr()
    var Wp = fac_s.unsafe_ptr()

    var maxdim = nx
    if ny > maxdim:
        maxdim = ny
    var workers = _nworkers(n_leading)
    if workers < 1:
        workers = 1
    var chunk = (n_leading + workers - 1) // workers
    if chunk < 1:
        chunk = 1
    var tmp_a = np.zeros(Python.tuple(workers, maxdim), dtype=np.float32)
    var tmp_flat = tmp_a.reshape(-1)
    var tmp_s = from_numpy_array[DType.float32](tmp_flat)
    var Tp = tmp_s.unsafe_ptr()

    def work(w: Int) {var}:
        var s0 = w * chunk
        var s1 = s0 + chunk
        if s1 > n_leading:
            s1 = n_leading
        var tbase = w * maxdim
        var s = s0
        while s < s1:
            var base = s * n_cell
            var p = 0
            while p < npass:
                var j = 0
                while j < ny:
                    var i = 1
                    while i < nx - 1:
                        var h = i
                        var right = nx - 1 - i
                        if right < h:
                            h = right
                        if half < h:
                            h = half
                        var acc: Float32 = 0.0
                        var k = -h
                        while k <= h:
                            var idx = base + j * nx + i + k
                            var wi = h * fac_stride + half + k
                            # d_f_mojo_ulp: store the product so it rounds to
                            # float32 before the add (a register FMA does not).
                            Tp[unsafe_offset=tbase] = (
                                Fp[unsafe_offset=idx] * Wp[unsafe_offset=wi]
                            )
                            acc = acc + Tp[unsafe_offset=tbase]
                            k += 1
                        Tp[unsafe_offset = tbase + i] = acc
                        i += 1
                    i = 1
                    while i < nx - 1:
                        Fp[unsafe_offset = base + j * nx + i] = Tp[
                            unsafe_offset = tbase + i
                        ]
                        i += 1
                    j += 1
                var i2 = 0
                while i2 < nx:
                    var j2 = 1
                    while j2 < ny - 1:
                        var h2 = j2
                        var down = ny - 1 - j2
                        if down < h2:
                            h2 = down
                        if half < h2:
                            h2 = half
                        var acc2: Float32 = 0.0
                        var k2 = -h2
                        while k2 <= h2:
                            var idx2 = base + (j2 + k2) * nx + i2
                            var wi2 = h2 * fac_stride + half + k2
                            Tp[unsafe_offset=tbase] = (
                                Fp[unsafe_offset=idx2] * Wp[unsafe_offset=wi2]
                            )
                            acc2 = acc2 + Tp[unsafe_offset=tbase]
                            k2 += 1
                        Tp[unsafe_offset = tbase + j2] = acc2
                        j2 += 1
                    j2 = 1
                    while j2 < ny - 1:
                        Fp[unsafe_offset = base + j2 * nx + i2] = Tp[
                            unsafe_offset = tbase + j2
                        ]
                        j2 += 1
                    i2 += 1
                p += 1
            s += 1

    var _w = 0
    while _w < workers:
        work(_w)
        _w += 1
    var guard = len(field_s) + len(fac_s) + len(tmp_s)
    if guard < 0:
        raise Error("stenfilt: impossible span")
    return Python.none()
