"""SPI GeoScan AVERAGE scatter (celldim 1 centres / celldim 2 AABB).

Parallel path mirrors ``apply_weights``: private per-worker buffers + reduce
(no dest races). Serial path for small ``n``.
"""

from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from std.math import trunc
from aether_kernel_parts.common import _writable_1d, _nworkers


def _spi_round(v: Float64) -> Int:
    """SPI ``ROUND(V)`` = ``(int)(V + 0.5)`` (C truncate toward zero)."""
    return Int(trunc(v + 0.5))


def _is_nodata(v: Float64, nodata: Float64, nodata_is_nan: Bool) -> Bool:
    if v != v:  # NaN
        return True
    if nodata_is_nan:
        return False
    return v == nodata


def spi_scatter_celldim1(
    field_obj: PythonObject,
    di_obj: PythonObject,
    dj_obj: PythonObject,
    buffer_obj: PythonObject,
    accum_obj: PythonObject,
    meta_obj: PythonObject,
) raises -> PythonObject:
    """In-place ROUND scatter.

    ``meta_obj`` = ``(nx, ny, nodata)``. Caller zeros field where wet=0.
    """
    var np = Python.import_module("numpy")
    var field = _writable_1d(np, field_obj, np.float64)
    var di = _writable_1d(np, di_obj, np.float64)
    var dj = _writable_1d(np, dj_obj, np.float64)
    var buffer = _writable_1d(np, buffer_obj, np.float64)
    var accum = _writable_1d(np, accum_obj, np.int32)
    var n = Int(py=field.shape[0])
    var nx = Int(py=meta_obj[0])
    var ny = Int(py=meta_obj[1])
    var nodata = Float64(py=meta_obj[2])
    var nodata_is_nan = nodata != nodata
    var n_dst = nx * ny

    var field_s = from_numpy_array[DType.float64](field)
    var di_s = from_numpy_array[DType.float64](di)
    var dj_s = from_numpy_array[DType.float64](dj)
    var buf_s = from_numpy_array[DType.float64](buffer)
    var acc_s = from_numpy_array[DType.int32](accum)

    var field_p = field_s.unsafe_ptr()
    var di_p = di_s.unsafe_ptr()
    var dj_p = dj_s.unsafe_ptr()
    var buf_p = buf_s.unsafe_ptr()
    var acc_p = acc_s.unsafe_ptr()

    if n > 8192 and n_dst > 0:
        var workers = _nworkers(64)
        if workers > n:
            workers = n
        if workers < 1:
            workers = 1
        var loc_buf = np.zeros(Python.tuple(workers, n_dst), dtype=np.float64)
        var loc_acc = np.zeros(Python.tuple(workers, n_dst), dtype=np.int32)
        var loc_buf_flat = loc_buf.reshape(-1)
        var loc_acc_flat = loc_acc.reshape(-1)
        var loc_buf_s = from_numpy_array[DType.float64](loc_buf_flat)
        var loc_acc_s = from_numpy_array[DType.int32](loc_acc_flat)
        var loc_buf_p = loc_buf_s.unsafe_ptr()
        var loc_acc_p = loc_acc_s.unsafe_ptr()
        var chunk = (n + workers - 1) // workers
        if chunk < 1:
            chunk = 1

        def work_chunk(w: Int) {var}:
            var k0 = w * chunk
            var k1 = k0 + chunk
            if k1 > n:
                k1 = n
            var base = w * n_dst
            var k = k0
            while k < k1:
                var vx = field_p[unsafe_offset=k]
                if not _is_nodata(vx, nodata, nodata_is_nan):
                    var dxi = di_p[unsafe_offset=k]
                    var dyj = dj_p[unsafe_offset=k]
                    if dxi == dxi and dyj == dyj:
                        var ii = _spi_round(dxi)
                        var jj = _spi_round(dyj)
                        if ii >= 0 and ii < nx and jj >= 0 and jj < ny:
                            var dst = base + jj * nx + ii
                            loc_buf_p[unsafe_offset=dst] = loc_buf_p[
                                unsafe_offset=dst
                            ] + vx
                            loc_acc_p[unsafe_offset=dst] = loc_acc_p[
                                unsafe_offset=dst
                            ] + 1
                k += 1

        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
        var i = 0
        while i < n_dst:
            var sum_v = 0.0
            var cnt: Int32 = 0
            var w2 = 0
            while w2 < workers:
                var oi = w2 * n_dst + i
                sum_v = sum_v + loc_buf_p[unsafe_offset=oi]
                cnt = cnt + loc_acc_p[unsafe_offset=oi]
                w2 += 1
            if cnt > 0:
                var cur = buf_p[unsafe_offset=i]
                if _is_nodata(cur, nodata, nodata_is_nan):
                    buf_p[unsafe_offset=i] = 0.0
                buf_p[unsafe_offset=i] = buf_p[unsafe_offset=i] + sum_v
                acc_p[unsafe_offset=i] = acc_p[unsafe_offset=i] + cnt
            i += 1
        var guard = len(loc_buf_s) + len(loc_acc_s)
        if guard < 0:
            raise Error("spi_scatter_celldim1: impossible local span")
    else:
        var k = 0
        while k < n:
            var vx = field_p[unsafe_offset=k]
            if not _is_nodata(vx, nodata, nodata_is_nan):
                var dxi = di_p[unsafe_offset=k]
                var dyj = dj_p[unsafe_offset=k]
                if dxi == dxi and dyj == dyj:
                    var ii = _spi_round(dxi)
                    var jj = _spi_round(dyj)
                    if ii >= 0 and ii < nx and jj >= 0 and jj < ny:
                        var dst = jj * nx + ii
                        var cur = buf_p[unsafe_offset=dst]
                        if _is_nodata(cur, nodata, nodata_is_nan):
                            buf_p[unsafe_offset=dst] = 0.0
                        buf_p[unsafe_offset=dst] = buf_p[unsafe_offset=dst] + vx
                        acc_p[unsafe_offset=dst] = acc_p[unsafe_offset=dst] + 1
            k += 1
    return Python.none()


def spi_scatter_celldim2(
    field_obj: PythonObject,
    boxes_obj: PythonObject,
    buffer_obj: PythonObject,
    accum_obj: PythonObject,
    meta_obj: PythonObject,
) raises -> PythonObject:
    """In-place AABB paint.

    ``boxes_obj`` shape ``(n, 4)`` int64: di0, dj0, di1, dj1 per source.
    ``meta_obj`` = ``(nx, ny, wrap, nodata)`` with wrap as 0/1 int.
    """
    var np = Python.import_module("numpy")
    var field = _writable_1d(np, field_obj, np.float64)
    var boxes = np.ascontiguousarray(boxes_obj, dtype=np.int64)
    if Int(py=boxes.ndim) != 2 or Int(py=boxes.shape[1]) != 4:
        raise Error("spi_scatter_celldim2: boxes must be (n, 4)")
    var buffer = _writable_1d(np, buffer_obj, np.float64)
    var accum = _writable_1d(np, accum_obj, np.int32)
    var n = Int(py=field.shape[0])
    var nx = Int(py=meta_obj[0])
    var ny = Int(py=meta_obj[1])
    var wrap = Int(py=meta_obj[2]) != 0
    var nodata = Float64(py=meta_obj[3])
    var nodata_is_nan = nodata != nodata
    var n_dst = nx * ny

    var boxes_flat = boxes.reshape(-1)
    var field_s = from_numpy_array[DType.float64](field)
    var box_s = from_numpy_array[DType.int64](boxes_flat)
    var buf_s = from_numpy_array[DType.float64](buffer)
    var acc_s = from_numpy_array[DType.int32](accum)

    var field_p = field_s.unsafe_ptr()
    var box_p = box_s.unsafe_ptr()
    var buf_p = buf_s.unsafe_ptr()
    var acc_p = acc_s.unsafe_ptr()

    if n > 1024 and n_dst > 0:
        var workers = _nworkers(64)
        if workers > n:
            workers = n
        if workers < 1:
            workers = 1
        var loc_buf = np.zeros(Python.tuple(workers, n_dst), dtype=np.float64)
        var loc_acc = np.zeros(Python.tuple(workers, n_dst), dtype=np.int32)
        var loc_buf_flat = loc_buf.reshape(-1)
        var loc_acc_flat = loc_acc.reshape(-1)
        var loc_buf_s = from_numpy_array[DType.float64](loc_buf_flat)
        var loc_acc_s = from_numpy_array[DType.int32](loc_acc_flat)
        var loc_buf_p = loc_buf_s.unsafe_ptr()
        var loc_acc_p = loc_acc_s.unsafe_ptr()
        var chunk = (n + workers - 1) // workers
        if chunk < 1:
            chunk = 1

        def work_chunk(w: Int) {var}:
            var k0 = w * chunk
            var k1 = k0 + chunk
            if k1 > n:
                k1 = n
            var base = w * n_dst
            var k = k0
            while k < k1:
                var vx = field_p[unsafe_offset=k]
                if not _is_nodata(vx, nodata, nodata_is_nan):
                    var b = k * 4
                    var di0 = Int(box_p[unsafe_offset=b])
                    var dj0 = Int(box_p[unsafe_offset=b + 1])
                    var di1 = Int(box_p[unsafe_offset=b + 2])
                    var dj1 = Int(box_p[unsafe_offset=b + 3])
                    if not (di0 >= nx or dj0 >= ny or di1 < 0 or dj1 < 0):
                        if not ((di0 < 0 and di1 > nx) or (dj0 < 0 and dj1 > ny)):
                            if di0 < 0:
                                di0 = 0
                            if dj0 < 0:
                                dj0 = 0
                            if di1 > nx - 1:
                                di1 = nx - 1
                            if dj1 > ny - 1:
                                dj1 = ny - 1
                            var n2 = nx >> 1
                            if wrap and di0 < n2 and di1 > n2 and (di1 - di0) > n2:
                                var tmp = di0
                                di0 = di1
                                di1 = tmp + nx
                            var jd = dj0
                            while jd <= dj1:
                                var id_ = di0
                                while id_ <= di1:
                                    var ii = id_
                                    if ii >= nx:
                                        ii = ii - nx
                                    if ii >= 0 and ii < nx and jd >= 0 and jd < ny:
                                        var dst = base + jd * nx + ii
                                        loc_buf_p[unsafe_offset=dst] = loc_buf_p[
                                            unsafe_offset=dst
                                        ] + vx
                                        loc_acc_p[unsafe_offset=dst] = loc_acc_p[
                                            unsafe_offset=dst
                                        ] + 1
                                    id_ += 1
                                jd += 1
                k += 1

        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
        var i2 = 0
        while i2 < n_dst:
            var sum_v2 = 0.0
            var cnt2: Int32 = 0
            var w3 = 0
            while w3 < workers:
                var oi2 = w3 * n_dst + i2
                sum_v2 = sum_v2 + loc_buf_p[unsafe_offset=oi2]
                cnt2 = cnt2 + loc_acc_p[unsafe_offset=oi2]
                w3 += 1
            if cnt2 > 0:
                var cur2 = buf_p[unsafe_offset=i2]
                if _is_nodata(cur2, nodata, nodata_is_nan):
                    buf_p[unsafe_offset=i2] = 0.0
                buf_p[unsafe_offset=i2] = buf_p[unsafe_offset=i2] + sum_v2
                acc_p[unsafe_offset=i2] = acc_p[unsafe_offset=i2] + cnt2
            i2 += 1
        var guard = len(loc_buf_s) + len(loc_acc_s)
        if guard < 0:
            raise Error("spi_scatter_celldim2: impossible local span")
    else:
        var k = 0
        while k < n:
            var vx = field_p[unsafe_offset=k]
            if not _is_nodata(vx, nodata, nodata_is_nan):
                var b = k * 4
                var di0 = Int(box_p[unsafe_offset=b])
                var dj0 = Int(box_p[unsafe_offset=b + 1])
                var di1 = Int(box_p[unsafe_offset=b + 2])
                var dj1 = Int(box_p[unsafe_offset=b + 3])
                if not (di0 >= nx or dj0 >= ny or di1 < 0 or dj1 < 0):
                    if not ((di0 < 0 and di1 > nx) or (dj0 < 0 and dj1 > ny)):
                        if di0 < 0:
                            di0 = 0
                        if dj0 < 0:
                            dj0 = 0
                        if di1 > nx - 1:
                            di1 = nx - 1
                        if dj1 > ny - 1:
                            dj1 = ny - 1
                        var n2 = nx >> 1
                        if wrap and di0 < n2 and di1 > n2 and (di1 - di0) > n2:
                            var tmp = di0
                            di0 = di1
                            di1 = tmp + nx
                        var jd = dj0
                        while jd <= dj1:
                            var id_ = di0
                            while id_ <= di1:
                                var ii = id_
                                if ii >= nx:
                                    ii = ii - nx
                                if ii >= 0 and ii < nx and jd >= 0 and jd < ny:
                                    var dst = jd * nx + ii
                                    var cur = buf_p[unsafe_offset=dst]
                                    if _is_nodata(cur, nodata, nodata_is_nan):
                                        buf_p[unsafe_offset=dst] = 0.0
                                    buf_p[unsafe_offset=dst] = buf_p[
                                        unsafe_offset=dst
                                    ] + vx
                                    acc_p[unsafe_offset=dst] = acc_p[
                                        unsafe_offset=dst
                                    ] + 1
                                id_ += 1
                            jd += 1
            k += 1
    return Python.none()
