"""Index-box aggregation COO (cstintrp ``caggrt`` / ``nwgt`` / ``naggrmax``).

Emit ``(dst, src)`` pairs, sort by dest then source (raster order), unique,
cap at ``naggrmax``, row-normalize to equal weights.
"""

from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from aether_kernel_parts.common import _writable_1d, _nworkers
from aether_kernel_parts.ocean_bdy import ocean_neighbor


def _nint_int(x: Float64) -> Int:
    """Fortran ``NINT``: half away from zero (``c2_nint_half``)."""
    if x >= 0.0:
        return Int(x + 0.5)
    return -Int((-x) + 0.5)


def build_aggregation_coo(
    fx_obj: PythonObject,
    fy_obj: PythonObject,
    wet_obj: PythonObject,
    meta_obj: PythonObject,
) raises -> PythonObject:
    """Build equal-weight aggregation COO.

    ``meta_obj`` = ``(nx_d, ny_d, nx_s, ny_s, R, naggrmax,
    webdy, werepeat, nrepeat, nbdy_code)``.
    Empty ``wet`` means all sources are wet.
    """
    var np = Python.import_module("numpy")
    var fx = _writable_1d(np, fx_obj, np.float64)
    var fy = _writable_1d(np, fy_obj, np.float64)
    var wet = np.ascontiguousarray(wet_obj, dtype=np.uint8).reshape(-1)
    if not Bool(py=wet.flags["WRITEABLE"]):
        wet = wet.copy()

    var n_src = Int(py=fx.shape[0])
    var nx_d = Int(py=meta_obj[0])
    var ny_d = Int(py=meta_obj[1])
    var nx_s = Int(py=meta_obj[2])
    var ny_s = Int(py=meta_obj[3])
    var R = Int(py=meta_obj[4])
    var naggrmax = Int(py=meta_obj[5])
    var webdy = Int(py=meta_obj[6]) != 0
    var werepeat = Int(py=meta_obj[7])
    var nrepeat = Int(py=meta_obj[8])
    var nbdy = Int(py=meta_obj[9])
    var use_bdy = webdy or nbdy != 0
    if naggrmax < 1:
        naggrmax = 1
    if R < 0:
        R = 0

    var expected = nx_s * ny_s
    if n_src != expected:
        raise Error("build_aggregation_coo: fx length != nx_s * ny_s")

    var n_wet = Int(py=wet.shape[0])
    var has_wet = n_wet == n_src
    if n_wet == 0:
        wet = np.zeros(1, dtype=np.uint8)
    elif n_wet != n_src:
        raise Error("build_aggregation_coo: wet length != n_src")

    var out = Python.dict()
    if n_src == 0 or nx_d < 1 or ny_d < 1:
        out["row"] = np.zeros(0, dtype=np.int64)
        out["col"] = np.zeros(0, dtype=np.int64)
        out["weight"] = np.zeros(0, dtype=np.float64)
        return out

    var side = 2 * R + 1
    var n_off = side * side
    var cap = n_src * n_off
    var dst_e = np.full(cap, -1, dtype=np.int64)
    var src_e = np.full(cap, -1, dtype=np.int64)

    var fx_s = from_numpy_array[DType.float64](fx)
    var fy_s = from_numpy_array[DType.float64](fy)
    var wet_s = from_numpy_array[DType.uint8](wet)
    var dst_e_s = from_numpy_array[DType.int64](dst_e)
    var src_e_s = from_numpy_array[DType.int64](src_e)

    var fx_p = fx_s.unsafe_ptr()
    var fy_p = fy_s.unsafe_ptr()
    var wet_p = wet_s.unsafe_ptr()
    var dst_e_p = dst_e_s.unsafe_ptr()
    var src_e_p = src_e_s.unsafe_ptr()

    var workers = _nworkers(n_src if n_src > 1 else 1)
    var chunk = (n_src + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var k0 = w * chunk
        var k1 = k0 + chunk
        if k1 > n_src:
            k1 = n_src
        var k = k0
        while k < k1:
            if has_wet and Int(wet_p[unsafe_offset=k]) == 0:
                k += 1
                continue
            var x = fx_p[unsafe_offset=k]
            var y = fy_p[unsafe_offset=k]
            if x != x or y != y:
                k += 1
                continue
            if x > 2.0e9 or x < -2.0e9 or y > 2.0e9 or y < -2.0e9:
                k += 1
                continue
            var icl = _nint_int(x)
            var jcl = _nint_int(y)
            if icl < 0 or icl >= nx_d or jcl < 0 or jcl >= ny_d:
                k += 1
                continue
            var src_flat = Int64(k)
            var slot0 = k * n_off
            var dj = -R
            while dj <= R:
                var di = -R
                while di <= R:
                    var off = (dj + R) * side + (di + R)
                    var id_ = 0
                    var jd = 0
                    var ok: Bool
                    if use_bdy:
                        ocean_neighbor(
                            icl,
                            jcl,
                            di,
                            dj,
                            nx_d,
                            ny_d,
                            webdy,
                            werepeat,
                            nrepeat,
                            nbdy,
                            id_,
                            jd,
                        )
                        ok = True
                    else:
                        id_ = icl + di
                        jd = jcl + dj
                        ok = id_ >= 0 and id_ < nx_d and jd >= 0 and jd < ny_d
                    if ok:
                        var slot = slot0 + off
                        dst_e_p[unsafe_offset=slot] = Int64(jd * nx_d + id_)
                        src_e_p[unsafe_offset=slot] = src_flat
                    di += 1
                dj += 1
            k += 1

    if n_src > 4096 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w = 0
        while w < workers:
            work_chunk(w)
            w += 1

    var n_valid = 0
    var t = 0
    while t < cap:
        if dst_e_p[unsafe_offset=t] >= 0:
            if n_valid != t:
                dst_e_p[unsafe_offset=n_valid] = dst_e_p[unsafe_offset=t]
                src_e_p[unsafe_offset=n_valid] = src_e_p[unsafe_offset=t]
            n_valid += 1
        t += 1

    if n_valid == 0:
        var guard0 = len(fx_s) + len(fy_s) + len(wet_s) + len(dst_e_s) + len(
            src_e_s
        )
        if guard0 < 0:
            raise Error("build_aggregation_coo: impossible span length")
        out["row"] = np.zeros(0, dtype=np.int64)
        out["col"] = np.zeros(0, dtype=np.int64)
        out["weight"] = np.zeros(0, dtype=np.float64)
        return out

    var packed = np.empty(n_valid, dtype=np.int64)
    var packed_s = from_numpy_array[DType.int64](packed)
    var packed_p = packed_s.unsafe_ptr()
    var stride = Int64(n_src)
    var p = 0
    while p < n_valid:
        packed_p[unsafe_offset=p] = (
            dst_e_p[unsafe_offset=p] * stride + src_e_p[unsafe_offset=p]
        )
        p += 1

    var order = np.ascontiguousarray(np.argsort(packed), dtype=np.int64)
    var dst_s = np.empty(n_valid, dtype=np.int64)
    var src_s = np.empty(n_valid, dtype=np.int64)
    var order_s = from_numpy_array[DType.int64](order)
    var dst_s_s = from_numpy_array[DType.int64](dst_s)
    var src_s_s = from_numpy_array[DType.int64](src_s)
    var order_p = order_s.unsafe_ptr()
    var dst_s_p = dst_s_s.unsafe_ptr()
    var src_s_p = src_s_s.unsafe_ptr()

    var g = 0
    while g < n_valid:
        var oi = Int(order_p[unsafe_offset=g])
        dst_s_p[unsafe_offset=g] = dst_e_p[unsafe_offset=oi]
        src_s_p[unsafe_offset=g] = src_e_p[unsafe_offset=oi]
        g += 1

    var n_keep = 0
    var i = 0
    var naggr_i64 = Int64(naggrmax)
    while i < n_valid:
        var d = dst_s_p[unsafe_offset=i]
        var run_kept = Int64(0)
        var last_s = Int64(-1)
        var first = True
        while i < n_valid and dst_s_p[unsafe_offset=i] == d:
            var s = src_s_p[unsafe_offset=i]
            if first or s != last_s:
                if run_kept < naggr_i64:
                    dst_s_p[unsafe_offset=n_keep] = d
                    src_s_p[unsafe_offset=n_keep] = s
                    n_keep += 1
                    run_kept += 1
                last_s = s
                first = False
            i += 1

    if n_keep == 0:
        var guard1 = len(fx_s) + len(fy_s) + len(order_s) + len(dst_s_s)
        if guard1 < 0:
            raise Error("build_aggregation_coo: impossible span length")
        out["row"] = np.zeros(0, dtype=np.int64)
        out["col"] = np.zeros(0, dtype=np.int64)
        out["weight"] = np.zeros(0, dtype=np.float64)
        return out

    var weight = np.empty(n_keep, dtype=np.float64)
    var w_s = from_numpy_array[DType.float64](weight)
    var w_p = w_s.unsafe_ptr()
    var k = 0
    while k < n_keep:
        var d2 = dst_s_p[unsafe_offset=k]
        var k1 = k + 1
        while k1 < n_keep and dst_s_p[unsafe_offset=k1] == d2:
            k1 += 1
        var n = k1 - k
        var ww = 1.0 / Float64(n)
        var u = k
        while u < k1:
            w_p[unsafe_offset=u] = ww
            u += 1
        k = k1

    var guard = len(fx_s) + len(fy_s) + len(wet_s) + len(dst_e_s) + len(src_e_s)
    guard += len(packed_s) + len(order_s) + len(dst_s_s) + len(src_s_s) + len(w_s)
    if guard < 0:
        raise Error("build_aggregation_coo: impossible span length")

    out["row"] = dst_s[0:n_keep]
    out["col"] = src_s[0:n_keep]
    out["weight"] = weight
    return out
