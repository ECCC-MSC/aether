"""RPN grid projections (E / PS / T / Lambert)."""

from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from std.math import sin, cos, atan2, asin, atan, sqrt, tan, floor, abs
from aether_kernel_parts.common import _writable_1d, _nworkers


# --- RPN grid projections (parity with aether.rpn_grids NumPy) ---------------

comptime _DEG2RAD = 0.017453292519943295
comptime _RAD2DEG = 57.29577951308232
comptime _PS_EARTH_RADIUS = 6.371e6
comptime _PS_SCALE_60 = 1.866025
comptime _T_EARTH_RADIUS = 6_371_000.0
comptime _LAMBERT_R = 6_370_997.0


def _wrap_lon(lon: Float64) -> Float64:
    """Match ``np.mod(lon + 180, 360) - 180``."""
    var y = lon + 180.0
    y = y - 360.0 * floor(y / 360.0)
    return y - 180.0


def _clip1(z: Float64) -> Float64:
    if z < -1.0:
        return -1.0
    if z > 1.0:
        return 1.0
    return z


def _egrid_rot9(
    xlat1: Float64, xlon1: Float64, xlat2: Float64, xlon2: Float64
) -> Tuple[
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
    Float64,
]:
    """Row-major 3×3 rotation matching ``egrid_rot_matrix``."""
    var lat1 = xlat1 * _DEG2RAD
    var lon1 = xlon1 * _DEG2RAD
    var lat2 = xlat2 * _DEG2RAD
    var lon2 = xlon2 * _DEG2RAD
    var clat1 = cos(lat1)
    var clat2 = cos(lat2)
    var x1 = clat1 * cos(lon1)
    var y1 = clat1 * sin(lon1)
    var z1 = sin(lat1)
    var x2 = clat2 * cos(lon2)
    var y2 = clat2 * sin(lon2)
    var z2 = sin(lat2)
    var a = x1 * x2 + y1 * y2 + z1 * z2
    var cx = y1 * z2 - y2 * z1
    var cy = x2 * z1 - x1 * z2
    var cz = x1 * y2 - x2 * y1
    var b = sqrt(cx * cx + cy * cy + cz * cz)
    var c = sqrt(x1 * x1 + y1 * y1 + z1 * z1)
    var ux = ((a * x1) - x2) / b
    var uy = ((a * y1) - y2) / b
    var uz = ((a * z1) - z2) / b
    var d = sqrt(ux * ux + uy * uy + uz * uz)
    var r00 = -x1 / c
    var r01 = -y1 / c
    var r02 = -z1 / c
    var r10 = ux / d
    var r11 = uy / d
    var r12 = uz / d
    var r20 = cx / b
    var r21 = cy / b
    var r22 = cz / b
    return (r00, r01, r02, r10, r11, r12, r20, r21, r22)


def geographic_to_rotated_egrid(
    poles_obj: PythonObject,
    lat_obj: PythonObject,
    lon_obj: PythonObject,
    out_rlat_obj: PythonObject,
    out_rlon_obj: PythonObject,
) raises -> PythonObject:
    """Geographic → rotated E-grid (rlat, rlon). poles=(xlat1,xlon1,xlat2,xlon2)."""
    var np = Python.import_module("numpy")
    var xlat1 = Float64(py=poles_obj[0])
    var xlon1 = Float64(py=poles_obj[1])
    var xlat2 = Float64(py=poles_obj[2])
    var xlon2 = Float64(py=poles_obj[3])
    var lat_a = _writable_1d(np, lat_obj, np.float64)
    var lon_a = _writable_1d(np, lon_obj, np.float64)
    var out_rlat = _writable_1d(np, out_rlat_obj, np.float64)
    var out_rlon = _writable_1d(np, out_rlon_obj, np.float64)
    var n = Int(py=lat_a.shape[0])
    var lat_s = from_numpy_array[DType.float64](lat_a)
    var lon_s = from_numpy_array[DType.float64](lon_a)
    var orlat_s = from_numpy_array[DType.float64](out_rlat)
    var orlon_s = from_numpy_array[DType.float64](out_rlon)
    var lat_p = lat_s.unsafe_ptr()
    var lon_p = lon_s.unsafe_ptr()
    var orlat_p = orlat_s.unsafe_ptr()
    var orlon_p = orlon_s.unsafe_ptr()
    var rot = _egrid_rot9(xlat1, xlon1, xlat2, xlon2)
    var r00 = rot[0]
    var r01 = rot[1]
    var r02 = rot[2]
    var r10 = rot[3]
    var r11 = rot[4]
    var r12 = rot[5]
    var r20 = rot[6]
    var r21 = rot[7]
    var r22 = rot[8]

    var workers = _nworkers(n if n > 1 else 1)
    var chunk = (n + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n:
            i1 = n
        var i = i0
        while i < i1:
            var lat = lat_p[unsafe_offset=i]
            var lon = _wrap_lon(lon_p[unsafe_offset=i])
            var clat = cos(lat * _DEG2RAD)
            var gx = clat * cos(lon * _DEG2RAD)
            var gy = clat * sin(lon * _DEG2RAD)
            var gz = sin(lat * _DEG2RAD)
            var rx = r00 * gx + r01 * gy + r02 * gz
            var ry = r10 * gx + r11 * gy + r12 * gz
            var rz = r20 * gx + r21 * gy + r22 * gz
            orlat_p[unsafe_offset=i] = asin(_clip1(rz)) * _RAD2DEG
            orlon_p[unsafe_offset=i] = _wrap_lon(atan2(ry, rx) * _RAD2DEG)
            i += 1

    if n > 256 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w0 = 0
        while w0 < workers:
            work_chunk(w0)
            w0 += 1
    var guard = len(lat_s) + len(lon_s) + len(orlat_s) + len(orlon_s)
    if guard < 0:
        raise Error("geographic_to_rotated_egrid: impossible span length")
    return Python.none()


def rotated_egrid_to_lonlat(
    poles_obj: PythonObject,
    rlat_obj: PythonObject,
    rlon_obj: PythonObject,
    out_lat_obj: PythonObject,
    out_lon_obj: PythonObject,
) raises -> PythonObject:
    """Rotated E → geographic. poles=(xlat1,xlon1,xlat2,xlon2,mesh_flag)."""
    var np = Python.import_module("numpy")
    var xlat1 = Float64(py=poles_obj[0])
    var xlon1 = Float64(py=poles_obj[1])
    var xlat2 = Float64(py=poles_obj[2])
    var xlon2 = Float64(py=poles_obj[3])
    var mesh = Int(py=poles_obj[4]) != 0
    var rlat_a = _writable_1d(np, rlat_obj, np.float64)
    var rlon_a = _writable_1d(np, rlon_obj, np.float64)
    var out_lat = _writable_1d(np, out_lat_obj, np.float64)
    var out_lon = _writable_1d(np, out_lon_obj, np.float64)
    var rlat_s = from_numpy_array[DType.float64](rlat_a)
    var rlon_s = from_numpy_array[DType.float64](rlon_a)
    var olat_s = from_numpy_array[DType.float64](out_lat)
    var olon_s = from_numpy_array[DType.float64](out_lon)
    var rlat_p = rlat_s.unsafe_ptr()
    var rlon_p = rlon_s.unsafe_ptr()
    var olat_p = olat_s.unsafe_ptr()
    var olon_p = olon_s.unsafe_ptr()
    var rot = _egrid_rot9(xlat1, xlon1, xlat2, xlon2)
    var r00 = rot[0]
    var r01 = rot[1]
    var r02 = rot[2]
    var r10 = rot[3]
    var r11 = rot[4]
    var r12 = rot[5]
    var r20 = rot[6]
    var r21 = rot[7]
    var r22 = rot[8]

    var n: Int
    var nlon: Int = 0
    if mesh:
        var nlat = Int(py=rlat_a.shape[0])
        nlon = Int(py=rlon_a.shape[0])
        n = nlat * nlon
    else:
        n = Int(py=rlat_a.shape[0])

    var workers = _nworkers(n if n > 1 else 1)
    var chunk = (n + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n:
            i1 = n
        var i = i0
        while i < i1:
            var rla: Float64
            var rlo: Float64
            if mesh:
                var j = i // nlon
                var k = i - j * nlon
                rla = rlat_p[unsafe_offset=j]
                rlo = rlon_p[unsafe_offset=k]
            else:
                rla = rlat_p[unsafe_offset=i]
                rlo = rlon_p[unsafe_offset=i]
            var clat = cos(rla * _DEG2RAD)
            var rx = clat * cos(rlo * _DEG2RAD)
            var ry = clat * sin(rlo * _DEG2RAD)
            var rz = sin(rla * _DEG2RAD)
            var gx = r00 * rx + r10 * ry + r20 * rz
            var gy = r01 * rx + r11 * ry + r21 * rz
            var gz = r02 * rx + r12 * ry + r22 * rz
            olat_p[unsafe_offset=i] = asin(_clip1(gz)) * _RAD2DEG
            olon_p[unsafe_offset=i] = _wrap_lon(atan2(gy, gx) * _RAD2DEG)
            i += 1

    if n > 256 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w0 = 0
        while w0 < workers:
            work_chunk(w0)
            w0 += 1
    var guard = len(rlat_s) + len(rlon_s) + len(olat_s) + len(olon_s)
    if guard < 0:
        raise Error("rotated_egrid_to_lonlat: impossible span length")
    return Python.none()


def ps_ll_to_xy(
    lat_obj: PythonObject,
    lon_obj: PythonObject,
    opts_obj: PythonObject,
    out_fx_obj: PythonObject,
    out_fy_obj: PythonObject,
) raises -> PythonObject:
    """Geographic → PS 0-based indices. opts=(pi,pj,d60,dgrw,nhem)."""
    var np = Python.import_module("numpy")
    var pi = Float64(py=opts_obj[0])
    var pj = Float64(py=opts_obj[1])
    var d60 = Float64(py=opts_obj[2])
    var dgrw = Float64(py=opts_obj[3])
    var nhem = Int(py=opts_obj[4])
    var lat_a = _writable_1d(np, lat_obj, np.float64)
    var lon_a = _writable_1d(np, lon_obj, np.float64)
    var out_fx = _writable_1d(np, out_fx_obj, np.float64)
    var out_fy = _writable_1d(np, out_fy_obj, np.float64)
    var n = Int(py=lat_a.shape[0])
    var lat_s = from_numpy_array[DType.float64](lat_a)
    var lon_s = from_numpy_array[DType.float64](lon_a)
    var fx_s = from_numpy_array[DType.float64](out_fx)
    var fy_s = from_numpy_array[DType.float64](out_fy)
    var lat_p = lat_s.unsafe_ptr()
    var lon_p = lon_s.unsafe_ptr()
    var fx_p = fx_s.unsafe_ptr()
    var fy_p = fy_s.unsafe_ptr()
    var re = _PS_SCALE_60 * _PS_EARTH_RADIUS / d60
    var math = Python.import_module("math")
    var inf_v = Float64(py=math.inf)

    var workers = _nworkers(n if n > 1 else 1)
    var chunk = (n + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n:
            i1 = n
        var i = i0
        while i < i1:
            var glat = lat_p[unsafe_offset=i]
            var glon = _wrap_lon(lon_p[unsafe_offset=i])
            if nhem == 2:
                glat = -glat
                glon = -glon
            var rlon = (glon + dgrw) * _DEG2RAD
            var sinlat = sin(glat * _DEG2RAD)
            if sinlat <= -1.0:
                fx_p[unsafe_offset=i] = cos(rlon) * inf_v + pi - 1.0
                fy_p[unsafe_offset=i] = sin(rlon) * inf_v + pj - 1.0
            else:
                var ratio = (1.0 - sinlat) / (1.0 + sinlat)
                if ratio < 0.0:
                    ratio = 0.0
                var r = re * sqrt(ratio)
                fx_p[unsafe_offset=i] = r * cos(rlon) + pi - 1.0
                fy_p[unsafe_offset=i] = r * sin(rlon) + pj - 1.0
            i += 1

    if n > 256 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w0 = 0
        while w0 < workers:
            work_chunk(w0)
            w0 += 1
    var guard = len(lat_s) + len(lon_s) + len(fx_s) + len(fy_s)
    if guard < 0:
        raise Error("ps_ll_to_xy: impossible span length")
    return Python.none()


def t_ll_to_xy(
    lat_obj: PythonObject,
    lon_obj: PythonObject,
    opts_obj: PythonObject,
    out_x_obj: PythonObject,
    out_y_obj: PythonObject,
) raises -> PythonObject:
    """Geographic → T-grid 1-based indices. opts=(clat,clon,d60,ni,nj)."""
    var np = Python.import_module("numpy")
    var clat0 = Float64(py=opts_obj[0])
    var clon0 = Float64(py=opts_obj[1])
    var d60 = Float64(py=opts_obj[2])
    var ni = Float64(py=opts_obj[3])
    var nj = Float64(py=opts_obj[4])
    var lat_a = _writable_1d(np, lat_obj, np.float64)
    var lon_a = _writable_1d(np, lon_obj, np.float64)
    var out_x = _writable_1d(np, out_x_obj, np.float64)
    var out_y = _writable_1d(np, out_y_obj, np.float64)
    var n = Int(py=lat_a.shape[0])
    var lat_s = from_numpy_array[DType.float64](lat_a)
    var lon_s = from_numpy_array[DType.float64](lon_a)
    var ox_s = from_numpy_array[DType.float64](out_x)
    var oy_s = from_numpy_array[DType.float64](out_y)
    var lat_p = lat_s.unsafe_ptr()
    var lon_p = lon_s.unsafe_ptr()
    var ox_p = ox_s.unsafe_ptr()
    var oy_p = oy_s.unsafe_ptr()
    var sinclat = sin(clat0 * _DEG2RAD)
    var cosclat = cos(clat0 * _DEG2RAD)
    var offsetx = (-ni - 1.0) * 0.5
    var offsety = (-nj - 1.0) * 0.5

    var workers = _nworkers(n if n > 1 else 1)
    var chunk = (n + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work_chunk(w: Int) {var}:
        var i0 = w * chunk
        var i1 = i0 + chunk
        if i1 > n:
            i1 = n
        var i = i0
        while i < i1:
            var la = lat_p[unsafe_offset=i]
            var lo = lon_p[unsafe_offset=i]
            var dlon = (lo - clon0) * _DEG2RAD
            var slat = sin(la * _DEG2RAD)
            var clat_p = cos(la * _DEG2RAD)
            var k = 2.0 / (1.0 + sinclat * slat + cosclat * clat_p * cos(dlon))
            var x = _T_EARTH_RADIUS * k * clat_p * sin(dlon)
            var y = _T_EARTH_RADIUS * k * (cosclat * slat - sinclat * clat_p * cos(dlon))
            ox_p[unsafe_offset=i] = x / d60 - offsetx
            oy_p[unsafe_offset=i] = y / d60 - offsety
            i += 1

    if n > 256 and workers > 1:
        var _pi_work_chunk = 0
        while _pi_work_chunk < workers:
            work_chunk(_pi_work_chunk)
            _pi_work_chunk += 1
    else:
        var w0 = 0
        while w0 < workers:
            work_chunk(w0)
            w0 += 1
    var guard = len(lat_s) + len(lon_s) + len(ox_s) + len(oy_s)
    if guard < 0:
        raise Error("t_ll_to_xy: impossible span length")
    return Python.none()


def _pow_pos(base: Float64, expv: Float64, math: PythonObject) raises -> Float64:
    """``math.pow`` for NumPy ``**`` bit-parity (std exp/log drifts)."""
    return Float64(py=math.pow(base, expv))


def _lambert_cone_n_f(
    latin1: Float64, latin2: Float64, math: PythonObject
) raises -> Tuple[Float64, Float64]:
    var pisur4 = 0.7853981633974483
    var rphi1 = latin1 * _DEG2RAD
    var rphi2 = latin2 * _DEG2RAD
    var n: Float64
    if abs(rphi1 - rphi2) < 1e-14:
        n = sin(rphi1)
    else:
        n = Float64(
            py=math.log(cos(rphi1) / cos(rphi2))
        ) / Float64(
            py=math.log(
                tan(pisur4 + 0.5 * rphi2) / tan(pisur4 + 0.5 * rphi1)
            )
        )
    var rtan = tan(pisur4 + 0.5 * rphi1)
    var f = (cos(rphi1) * _pow_pos(rtan, n, math)) / n
    return (n, f)


def lambert_ll_to_xy_m(
    lat_obj: PythonObject,
    lon_obj: PythonObject,
    opts_obj: PythonObject,
    out_x_obj: PythonObject,
    out_y_obj: PythonObject,
) raises -> PythonObject:
    """Lambert ll→xy metres. opts=(latin1,latin2,yaxislat,yaxislon)."""
    var np = Python.import_module("numpy")
    var math = Python.import_module("math")
    var latin1 = Float64(py=opts_obj[0])
    var latin2 = Float64(py=opts_obj[1])
    var yaxislat = Float64(py=opts_obj[2])
    var yaxislon = Float64(py=opts_obj[3])
    var lat_a = _writable_1d(np, lat_obj, np.float64)
    var lon_a = _writable_1d(np, lon_obj, np.float64)
    var out_x = _writable_1d(np, out_x_obj, np.float64)
    var out_y = _writable_1d(np, out_y_obj, np.float64)
    var n = Int(py=lat_a.shape[0])
    var lat_s = from_numpy_array[DType.float64](lat_a)
    var lon_s = from_numpy_array[DType.float64](lon_a)
    var ox_s = from_numpy_array[DType.float64](out_x)
    var oy_s = from_numpy_array[DType.float64](out_y)
    var lat_p = lat_s.unsafe_ptr()
    var lon_p = lon_s.unsafe_ptr()
    var ox_p = ox_s.unsafe_ptr()
    var oy_p = oy_s.unsafe_ptr()
    var nf = _lambert_cone_n_f(latin1, latin2, math)
    var cone_n = nf[0]
    var f = nf[1]
    var pisur4 = 0.7853981633974483
    var rho0 = _LAMBERT_R * f / _pow_pos(
        tan(pisur4 + yaxislat * _DEG2RAD * 0.5), cone_n, math
    )

    # Sequential: math.pow for ** parity; avoid Python from parallel workers.
    var i = 0
    while i < n:
        var la = lat_p[unsafe_offset=i]
        if la < -89.95:
            la = -89.95
        if la > 89.95:
            la = 89.95
        var lo = lon_p[unsafe_offset=i]
        var rho = _LAMBERT_R * f / _pow_pos(
            tan(pisur4 + la * _DEG2RAD * 0.5), cone_n, math
        )
        var dlon = lo - yaxislon
        if dlon < -180.0:
            dlon = dlon + 360.0
        if dlon > 180.0:
            dlon = dlon - 360.0
        var theta = cone_n * dlon * _DEG2RAD
        ox_p[unsafe_offset=i] = rho * sin(theta)
        oy_p[unsafe_offset=i] = rho0 - rho * cos(theta)
        i += 1
    var guard = len(lat_s) + len(lon_s) + len(ox_s) + len(oy_s)
    if guard < 0:
        raise Error("lambert_ll_to_xy_m: impossible span length")
    return Python.none()


def lambert_xy_m_to_ll(
    x_obj: PythonObject,
    y_obj: PythonObject,
    opts_obj: PythonObject,
    out_lat_obj: PythonObject,
    out_lon_obj: PythonObject,
) raises -> PythonObject:
    """Lambert xy metres→ll. opts=(latin1,latin2,yaxislat,yaxislon)."""
    var np = Python.import_module("numpy")
    var math = Python.import_module("math")
    var latin1 = Float64(py=opts_obj[0])
    var latin2 = Float64(py=opts_obj[1])
    var yaxislat = Float64(py=opts_obj[2])
    var yaxislon = Float64(py=opts_obj[3])
    var x_a = _writable_1d(np, x_obj, np.float64)
    var y_a = _writable_1d(np, y_obj, np.float64)
    var out_lat = _writable_1d(np, out_lat_obj, np.float64)
    var out_lon = _writable_1d(np, out_lon_obj, np.float64)
    var n = Int(py=x_a.shape[0])
    var x_s = from_numpy_array[DType.float64](x_a)
    var y_s = from_numpy_array[DType.float64](y_a)
    var olat_s = from_numpy_array[DType.float64](out_lat)
    var olon_s = from_numpy_array[DType.float64](out_lon)
    var x_p = x_s.unsafe_ptr()
    var y_p = y_s.unsafe_ptr()
    var olat_p = olat_s.unsafe_ptr()
    var olon_p = olon_s.unsafe_ptr()
    var nf = _lambert_cone_n_f(latin1, latin2, math)
    var cone_n = nf[0]
    var f = nf[1]
    var pisur4 = 0.7853981633974483
    var rho0 = _LAMBERT_R * f / _pow_pos(
        tan(pisur4 + yaxislat * _DEG2RAD * 0.5), cone_n, math
    )
    var sgn: Float64 = 1.0
    if cone_n < 0.0:
        sgn = -1.0
    var inv_n = 1.0 / cone_n

    var i = 0
    while i < n:
        var xa = x_p[unsafe_offset=i]
        var ya = y_p[unsafe_offset=i]
        var rho = sgn * sqrt(xa * xa + (rho0 - ya) * (rho0 - ya))
        var theta = atan2(xa, rho0 - ya)
        olat_p[unsafe_offset=i] = (
            2.0 * atan(_pow_pos((_LAMBERT_R * f) / rho, inv_n, math))
            - 0.5 * 3.141592653589793
        ) * _RAD2DEG
        olon_p[unsafe_offset=i] = _wrap_lon(theta / (cone_n * _DEG2RAD) + yaxislon)
        i += 1
    var guard = len(x_s) + len(y_s) + len(olat_s) + len(olon_s)
    if guard < 0:
        raise Error("lambert_xy_m_to_ll: impossible span length")
    return Python.none()

