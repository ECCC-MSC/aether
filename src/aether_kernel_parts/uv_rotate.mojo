"""Mojo compact UV rotate (E panel UV2WD, O UV2WD/WD2UV).

Host path: ``from_numpy_array`` → ``TileTensor(..., row_major(...))`` +
``parallelize`` + ``vectorize`` (same buffer layout ready for a device swap).
"""

from layout import TileTensor, row_major
from std.algorithm import vectorize
from std.math import cos, sin, atan2, sqrt
from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array
from max.algorithm import parallelize

from aether_kernel_parts.common import _nworkers, _writable_1d

comptime DEG2RAD = 0.017453292519943295
comptime RAD2DEG = 57.29577951308232
comptime SIMD_W: Int = 4


def _mod360_deg(dir0: Float64) -> Float64:
    var d = dir0
    while d >= 360.0:
        d = d - 360.0
    while d < 0.0:
        d = d + 360.0
    return d


def _labg_dir_from_uv(u: Float64, v: Float64) -> Float64:
    """librmn ez_llwfgdw for A/B/G/L (zero wind → 0)."""
    if u == 0.0 and v == 0.0:
        return 0.0
    if u == 0.0 and v >= 0.0:
        return 180.0
    if u == 0.0:
        return 0.0
    return _mod360_deg(270.0 - atan2(v, u) * RAD2DEG)


def o_uv2wd_compact(
    uu_obj: PythonObject,
    vv_obj: PythonObject,
    lon_obj: PythonObject,
    lat_obj: PythonObject,
    di_obj: PythonObject,
    dj_obj: PythonObject,
) raises -> PythonObject:
    """Compact O UV2WD: grid UU/VV + di/dj → speed/direction (1-D samples)."""
    var np = Python.import_module("numpy")
    var uu = _writable_1d(np, uu_obj, np.float64)
    var vv = _writable_1d(np, vv_obj, np.float64)
    var lon = _writable_1d(np, lon_obj, np.float64)
    var lat = _writable_1d(np, lat_obj, np.float64)
    var di = np.ascontiguousarray(di_obj, dtype=np.float64)
    var dj = np.ascontiguousarray(dj_obj, dtype=np.float64)
    var n = Int(py=uu.shape[0])
    if Int(py=di.ndim) != 2 or Int(py=di.shape[0]) != n or Int(py=di.shape[1]) != 3:
        raise Error("o_uv2wd_compact: di must be (n,3)")
    var di1 = _writable_1d(np, di, np.float64)
    var dj1 = _writable_1d(np, dj, np.float64)
    var spd = np.empty(n, dtype=np.float64)
    var direction = np.empty(n, dtype=np.float64)
    var uu_s = from_numpy_array[DType.float64](uu)
    var vv_s = from_numpy_array[DType.float64](vv)
    var lon_s = from_numpy_array[DType.float64](lon)
    var lat_s = from_numpy_array[DType.float64](lat)
    var di_s = from_numpy_array[DType.float64](di1)
    var dj_s = from_numpy_array[DType.float64](dj1)
    var spd_s = from_numpy_array[DType.float64](spd)
    var dr_s = from_numpy_array[DType.float64](direction)
    var Uu = TileTensor(uu_s, row_major(n))
    var Vv = TileTensor(vv_s, row_major(n))
    var Lon = TileTensor(lon_s, row_major(n))
    var Lat = TileTensor(lat_s, row_major(n))
    var Di = TileTensor(di_s, row_major(n, 3))
    var Dj = TileTensor(dj_s, row_major(n, 3))
    var Sp = TileTensor(spd_s, row_major(n))
    var Dr = TileTensor(dr_s, row_major(n))
    comptime assert Uu.flat_rank == 1
    comptime assert Vv.flat_rank == 1
    comptime assert Lon.flat_rank == 1
    comptime assert Lat.flat_rank == 1
    comptime assert Di.flat_rank == 2
    comptime assert Dj.flat_rank == 2
    comptime assert Sp.flat_rank == 1
    comptime assert Dr.flat_rank == 1
    var workers = _nworkers(n)
    if workers < 1:
        workers = 1
    if workers > n and n > 0:
        workers = n

    def work(tid: Int) {
        mut Uu, mut Vv, mut Lon, mut Lat, mut Di, mut Dj, mut Sp, mut Dr,
        imm n, imm workers
    }:
        var start = (n * tid) // workers
        var stop = (n * (tid + 1)) // workers
        var i = start
        while i < stop:
            var u = rebind[Scalar[DType.float64]](Uu[i])
            var v = rebind[Scalar[DType.float64]](Vv[i])
            var x = u * rebind[Scalar[DType.float64]](Di[i, 0]) + v * rebind[
                Scalar[DType.float64]
            ](Dj[i, 0])
            var y = u * rebind[Scalar[DType.float64]](Di[i, 1]) + v * rebind[
                Scalar[DType.float64]
            ](Dj[i, 1])
            var z = u * rebind[Scalar[DType.float64]](Di[i, 2]) + v * rebind[
                Scalar[DType.float64]
            ](Dj[i, 2])
            var lon_r = rebind[Scalar[DType.float64]](Lon[i]) * DEG2RAD
            var lat_r = rebind[Scalar[DType.float64]](Lat[i]) * DEG2RAD
            var slon = sin(lon_r)
            var clon = cos(lon_r)
            var slat = sin(lat_r)
            var clat = cos(lat_r)
            var ue = -slon * x + clon * y
            var vn = -slat * clon * x - slat * slon * y + clat * z
            var spd_i = sqrt(ue * ue + vn * vn)
            Sp[i] = rebind[Sp.ElementType](spd_i)
            var dir0: Float64
            if spd_i == 0.0:
                dir0 = 0.0
            elif ue == 0.0 and vn >= 0.0:
                dir0 = 180.0
            elif ue == 0.0:
                dir0 = 0.0
            else:
                dir0 = 270.0 - atan2(vn, ue) * RAD2DEG
            Dr[i] = rebind[Dr.ElementType](_mod360_deg(dir0))
            i += 1

    if n > 0:
        parallelize(work, workers, workers)
    var guard = len(uu_s) + len(vv_s) + len(di_s) + len(dj_s) + len(spd_s) + len(
        dr_s
    )
    if guard < 0:
        raise Error("o_uv2wd_compact: impossible")
    return Python.tuple(spd, direction)


def o_wd2uv_compact(
    spd_obj: PythonObject,
    dir_obj: PythonObject,
    lon_obj: PythonObject,
    lat_obj: PythonObject,
    di_obj: PythonObject,
    dj_obj: PythonObject,
) raises -> PythonObject:
    """Compact O WD2UV: speed/direction + di/dj → grid UU/VV."""
    var np = Python.import_module("numpy")
    var spd = _writable_1d(np, spd_obj, np.float64)
    var direction = _writable_1d(np, dir_obj, np.float64)
    var lon = _writable_1d(np, lon_obj, np.float64)
    var lat = _writable_1d(np, lat_obj, np.float64)
    var di = np.ascontiguousarray(di_obj, dtype=np.float64)
    var dj = np.ascontiguousarray(dj_obj, dtype=np.float64)
    var n = Int(py=spd.shape[0])
    var di1 = _writable_1d(np, di, np.float64)
    var dj1 = _writable_1d(np, dj, np.float64)
    var uu = np.empty(n, dtype=np.float64)
    var vv = np.empty(n, dtype=np.float64)
    var spd_s = from_numpy_array[DType.float64](spd)
    var dr_s = from_numpy_array[DType.float64](direction)
    var lon_s = from_numpy_array[DType.float64](lon)
    var lat_s = from_numpy_array[DType.float64](lat)
    var di_s = from_numpy_array[DType.float64](di1)
    var dj_s = from_numpy_array[DType.float64](dj1)
    var uu_s = from_numpy_array[DType.float64](uu)
    var vv_s = from_numpy_array[DType.float64](vv)
    var Sp = TileTensor(spd_s, row_major(n))
    var Dr = TileTensor(dr_s, row_major(n))
    var Lon = TileTensor(lon_s, row_major(n))
    var Lat = TileTensor(lat_s, row_major(n))
    var Di = TileTensor(di_s, row_major(n, 3))
    var Dj = TileTensor(dj_s, row_major(n, 3))
    var Uu = TileTensor(uu_s, row_major(n))
    var Vv = TileTensor(vv_s, row_major(n))
    comptime assert Sp.flat_rank == 1
    comptime assert Dr.flat_rank == 1
    comptime assert Lon.flat_rank == 1
    comptime assert Lat.flat_rank == 1
    comptime assert Di.flat_rank == 2
    comptime assert Dj.flat_rank == 2
    comptime assert Uu.flat_rank == 1
    comptime assert Vv.flat_rank == 1
    var workers = _nworkers(n)
    if workers < 1:
        workers = 1
    if workers > n and n > 0:
        workers = n

    def work(tid: Int) {
        mut Sp, mut Dr, mut Lon, mut Lat, mut Di, mut Dj, mut Uu, mut Vv,
        imm n, imm workers
    }:
        var start = (n * tid) // workers
        var stop = (n * (tid + 1)) // workers
        var i = start
        while i < stop:
            var psi = (
                270.0 - rebind[Scalar[DType.float64]](Dr[i])
            ) * DEG2RAD
            var s = rebind[Scalar[DType.float64]](Sp[i])
            var ue = cos(psi) * s
            var vn = sin(psi) * s
            var lon_r = rebind[Scalar[DType.float64]](Lon[i]) * DEG2RAD
            var lat_r = rebind[Scalar[DType.float64]](Lat[i]) * DEG2RAD
            var slon = sin(lon_r)
            var clon = cos(lon_r)
            var slat = sin(lat_r)
            var clat = cos(lat_r)
            var x = -slon * ue - slat * clon * vn
            var y = clon * ue - slat * slon * vn
            var z = clat * vn
            Uu[i] = rebind[Uu.ElementType](
                x * rebind[Scalar[DType.float64]](Di[i, 0])
                + y * rebind[Scalar[DType.float64]](Di[i, 1])
                + z * rebind[Scalar[DType.float64]](Di[i, 2])
            )
            Vv[i] = rebind[Vv.ElementType](
                x * rebind[Scalar[DType.float64]](Dj[i, 0])
                + y * rebind[Scalar[DType.float64]](Dj[i, 1])
                + z * rebind[Scalar[DType.float64]](Dj[i, 2])
            )
            i += 1

    if n > 0:
        parallelize(work, workers, workers)
    var guard = len(spd_s) + len(uu_s) + len(vv_s) + len(di_s)
    if guard < 0:
        raise Error("o_wd2uv_compact: impossible")
    return Python.tuple(uu, vv)


def e_uv2wd_compact(
    uu_obj: PythonObject,
    vv_obj: PythonObject,
    lon_obj: PythonObject,
    lat_obj: PythonObject,
    rlon_obj: PythonObject,
    rlat_obj: PythonObject,
    rot_obj: PythonObject,
) raises -> PythonObject:
    """Compact E-like UV2WD with cached rlat/rlon and 3×3 rot (row-major)."""
    var np = Python.import_module("numpy")
    var uu = _writable_1d(np, uu_obj, np.float64)
    var vv = _writable_1d(np, vv_obj, np.float64)
    var lon = _writable_1d(np, lon_obj, np.float64)
    var lat = _writable_1d(np, lat_obj, np.float64)
    var rlon = _writable_1d(np, rlon_obj, np.float64)
    var rlat = _writable_1d(np, rlat_obj, np.float64)
    var rot = _writable_1d(np, np.ascontiguousarray(rot_obj, dtype=np.float64), np.float64)
    var n = Int(py=uu.shape[0])
    var spd = np.empty(n, dtype=np.float64)
    var direction = np.empty(n, dtype=np.float64)
    var uu_s = from_numpy_array[DType.float64](uu)
    var vv_s = from_numpy_array[DType.float64](vv)
    var lon_s = from_numpy_array[DType.float64](lon)
    var lat_s = from_numpy_array[DType.float64](lat)
    var rlon_s = from_numpy_array[DType.float64](rlon)
    var rlat_s = from_numpy_array[DType.float64](rlat)
    var rot_s = from_numpy_array[DType.float64](rot)
    var spd_s = from_numpy_array[DType.float64](spd)
    var dr_s = from_numpy_array[DType.float64](direction)
    var Uu = TileTensor(uu_s, row_major(n))
    var Vv = TileTensor(vv_s, row_major(n))
    var Lon = TileTensor(lon_s, row_major(n))
    var Lat = TileTensor(lat_s, row_major(n))
    var RLon = TileTensor(rlon_s, row_major(n))
    var RLat = TileTensor(rlat_s, row_major(n))
    var Rot = TileTensor(rot_s, row_major(9))
    var Sp = TileTensor(spd_s, row_major(n))
    var Dr = TileTensor(dr_s, row_major(n))
    comptime assert Uu.flat_rank == 1
    comptime assert Vv.flat_rank == 1
    comptime assert Lon.flat_rank == 1
    comptime assert Lat.flat_rank == 1
    comptime assert RLon.flat_rank == 1
    comptime assert RLat.flat_rank == 1
    comptime assert Rot.flat_rank == 1
    comptime assert Sp.flat_rank == 1
    comptime assert Dr.flat_rank == 1
    var r00 = rebind[Scalar[DType.float64]](Rot[0])
    var r01 = rebind[Scalar[DType.float64]](Rot[1])
    var r02 = rebind[Scalar[DType.float64]](Rot[2])
    var r10 = rebind[Scalar[DType.float64]](Rot[3])
    var r11 = rebind[Scalar[DType.float64]](Rot[4])
    var r12 = rebind[Scalar[DType.float64]](Rot[5])
    var r20 = rebind[Scalar[DType.float64]](Rot[6])
    var r21 = rebind[Scalar[DType.float64]](Rot[7])
    var r22 = rebind[Scalar[DType.float64]](Rot[8])
    var workers = _nworkers(n)
    if workers < 1:
        workers = 1
    if workers > n and n > 0:
        workers = n

    def work(tid: Int) {
        mut Uu, mut Vv, mut Lon, mut Lat, mut RLon, mut RLat, mut Sp, mut Dr,
        imm n, imm workers, imm r00, imm r01, imm r02, imm r10, imm r11, imm r12,
        imm r20, imm r21, imm r22
    }:
        var start = (n * tid) // workers
        var stop = (n * (tid + 1)) // workers
        var i = start
        while i < stop:
            var u = rebind[Scalar[DType.float64]](Uu[i])
            var v = rebind[Scalar[DType.float64]](Vv[i])
            var rlon_r = rebind[Scalar[DType.float64]](RLon[i]) * DEG2RAD
            var rlat_r = rebind[Scalar[DType.float64]](RLat[i]) * DEG2RAD
            var slon = sin(rlon_r)
            var clon = cos(rlon_r)
            var slat = sin(rlat_r)
            var clat = cos(rlat_r)
            var xr = -slon * u - slat * clon * v
            var yr = clon * u - slat * slon * v
            var zr = clat * v
            var xg = r00 * xr + r10 * yr + r20 * zr
            var yg = r01 * xr + r11 * yr + r21 * zr
            var zg = r02 * xr + r12 * yr + r22 * zr
            var lon_r = rebind[Scalar[DType.float64]](Lon[i]) * DEG2RAD
            var lat_r = rebind[Scalar[DType.float64]](Lat[i]) * DEG2RAD
            var slon_g = sin(lon_r)
            var clon_g = cos(lon_r)
            var slat_g = sin(lat_r)
            var clat_g = cos(lat_r)
            var ue = -slon_g * xg + clon_g * yg
            var vn = -slat_g * clon_g * xg - slat_g * slon_g * yg + clat_g * zg
            var spd_i = sqrt(ue * ue + vn * vn)
            Sp[i] = rebind[Sp.ElementType](spd_i)
            var dir0: Float64
            if spd_i == 0.0:
                dir0 = 0.0
            elif ue == 0.0 and vn >= 0.0:
                dir0 = 180.0
            elif ue == 0.0:
                dir0 = 0.0
            else:
                dir0 = 270.0 - atan2(vn, ue) * RAD2DEG
            Dr[i] = rebind[Dr.ElementType](_mod360_deg(dir0))
            i += 1

    if n > 0:
        parallelize(work, workers, workers)
    var guard = len(uu_s) + len(spd_s) + len(rot_s)
    if guard < 0:
        raise Error("e_uv2wd_compact: impossible")
    return Python.tuple(spd, direction)


def labg_uv2wd_compact(
    uu_obj: PythonObject,
    vv_obj: PythonObject,
    want_speed_obj: PythonObject,
) raises -> PythonObject:
    """Fused LABG UV2WD (hypot + meteorological direction)."""
    var np = Python.import_module("numpy")
    var uu = _writable_1d(np, uu_obj, np.float64)
    var vv = _writable_1d(np, vv_obj, np.float64)
    var n = Int(py=uu.shape[0])
    var want_speed = Bool(py=want_speed_obj)
    var nspd = n
    if not want_speed:
        nspd = 0
    var spd = np.empty(nspd, dtype=np.float64)
    var direction = np.empty(n, dtype=np.float64)
    var uu_s = from_numpy_array[DType.float64](uu)
    var vv_s = from_numpy_array[DType.float64](vv)
    var spd_s = from_numpy_array[DType.float64](spd)
    var dr_s = from_numpy_array[DType.float64](direction)
    var Uu = TileTensor(uu_s, row_major(n))
    var Vv = TileTensor(vv_s, row_major(n))
    var Sp = TileTensor(spd_s, row_major(nspd))
    var Dr = TileTensor(dr_s, row_major(n))
    comptime assert Uu.flat_rank == 1
    comptime assert Vv.flat_rank == 1
    comptime assert Sp.flat_rank == 1
    comptime assert Dr.flat_rank == 1
    var workers = _nworkers(n)
    if workers < 1:
        workers = 1
    if workers > n and n > 0:
        workers = n

    def work(tid: Int) {mut Uu, mut Vv, mut Sp, mut Dr, imm n, imm workers, imm want_speed}:
        var start = (n * tid) // workers
        var stop = (n * (tid + 1)) // workers
        var count = stop - start

        if want_speed:

            def apply_hypot[width: Int](idx: Int) {mut Uu, mut Vv, mut Sp, imm start}:
                var i = start + idx
                var a = SIMD[DType.float64, width]()
                var b = SIMD[DType.float64, width]()
                var lane = 0
                while lane < width:
                    a[lane] = rebind[Scalar[DType.float64]](Uu[i + lane])
                    b[lane] = rebind[Scalar[DType.float64]](Vv[i + lane])
                    lane += 1
                var r = sqrt(a * a + b * b)
                lane = 0
                while lane < width:
                    Sp[i + lane] = rebind[Sp.ElementType](r[lane])
                    lane += 1

            vectorize[SIMD_W](count, apply_hypot)

        def apply_dir[width: Int](idx: Int) {mut Uu, mut Vv, mut Dr, imm start}:
            var i = start + idx
            var k = 0
            while k < width:
                var u = rebind[Scalar[DType.float64]](Uu[i + k])
                var v = rebind[Scalar[DType.float64]](Vv[i + k])
                Dr[i + k] = rebind[Dr.ElementType](_labg_dir_from_uv(u, v))
                k += 1

        vectorize[SIMD_W](count, apply_dir)

    if n > 0:
        parallelize(work, workers, workers)
    var guard = len(uu_s) + len(vv_s) + len(spd_s) + len(dr_s)
    if guard < 0:
        raise Error("labg_uv2wd_compact: impossible")
    return Python.tuple(spd, direction)


def n_uv2wd_compact(
    uu_obj: PythonObject,
    vv_obj: PythonObject,
    lon_obj: PythonObject,
    dgrw_obj: PythonObject,
    want_speed_obj: PythonObject,
) raises -> PythonObject:
    """Fused N UV2WD (hypot + lon+dgrw meteorological direction)."""
    var np = Python.import_module("numpy")
    var uu = _writable_1d(np, uu_obj, np.float64)
    var vv = _writable_1d(np, vv_obj, np.float64)
    var lon = _writable_1d(np, lon_obj, np.float64)
    var n = Int(py=uu.shape[0])
    var dgrw = Float64(py=dgrw_obj)
    var want_speed = Bool(py=want_speed_obj)
    var nspd = n
    if not want_speed:
        nspd = 0
    var spd = np.empty(nspd, dtype=np.float64)
    var direction = np.empty(n, dtype=np.float64)
    var uu_s = from_numpy_array[DType.float64](uu)
    var vv_s = from_numpy_array[DType.float64](vv)
    var lon_s = from_numpy_array[DType.float64](lon)
    var spd_s = from_numpy_array[DType.float64](spd)
    var dr_s = from_numpy_array[DType.float64](direction)
    var Uu = TileTensor(uu_s, row_major(n))
    var Vv = TileTensor(vv_s, row_major(n))
    var Lon = TileTensor(lon_s, row_major(n))
    var Sp = TileTensor(spd_s, row_major(nspd))
    var Dr = TileTensor(dr_s, row_major(n))
    comptime assert Uu.flat_rank == 1
    comptime assert Vv.flat_rank == 1
    comptime assert Lon.flat_rank == 1
    comptime assert Sp.flat_rank == 1
    comptime assert Dr.flat_rank == 1
    var workers = _nworkers(n)
    if workers < 1:
        workers = 1
    if workers > n and n > 0:
        workers = n

    def work(tid: Int) {
        mut Uu, mut Vv, mut Lon, mut Sp, mut Dr, imm n, imm workers, imm want_speed,
        imm dgrw
    }:
        var start = (n * tid) // workers
        var stop = (n * (tid + 1)) // workers
        var count = stop - start

        if want_speed:

            def apply_hypot[width: Int](idx: Int) {mut Uu, mut Vv, mut Sp, imm start}:
                var i = start + idx
                var a = SIMD[DType.float64, width]()
                var b = SIMD[DType.float64, width]()
                var lane = 0
                while lane < width:
                    a[lane] = rebind[Scalar[DType.float64]](Uu[i + lane])
                    b[lane] = rebind[Scalar[DType.float64]](Vv[i + lane])
                    lane += 1
                var r = sqrt(a * a + b * b)
                lane = 0
                while lane < width:
                    Sp[i + lane] = rebind[Sp.ElementType](r[lane])
                    lane += 1

            vectorize[SIMD_W](count, apply_hypot)

        def apply_dir[width: Int](idx: Int) {
            mut Uu, mut Vv, mut Lon, mut Dr, imm start, imm dgrw
        }:
            var i = start + idx
            var k = 0
            while k < width:
                var u = rebind[Scalar[DType.float64]](Uu[i + k])
                var v = rebind[Scalar[DType.float64]](Vv[i + k])
                var lo = rebind[Scalar[DType.float64]](Lon[i + k])
                var dir0: Float64
                if u == 0.0 and v == 0.0:
                    dir0 = 0.0
                elif u == 0.0 and v >= 0.0:
                    dir0 = lo + dgrw - 90.0
                elif u == 0.0:
                    dir0 = lo + dgrw + 90.0
                else:
                    dir0 = lo + dgrw - atan2(v, u) * RAD2DEG
                Dr[i + k] = rebind[Dr.ElementType](_mod360_deg(dir0))
                k += 1

        vectorize[SIMD_W](count, apply_dir)

    if n > 0:
        parallelize(work, workers, workers)
    var guard = len(uu_s) + len(vv_s) + len(lon_s) + len(spd_s) + len(dr_s)
    if guard < 0:
        raise Error("n_uv2wd_compact: impossible")
    return Python.tuple(spd, direction)


def s_uv2wd_compact(
    uu_obj: PythonObject,
    vv_obj: PythonObject,
    lon_obj: PythonObject,
    dgrw_obj: PythonObject,
    want_speed_obj: PythonObject,
) raises -> PythonObject:
    """Fused S UV2WD (hypot + 180-lon+dgrw meteorological direction)."""
    var np = Python.import_module("numpy")
    var uu = _writable_1d(np, uu_obj, np.float64)
    var vv = _writable_1d(np, vv_obj, np.float64)
    var lon = _writable_1d(np, lon_obj, np.float64)
    var n = Int(py=uu.shape[0])
    var dgrw = Float64(py=dgrw_obj)
    var want_speed = Bool(py=want_speed_obj)
    var nspd = n
    if not want_speed:
        nspd = 0
    var spd = np.empty(nspd, dtype=np.float64)
    var direction = np.empty(n, dtype=np.float64)
    var uu_s = from_numpy_array[DType.float64](uu)
    var vv_s = from_numpy_array[DType.float64](vv)
    var lon_s = from_numpy_array[DType.float64](lon)
    var spd_s = from_numpy_array[DType.float64](spd)
    var dr_s = from_numpy_array[DType.float64](direction)
    var Uu = TileTensor(uu_s, row_major(n))
    var Vv = TileTensor(vv_s, row_major(n))
    var Lon = TileTensor(lon_s, row_major(n))
    var Sp = TileTensor(spd_s, row_major(nspd))
    var Dr = TileTensor(dr_s, row_major(n))
    comptime assert Uu.flat_rank == 1
    comptime assert Vv.flat_rank == 1
    comptime assert Lon.flat_rank == 1
    comptime assert Sp.flat_rank == 1
    comptime assert Dr.flat_rank == 1
    var workers = _nworkers(n)
    if workers < 1:
        workers = 1
    if workers > n and n > 0:
        workers = n

    def work(tid: Int) {
        mut Uu, mut Vv, mut Lon, mut Sp, mut Dr, imm n, imm workers, imm want_speed,
        imm dgrw
    }:
        var start = (n * tid) // workers
        var stop = (n * (tid + 1)) // workers
        var count = stop - start

        if want_speed:

            def apply_hypot[width: Int](idx: Int) {mut Uu, mut Vv, mut Sp, imm start}:
                var i = start + idx
                var a = SIMD[DType.float64, width]()
                var b = SIMD[DType.float64, width]()
                var lane = 0
                while lane < width:
                    a[lane] = rebind[Scalar[DType.float64]](Uu[i + lane])
                    b[lane] = rebind[Scalar[DType.float64]](Vv[i + lane])
                    lane += 1
                var r = sqrt(a * a + b * b)
                lane = 0
                while lane < width:
                    Sp[i + lane] = rebind[Sp.ElementType](r[lane])
                    lane += 1

            vectorize[SIMD_W](count, apply_hypot)

        def apply_dir[width: Int](idx: Int) {
            mut Uu, mut Vv, mut Lon, mut Dr, imm start, imm dgrw
        }:
            var i = start + idx
            var k = 0
            while k < width:
                var u = rebind[Scalar[DType.float64]](Uu[i + k])
                var v = rebind[Scalar[DType.float64]](Vv[i + k])
                var lo = rebind[Scalar[DType.float64]](Lon[i + k])
                var dir0: Float64
                if u == 0.0 and v == 0.0:
                    dir0 = 0.0
                elif u == 0.0 and v >= 0.0:
                    dir0 = 90.0 - lo + dgrw
                elif u == 0.0:
                    dir0 = 270.0 - lo + dgrw
                else:
                    dir0 = 180.0 - lo + dgrw - atan2(v, u) * RAD2DEG
                Dr[i + k] = rebind[Dr.ElementType](_mod360_deg(dir0))
                k += 1

        vectorize[SIMD_W](count, apply_dir)

    if n > 0:
        parallelize(work, workers, workers)
    var guard = len(uu_s) + len(vv_s) + len(lon_s) + len(spd_s) + len(dr_s)
    if guard < 0:
        raise Error("s_uv2wd_compact: impossible")
    return Python.tuple(spd, direction)
