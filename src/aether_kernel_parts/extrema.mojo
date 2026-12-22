"""8-neighbour flags and geodesic-disk uniqueness (parallelize in impl, not export)."""

from std.math import cos, sin, sqrt
from std.python import Python, PythonObject
from std.python.numpy import from_numpy_array

from aether_kernel_parts.common import _imod, _nworkers, _writable_1d

comptime DEG2RAD = 0.017453292519943295
comptime PI = 3.141592653589793
comptime XYZ_EPS = 1.0e-15


def _extrema_flags_impl(
    z_obj: PythonObject, meta_obj: PythonObject
) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var z = _writable_1d(np, z_obj, np.float64)
    var ny = Int(py=meta_obj[0])
    var nx = Int(py=meta_obj[1])
    var ncell = ny * nx
    var hi = np.zeros(ncell, dtype=np.uint8)
    var lo = np.zeros(ncell, dtype=np.uint8)
    if ncell < 1 or ny < 1 or nx < 1:
        return Python.tuple(hi, lo)
    var z_s = from_numpy_array[DType.float64](z)
    var hi_s = from_numpy_array[DType.uint8](hi)
    var lo_s = from_numpy_array[DType.uint8](lo)
    var Zp = z_s.unsafe_ptr()
    var Hip = hi_s.unsafe_ptr()
    var Lop = lo_s.unsafe_ptr()
    var workers = _nworkers(ny)
    if workers < 1:
        workers = 1
    var chunk = (ny + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work(w: Int) {var}:
        var j0 = w * chunk
        var j1 = j0 + chunk
        if j1 > ny:
            j1 = ny
        var j = j0
        while j < j1:
            var i = 0
            while i < nx:
                var idx = j * nx + i
                var c = Zp[unsafe_offset=idx]
                if c != c:
                    Hip[unsafe_offset=idx] = 0
                    Lop[unsafe_offset=idx] = 0
                    i += 1
                    continue
                # d_p2_tie / d_p2_boundary: all 8 neighbours required, strict.
                var hi_ok = True
                var lo_ok = True
                var n = 0
                while n < 8:
                    var dj: Int
                    var di: Int
                    if n == 0:
                        dj = -1
                        di = -1
                    elif n == 1:
                        dj = -1
                        di = 0
                    elif n == 2:
                        dj = -1
                        di = 1
                    elif n == 3:
                        dj = 0
                        di = -1
                    elif n == 4:
                        dj = 0
                        di = 1
                    elif n == 5:
                        dj = 1
                        di = -1
                    elif n == 6:
                        dj = 1
                        di = 0
                    else:
                        dj = 1
                        di = 1
                    var jj = j + dj
                    var ii = i + di
                    if jj < 0 or jj >= ny or ii < 0 or ii >= nx:
                        hi_ok = False
                        lo_ok = False
                    else:
                        var v = Zp[unsafe_offset = jj * nx + ii]
                        if v != v or c <= v:
                            hi_ok = False
                        if v != v or c >= v:
                            lo_ok = False
                    n += 1
                if hi_ok:
                    Hip[unsafe_offset=idx] = 1
                else:
                    Hip[unsafe_offset=idx] = 0
                if lo_ok:
                    Lop[unsafe_offset=idx] = 1
                else:
                    Lop[unsafe_offset=idx] = 0
                i += 1
            j += 1

    var _pi_work = 0
    while _pi_work < workers:
        work(_pi_work)
        _pi_work += 1
    var guard = ncell
    if guard < 0:
        raise Error("extrema_flags: impossible")
    return Python.tuple(hi, lo)


def extrema_flags(
    z_obj: PythonObject, meta_obj: PythonObject
) raises -> PythonObject:
    """Trampoline: 8-neighbour H/L uint8 masks, length ``ny*nx``."""
    return _extrema_flags_impl(z_obj, meta_obj)


def _extrema_disk_impl(
    z_obj: PythonObject,
    lon_obj: PythonObject,
    lat_obj: PythonObject,
    cand_obj: PythonObject,
    spacing_obj: PythonObject,
    meta_obj: PythonObject,
) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var z = _writable_1d(np, z_obj, np.float64)
    var lon = _writable_1d(np, lon_obj, np.float64)
    var lat = _writable_1d(np, lat_obj, np.float64)
    var cand_i = _writable_1d(np, cand_obj[0], np.int32)
    var cand_j = _writable_1d(np, cand_obj[1], np.int32)
    var high = _writable_1d(np, cand_obj[2], np.uint8)
    var di_row = _writable_1d(np, spacing_obj[0], np.float64)
    var dj_row = _writable_1d(np, spacing_obj[1], np.float64)
    var n = Int(py=cand_i.shape[0])
    var ny = Int(py=meta_obj[0])
    var nx = Int(py=meta_obj[1])
    var radius_m = Float64(py=meta_obj[2])
    var earth_m = Float64(py=meta_obj[3])
    var periodic = Bool(py=meta_obj[4])
    var unique = np.zeros(n, dtype=np.uint8)
    var prom = np.zeros(n, dtype=np.float64)
    var ncell = ny * nx
    if n < 1 or ncell < 1:
        return Python.tuple(unique, prom)

    var z_s = from_numpy_array[DType.float64](z)
    var lon_s = from_numpy_array[DType.float64](lon)
    var lat_s = from_numpy_array[DType.float64](lat)
    var ci_s = from_numpy_array[DType.int32](cand_i)
    var cj_s = from_numpy_array[DType.int32](cand_j)
    var hi_s = from_numpy_array[DType.uint8](high)
    var di_s = from_numpy_array[DType.float64](di_row)
    var dj_s = from_numpy_array[DType.float64](dj_row)
    var uq_s = from_numpy_array[DType.uint8](unique)
    var pr_s = from_numpy_array[DType.float64](prom)
    var Zp = z_s.unsafe_ptr()
    var Lonp = lon_s.unsafe_ptr()
    var Latp = lat_s.unsafe_ptr()
    var Cip = ci_s.unsafe_ptr()
    var Cjp = cj_s.unsafe_ptr()
    var Hip = hi_s.unsafe_ptr()
    var Dip = di_s.unsafe_ptr()
    var Djp = dj_s.unsafe_ptr()
    var Uqp = uq_s.unsafe_ptr()
    var Prp = pr_s.unsafe_ptr()

    if radius_m <= 0.0:
        var t0 = 0
        while t0 < n:
            Uqp[unsafe_offset=t0] = 1
            Prp[unsafe_offset=t0] = 0.0
            t0 += 1
        return Python.tuple(unique, prom)

    var alpha = radius_m / earth_m
    if earth_m <= 0.0:
        alpha = PI
    var glob = alpha >= PI
    var cos_r = -1.0
    if not glob:
        cos_r = cos(alpha)

    var ux = np.empty(ncell, dtype=np.float64)
    var uy = np.empty(ncell, dtype=np.float64)
    var uz = np.empty(ncell, dtype=np.float64)
    var ux_s = from_numpy_array[DType.float64](ux)
    var uy_s = from_numpy_array[DType.float64](uy)
    var uz_s = from_numpy_array[DType.float64](uz)
    var Ux = ux_s.unsafe_ptr()
    var Uy = uy_s.unsafe_ptr()
    var Uz = uz_s.unsafe_ptr()
    var xyz_workers = _nworkers(ncell)
    if xyz_workers < 1:
        xyz_workers = 1
    var xyz_chunk = (ncell + xyz_workers - 1) // xyz_workers
    if xyz_chunk < 1:
        xyz_chunk = 1

    def fill_xyz(w: Int) {var}:
        var t0 = w * xyz_chunk
        var t1 = t0 + xyz_chunk
        if t1 > ncell:
            t1 = ncell
        var t = t0
        while t < t1:
            var lon_r = Lonp[unsafe_offset=t] * DEG2RAD
            var lat_r = Latp[unsafe_offset=t] * DEG2RAD
            var cl = cos(lat_r)
            var x = cl * cos(lon_r)
            var y = cl * sin(lon_r)
            var zz = sin(lat_r)
            var nn = sqrt(x * x + y * y + zz * zz)
            if nn > XYZ_EPS:
                x = x / nn
                y = y / nn
                zz = zz / nn
            Ux[unsafe_offset=t] = x
            Uy[unsafe_offset=t] = y
            Uz[unsafe_offset=t] = zz
            t += 1

    var _pi_fill_xyz = 0
    while _pi_fill_xyz < xyz_workers:
        fill_xyz(_pi_fill_xyz)
        _pi_fill_xyz += 1

    var zmin = 0.0
    var zmax = 0.0
    var have_mm = False
    if glob:
        var t = 0
        while t < ncell:
            var v = Zp[unsafe_offset=t]
            if v == v:
                if not have_mm:
                    zmin = v
                    zmax = v
                    have_mm = True
                else:
                    if v < zmin:
                        zmin = v
                    if v > zmax:
                        zmax = v
            t += 1

    var workers = _nworkers(n)
    if workers < 1:
        workers = 1
    var chunk = (n + workers - 1) // workers
    if chunk < 1:
        chunk = 1

    def work(w: Int) {var}:
        var k0 = w * chunk
        var k1 = k0 + chunk
        if k1 > n:
            k1 = n
        var k = k0
        while k < k1:
            var i = Int(Cip[unsafe_offset=k])
            var j = Int(Cjp[unsafe_offset=k])
            var is_high = Hip[unsafe_offset=k] != 0
            if i < 0 or i >= nx or j < 0 or j >= ny:
                Uqp[unsafe_offset=k] = 0
                Prp[unsafe_offset=k] = 0.0
                k += 1
                continue
            var cidx = j * nx + i
            var c = Zp[unsafe_offset=cidx]
            if c != c:
                Uqp[unsafe_offset=k] = 0
                Prp[unsafe_offset=k] = 0.0
                k += 1
                continue
            var unique_k = True
            var min_v = c
            var max_v = c
            var found = False
            if glob:
                if have_mm:
                    found = True
                    min_v = zmin
                    max_v = zmax
                    if is_high:
                        if c < zmax:
                            unique_k = False
                    else:
                        if c > zmin:
                            unique_k = False
            else:
                var di_m = Dip[unsafe_offset=j]
                var dj_m = Djp[unsafe_offset=j]
                if di_m < 1.0:
                    di_m = 1.0
                if dj_m < 1.0:
                    dj_m = 1.0
                var q = radius_m / di_m
                var ni = Int(q)
                if q > 0.0 and Float64(ni) < q:
                    ni = ni + 1
                if ni < 0:
                    ni = 0
                ni = ni + 1
                var qj = radius_m / dj_m
                var nj = Int(qj)
                if qj > 0.0 and Float64(nj) < qj:
                    nj = nj + 1
                if nj < 0:
                    nj = 0
                nj = nj + 1
                if periodic:
                    if ni > nx:
                        ni = nx
                else:
                    var nxm = nx - 1
                    if nxm < 0:
                        nxm = 0
                    if ni > nxm:
                        ni = nxm
                var nym = ny - 1
                if nym < 0:
                    nym = 0
                if nj > nym:
                    nj = nym
                var j0 = j - nj
                if j0 < 0:
                    j0 = 0
                var j1 = j + nj + 1
                if j1 > ny:
                    j1 = ny
                var xc = Ux[unsafe_offset=cidx]
                var yc = Uy[unsafe_offset=cidx]
                var zc = Uz[unsafe_offset=cidx]
                var jj = j0
                while jj < j1:
                    var ii = i - ni
                    var i_end = i + ni + 1
                    while ii < i_end:
                        var ic = ii
                        if periodic:
                            ic = _imod(ii, nx)
                        else:
                            if ii < 0 or ii >= nx:
                                ii += 1
                                continue
                        var idx = jj * nx + ic
                        var v = Zp[unsafe_offset=idx]
                        if v != v:
                            ii += 1
                            continue
                        var is_centre = ic == i and jj == j
                        var in_disk = is_centre
                        if not in_disk:
                            var dot = (
                                Ux[unsafe_offset=idx] * xc
                                + Uy[unsafe_offset=idx] * yc
                                + Uz[unsafe_offset=idx] * zc
                            )
                            if dot >= cos_r:
                                in_disk = True
                        if in_disk:
                            found = True
                            if v < min_v:
                                min_v = v
                            if v > max_v:
                                max_v = v
                            if is_high:
                                if v > c:
                                    unique_k = False
                            else:
                                if v < c:
                                    unique_k = False
                        ii += 1
                    jj += 1
            if not found:
                Uqp[unsafe_offset=k] = 0
                Prp[unsafe_offset=k] = 0.0
            else:
                if unique_k:
                    Uqp[unsafe_offset=k] = 1
                else:
                    Uqp[unsafe_offset=k] = 0
                if is_high:
                    Prp[unsafe_offset=k] = c - min_v
                else:
                    Prp[unsafe_offset=k] = max_v - c
            k += 1

    var _pi_work = 0
    while _pi_work < workers:
        work(_pi_work)
        _pi_work += 1
    var guard = n
    if guard < 0:
        raise Error("extrema_disk_stats: impossible")
    return Python.tuple(unique, prom)


def extrema_disk_stats(
    z_obj: PythonObject,
    lon_obj: PythonObject,
    lat_obj: PythonObject,
    cand_obj: PythonObject,
    spacing_obj: PythonObject,
    meta_obj: PythonObject,
) raises -> PythonObject:
    """Trampoline so ``def_function`` does not see nested ``parallelize``."""
    return _extrema_disk_impl(
        z_obj, lon_obj, lat_obj, cand_obj, spacing_obj, meta_obj
    )
