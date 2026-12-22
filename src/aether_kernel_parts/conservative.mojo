"""Rectilinear and polygon conservative weight builders."""

from std.python import Python, PythonObject
from std.collections import Array


def _sin_deg(deg: Float64) raises -> Float64:
    var math = Python.import_module("math")
    return Float64(py=math.sin(deg * 0.017453292519943295))


def _spherical_rect_area(
    lon0: Float64, lon1: Float64, lat0: Float64, lat1: Float64
) raises -> Float64:
    var dlon = (lon1 - lon0) * 0.017453292519943295
    if dlon <= 0.0:
        return 0.0
    return dlon * (_sin_deg(lat1) - _sin_deg(lat0))


def _overlap_area(
    dlon0: Float64,
    dlon1: Float64,
    dlat0: Float64,
    dlat1: Float64,
    slon0: Float64,
    slon1: Float64,
    slat0: Float64,
    slat1: Float64,
    periodic: Bool,
) raises -> Float64:
    var lat0 = dlat0
    if slat0 > lat0:
        lat0 = slat0
    var lat1 = dlat1
    if slat1 < lat1:
        lat1 = slat1
    if lat1 <= lat0:
        return 0.0
    var total: Float64 = 0.0
    # Lon shifts for dateline (periodic) or identity only
    var nshift = 1
    if periodic:
        nshift = 3
    var si = 0
    while si < nshift:
        var sh: Float64 = 0.0
        if periodic:
            if si == 0:
                sh = -360.0
            elif si == 1:
                sh = 0.0
            else:
                sh = 360.0
        var lo = dlon0
        if slon0 + sh > lo:
            lo = slon0 + sh
        var hi = dlon1
        if slon1 + sh < hi:
            hi = slon1 + sh
        if hi > lo:
            total = total + _spherical_rect_area(lo, hi, lat0, lat1)
        si += 1
    return total


def build_conservative_weights(
    src_lon_e_obj: PythonObject,
    src_lat_e_obj: PythonObject,
    dst_lon_e_obj: PythonObject,
    dst_lat_e_obj: PythonObject,
    periodic_obj: PythonObject,
    normalize_obj: PythonObject,
) raises -> PythonObject:
    """Rectilinear conservative COO (georef w=A_ov/A_src). List accumulation.

    Uses lat/lon edge binary search (and ±360° for periodic lon) so cost is
    O(n_dst × overlaps), not O(n_dst × n_src).
    """
    var np = Python.import_module("numpy")
    var src_lon_e = np.ascontiguousarray(src_lon_e_obj, dtype=np.float64).reshape(-1)
    var src_lat_e = np.ascontiguousarray(src_lat_e_obj, dtype=np.float64).reshape(-1)
    var dst_lon_e = np.ascontiguousarray(dst_lon_e_obj, dtype=np.float64).reshape(-1)
    var dst_lat_e = np.ascontiguousarray(dst_lat_e_obj, dtype=np.float64).reshape(-1)
    var periodic = Bool(py=periodic_obj)
    var normalize = Bool(py=normalize_obj)

    var nx_s = Int(py=src_lon_e.shape[0]) - 1
    var ny_s = Int(py=src_lat_e.shape[0]) - 1
    var nx_d = Int(py=dst_lon_e.shape[0]) - 1
    var ny_d = Int(py=dst_lat_e.shape[0]) - 1
    if nx_s < 1 or ny_s < 1 or nx_d < 1 or ny_d < 1:
        var empty = Python.dict()
        empty["row"] = np.asarray(Python.list(), dtype=np.int64)
        empty["col"] = np.asarray(Python.list(), dtype=np.int64)
        empty["weight"] = np.asarray(Python.list(), dtype=np.float64)
        return empty

    # Source cell areas (Python list of floats for safe indexing)
    var src_areas = Python.list()
    var js = 0
    while js < ny_s:
        var slat0 = Float64(py=src_lat_e[js])
        var slat1 = Float64(py=src_lat_e[js + 1])
        var is_ = 0
        while is_ < nx_s:
            var a = _spherical_rect_area(
                Float64(py=src_lon_e[is_]),
                Float64(py=src_lon_e[is_ + 1]),
                slat0,
                slat1,
            )
            src_areas.append(a)
            is_ += 1
        js += 1

    var rows = Python.list()
    var cols = Python.list()
    var wts = Python.list()
    var n_dst = ny_d * nx_d
    var row_sums = np.zeros(n_dst, dtype=np.float64)

    var jd = 0
    while jd < ny_d:
        var dlat0 = Float64(py=dst_lat_e[jd])
        var dlat1 = Float64(py=dst_lat_e[jd + 1])
        var j0 = Int(py=np.searchsorted(src_lat_e, dlat0, side="right")) - 1
        var j1 = Int(py=np.searchsorted(src_lat_e, dlat1, side="left"))
        if j0 < 0:
            j0 = 0
        if j1 > ny_s:
            j1 = ny_s
        if j0 >= j1:
            j0 = j0 - 1
            if j0 < 0:
                j0 = 0
            j1 = j1 + 1
            if j1 > ny_s:
                j1 = ny_s

        var id_ = 0
        while id_ < nx_d:
            var dlon0 = Float64(py=dst_lon_e[id_])
            var dlon1 = Float64(py=dst_lon_e[id_ + 1])
            var d_idx = jd * nx_d + id_

            # Lon candidates via searchsorted (±360 when periodic)
            var i_cands = Python.list()
            var seen = Python.dict()
            var nshift = 1
            if periodic:
                nshift = 3
            var si = 0
            while si < nshift:
                var sh: Float64 = 0.0
                if periodic:
                    if si == 0:
                        sh = -360.0
                    elif si == 1:
                        sh = 0.0
                    else:
                        sh = 360.0
                var a0 = dlon0 - sh
                var a1 = dlon1 - sh
                var i0 = Int(py=np.searchsorted(src_lon_e, a0, side="right")) - 1
                var i1 = Int(py=np.searchsorted(src_lon_e, a1, side="left"))
                if i0 < 0:
                    i0 = 0
                if i1 > nx_s:
                    i1 = nx_s
                if i0 >= i1:
                    i0 = i0 - 1
                    if i0 < 0:
                        i0 = 0
                    i1 = i1 + 1
                    if i1 > nx_s:
                        i1 = nx_s
                var ii = i0
                while ii < i1:
                    if not Bool(py=seen.__contains__(ii)):
                        seen[ii] = True
                        i_cands.append(ii)
                    ii += 1
                si += 1

            var js2 = j0
            while js2 < j1:
                var slat0 = Float64(py=src_lat_e[js2])
                var slat1 = Float64(py=src_lat_e[js2 + 1])
                var ci = 0
                var n_i = Int(py=len(i_cands))
                while ci < n_i:
                    var is2 = Int(py=i_cands[ci])
                    var a_src = Float64(py=src_areas[js2 * nx_s + is2])
                    if a_src > 0.0:
                        var a_ov = _overlap_area(
                            dlon0,
                            dlon1,
                            dlat0,
                            dlat1,
                            Float64(py=src_lon_e[is2]),
                            Float64(py=src_lon_e[is2 + 1]),
                            slat0,
                            slat1,
                            periodic,
                        )
                        if a_ov > 0.0:
                            var w = a_ov / a_src
                            rows.append(d_idx)
                            cols.append(js2 * nx_s + is2)
                            wts.append(w)
                            row_sums[d_idx] = Float64(py=row_sums[d_idx]) + w
                    ci += 1
                js2 += 1
            id_ += 1
        jd += 1

    if normalize:
        var n = Int(py=len(rows))
        var i = 0
        while i < n:
            var r = Int(py=rows[i])
            var s = Float64(py=row_sums[r])
            if s > 0.0:
                wts[i] = Float64(py=wts[i]) / s
            i += 1

    var out = Python.dict()
    out["row"] = np.asarray(rows, dtype=np.int64)
    out["col"] = np.asarray(cols, dtype=np.int64)
    out["weight"] = np.asarray(wts, dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# Curvilinear / polygon conservative (Sutherland–Hodgman + spherical area)
# ---------------------------------------------------------------------------

comptime _POLY_MAXV = 16
comptime _DEG2RAD_P = 0.017453292519943295  # pi/180


def _poly_cross(ox: Float64, oy: Float64, ax: Float64, ay: Float64, bx: Float64, by: Float64) -> Float64:
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def _poly_inside(px: Float64, py: Float64, ax: Float64, ay: Float64, bx: Float64, by: Float64) -> Bool:
    return _poly_cross(ax, ay, bx, by, px, py) >= -1e-15


def _poly_intersect(
    p1x: Float64, p1y: Float64, p2x: Float64, p2y: Float64,
    ax: Float64, ay: Float64, bx: Float64, by: Float64,
) -> Tuple[Float64, Float64]:
    var den = (p1x - p2x) * (ay - by) - (p1y - p2y) * (ax - bx)
    var aden = den
    if aden < 0.0:
        aden = -aden
    if aden < 1e-18:
        return (p2x, p2y)
    var t = ((p1x - ax) * (ay - by) - (p1y - ay) * (ax - bx)) / den
    return (p1x + t * (p2x - p1x), p1y + t * (p2y - p1y))


def _spherical_poly_area(
    xs: Array[Float64, _POLY_MAXV],
    ys: Array[Float64, _POLY_MAXV],
    n: Int,
) raises -> Float64:
    if n < 3:
        return 0.0
    var total: Float64 = 0.0
    var i = 0
    while i < n:
        var j = i + 1
        if j == n:
            j = 0
        var lon_i = xs[i] * _DEG2RAD_P
        var lon_j = xs[j] * _DEG2RAD_P
        total = total + (lon_j - lon_i) * (2.0 + _sin_deg(ys[i]) + _sin_deg(ys[j]))
        i += 1
    if total < 0.0:
        total = -total
    return total * 0.5


def _sh_clip_area(
    subj_x: Array[Float64, 4],
    subj_y: Array[Float64, 4],
    clip_x: Array[Float64, 4],
    clip_y: Array[Float64, 4],
) raises -> Float64:
    """Convex quad intersect convex quad to spherical area (lon/lat degrees)."""
    var out_x = Array[Float64, _POLY_MAXV](fill=0.0)
    var out_y = Array[Float64, _POLY_MAXV](fill=0.0)
    var n_out = 4
    var k = 0
    while k < 4:
        out_x[k] = subj_x[k]
        out_y[k] = subj_y[k]
        k += 1

    var ci = 0
    while ci < 4:
        if n_out == 0:
            break
        var ax = clip_x[ci]
        var ay = clip_y[ci]
        var bx = clip_x[0]
        var by = clip_y[0]
        if ci + 1 < 4:
            bx = clip_x[ci + 1]
            by = clip_y[ci + 1]
        var inp_x = Array[Float64, _POLY_MAXV](fill=0.0)
        var inp_y = Array[Float64, _POLY_MAXV](fill=0.0)
        var n_in = n_out
        var t = 0
        while t < n_out:
            inp_x[t] = out_x[t]
            inp_y[t] = out_y[t]
            t += 1
        n_out = 0
        var sx = inp_x[n_in - 1]
        var sy = inp_y[n_in - 1]
        var ei = 0
        while ei < n_in:
            var ex = inp_x[ei]
            var ey = inp_y[ei]
            var e_in = _poly_inside(ex, ey, ax, ay, bx, by)
            var s_in = _poly_inside(sx, sy, ax, ay, bx, by)
            if e_in:
                if not s_in:
                    var ix: Float64
                    var iy: Float64
                    ix, iy = _poly_intersect(sx, sy, ex, ey, ax, ay, bx, by)
                    if n_out < _POLY_MAXV:
                        out_x[n_out] = ix
                        out_y[n_out] = iy
                        n_out += 1
                if n_out < _POLY_MAXV:
                    out_x[n_out] = ex
                    out_y[n_out] = ey
                    n_out += 1
            elif s_in:
                var ix2: Float64
                var iy2: Float64
                ix2, iy2 = _poly_intersect(sx, sy, ex, ey, ax, ay, bx, by)
                if n_out < _POLY_MAXV:
                    out_x[n_out] = ix2
                    out_y[n_out] = iy2
                    n_out += 1
            sx = ex
            sy = ey
            ei += 1
        ci += 1

    return _spherical_poly_area(out_x, out_y, n_out)


def build_polygon_conservative_weights(
    src_quads_obj: PythonObject,
    dst_quads_obj: PythonObject,
    src_areas_obj: PythonObject,
    src_bboxes_obj: PythonObject,
    dst_ok_obj: PythonObject,
    periodic_obj: PythonObject,
    normalize_obj: PythonObject,
) raises -> PythonObject:
    """Polygon-overlap COO from precomputed quads (n,4,2), areas, bboxes."""
    var np = Python.import_module("numpy")
    var src_q = np.ascontiguousarray(src_quads_obj, dtype=np.float64)
    var dst_q = np.ascontiguousarray(dst_quads_obj, dtype=np.float64)
    var src_areas = np.ascontiguousarray(src_areas_obj, dtype=np.float64).reshape(-1)
    var src_bb = np.ascontiguousarray(src_bboxes_obj, dtype=np.float64)
    var dst_ok = np.ascontiguousarray(dst_ok_obj, dtype=np.bool_)
    var periodic = Bool(py=periodic_obj)
    var normalize = Bool(py=normalize_obj)

    var n_src = Int(py=src_q.shape[0])
    var n_dst = Int(py=dst_q.shape[0])
    var rows = Python.list()
    var cols = Python.list()
    var wts = Python.list()
    var row_sums = np.zeros(n_dst, dtype=np.float64)

    var d = 0
    while d < n_dst:
        if not Bool(py=dst_ok[d]):
            d += 1
            continue
        # dst bbox
        var d0 = Float64(py=dst_q[d, 0, 0])
        var d1 = d0
        var lat0 = Float64(py=dst_q[d, 0, 1])
        var lat1 = lat0
        var v = 1
        while v < 4:
            var lx = Float64(py=dst_q[d, v, 0])
            var ly = Float64(py=dst_q[d, v, 1])
            if lx < d0:
                d0 = lx
            if lx > d1:
                d1 = lx
            if ly < lat0:
                lat0 = ly
            if ly > lat1:
                lat1 = ly
            v += 1

        var dst_x = Array[Float64, 4](fill=0.0)
        var dst_y = Array[Float64, 4](fill=0.0)
        v = 0
        while v < 4:
            dst_x[v] = Float64(py=dst_q[d, v, 0])
            dst_y[v] = Float64(py=dst_q[d, v, 1])
            v += 1

        var s = 0
        while s < n_src:
            var a_src = Float64(py=src_areas[s])
            if a_src <= 0.0:
                s += 1
                continue
            var s0 = Float64(py=src_bb[s, 0])
            var s1 = Float64(py=src_bb[s, 1])
            var sl0 = Float64(py=src_bb[s, 2])
            var sl1 = Float64(py=src_bb[s, 3])
            if not (s0 == s0):  # NaN bbox
                s += 1
                continue
            if sl1 < lat0 or sl0 > lat1:
                s += 1
                continue
            var hit = False
            if periodic:
                var shi = 0
                while shi < 3:
                    var sh: Float64 = 0.0
                    if shi == 0:
                        sh = -360.0
                    elif shi == 2:
                        sh = 360.0
                    if not (s1 + sh < d0 or s0 + sh > d1):
                        hit = True
                        break
                    shi += 1
            else:
                if not (s1 < d0 or s0 > d1):
                    hit = True
            if not hit:
                s += 1
                continue

            # Align src lon into dst window
            var mid_d = 0.25 * (dst_x[0] + dst_x[1] + dst_x[2] + dst_x[3])
            var src_x = Array[Float64, 4](fill=0.0)
            var src_y = Array[Float64, 4](fill=0.0)
            var mid_s: Float64 = 0.0
            v = 0
            while v < 4:
                src_x[v] = Float64(py=src_q[s, v, 0])
                src_y[v] = Float64(py=src_q[s, v, 1])
                mid_s = mid_s + src_x[v]
                v += 1
            mid_s = mid_s * 0.25
            var shift: Float64 = 0.0
            if mid_s - mid_d > 180.0:
                shift = -360.0
            elif mid_d - mid_s > 180.0:
                shift = 360.0
            v = 0
            while v < 4:
                src_x[v] = src_x[v] + shift
                v += 1

            var a_ov = _sh_clip_area(dst_x, dst_y, src_x, src_y)
            if a_ov > 0.0:
                var w = a_ov / a_src
                rows.append(d)
                cols.append(s)
                wts.append(w)
                row_sums[d] = Float64(py=row_sums[d]) + w
            s += 1
        d += 1

    if normalize and Int(py=len(wts)) > 0:
        var rows2 = Python.list()
        var cols2 = Python.list()
        var wts2 = Python.list()
        var i = 0
        var n = Int(py=len(wts))
        while i < n:
            var r = Int(py=rows[i])
            var scale = Float64(py=row_sums[r])
            if scale > 0.0:
                rows2.append(r)
                cols2.append(cols[i])
                wts2.append(Float64(py=wts[i]) / scale)
            i += 1
        rows = rows2
        cols = cols2
        wts = wts2

    var out = Python.dict()
    out["row"] = np.asarray(rows, dtype=np.int64)
    out["col"] = np.asarray(cols, dtype=np.int64)
    out["weight"] = np.asarray(wts, dtype=np.float64)
    return out

