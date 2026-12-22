"""Ocean boundary topology helpers (cstintrp folds / E–W halos)."""


def _imin(a: Int, b: Int) -> Int:
    if a < b:
        return a
    return b


def _imax(a: Int, b: Int) -> Int:
    if a > b:
        return a
    return b


def _py_mod(a: Int, n: Int) -> Int:
    """Python-style modulo (non-negative remainder)."""
    if n <= 0:
        return a
    var r = a % n
    if r < 0:
        r = r + n
    return r


def ocean_neighbor(
    i: Int,
    j: Int,
    di: Int,
    dj: Int,
    nx: Int,
    ny: Int,
    webdy: Bool,
    werepeat: Int,
    nrepeat: Int,
    nbdy: Int,
    mut id_out: Int,
    mut jd_out: Int,
):
    """Port of ``aether.ocean_bdy.ocean_neighbor`` (extend=False)."""
    var ilast = i + 1
    var jlast = j + 1
    var inext = ilast + di
    var jnext = jlast + dj
    var ipl: Int
    var ipr: Int
    if werepeat == 0:
        ipl = 1
        ipr = nx
    elif werepeat == 1:
        ipl = 1
        ipr = nx - 1
    else:
        ipl = 2
        ipr = nx - 1
    var jpe = ny - nrepeat

    if webdy:
        if inext < ipl:
            var stri = di - ipl + ilast + 1
            inext = ipr + stri
        if inext > ipr:
            var stri2 = _py_mod(di + ilast - 1, ipr)
            inext = ipl + stri2
    else:
        if inext >= nx:
            inext = nx - 1
        if inext < 1:
            inext = 1

    if nbdy == 1:
        if jnext > jpe:
            var strj = dj - jpe + jlast
            jnext = jpe - strj
            inext = nx - inext + 2
    elif nbdy == 2:
        if jnext > jpe:
            var strj_f = dj - jpe + jlast - 1
            jnext = jpe - strj_f
            inext = nx - inext + 1
    elif nbdy == 3:
        if jnext > jpe:
            var strj_n = dj - jpe + jlast - 1
            jnext = jpe - strj_n
            var di2 = (ipr - ipl + 1) // 2
            var inext2 = inext + di2
            if inext2 > ipr:
                var stri_n = di2 - ipr + inext - 1
                inext = ipl + stri_n
            else:
                inext = inext2
    else:
        if jnext >= ny:
            jnext = ny - 1

    if jnext < 1:
        jnext = 1

    inext = _imin(_imax(inext, 1), nx)
    jnext = _imin(_imax(jnext, 1), ny)
    id_out = inext - 1
    jd_out = jnext - 1
