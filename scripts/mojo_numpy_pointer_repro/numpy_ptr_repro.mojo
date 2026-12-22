"""Mojo ↔ numpy buffer writeback: isolation ladder + supported-API fix.

Context (aether remapper): production stencil build stayed on NumPy because
writing COO through ``UnsafePointer(unsafe_from_address=arr.ctypes.data)`` into
preallocated numpy arrays corrupted float64 data (weights became heap
addresses / zeros) under Mojo 1.0b3.

Two families of cases:

``legacy_*`` / ``stencil_like*``
    Raw ``UnsafePointer`` from ``Int(py=arr.ctypes.data)``. The pointer carries
    ``MutUntrackedOrigin``, so it does not keep the numpy object alive; the
    array can be destroyed (buffer recycled) while stores are still in flight.

``span_*`` / ``option_c_*``
    ``std.python.numpy.from_numpy_array`` / ``copy_to_numpy_array``. The span's
    origin is tied to the numpy binding, so the compiler keeps the array alive.

Run::

    cd scripts/mojo_numpy_pointer_repro
    rm -rf __mojocache__
    pixi run python run_repro.py
"""

from std.memory import UnsafePointer, bitcast, unsafe_memcpy
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from std.python.numpy import copy_to_numpy_array, from_numpy_array
from max.algorithm import parallelize


def _f64_ptr(arr: PythonObject) raises -> UnsafePointer[Float64, MutUntrackedOrigin]:
    return UnsafePointer[Float64, MutUntrackedOrigin](
        unsafe_from_address=Int(py=arr.ctypes.data)
    )


def _i64_ptr(arr: PythonObject) raises -> UnsafePointer[Int64, MutUntrackedOrigin]:
    return UnsafePointer[Int64, MutUntrackedOrigin](
        unsafe_from_address=Int(py=arr.ctypes.data)
    )


def _nworkers(n: Int) raises -> Int:
    var os = Python.import_module("os")
    var w = Int(py=os.cpu_count())
    if w < 1:
        w = 1
    if w > n:
        w = n
    if w > 64:
        w = 64
    return w


# ===------------------------------------------------------------------=== #
# Legacy raw-pointer cases (document the bug)
# ===------------------------------------------------------------------=== #


def fill_f64(n_obj: PythonObject) raises -> PythonObject:
    """Serial single-buffer fill: arr[i] = Float64(i)."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var arr = np.empty(n, dtype=np.float64)
    var p = _f64_ptr(arr)
    var i = 0
    while i < n:
        p[unsafe_offset=i] = Float64(i)
        i += 1
    return arr


def fill_i64(n_obj: PythonObject) raises -> PythonObject:
    """Serial single-buffer fill: arr[i] = Int64(i)."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var arr = np.empty(n, dtype=np.int64)
    var p = _i64_ptr(arr)
    var i = 0
    while i < n:
        p[unsafe_offset=i] = Int64(i)
        i += 1
    return arr


def fill_f64_parallel(n_obj: PythonObject) raises -> PythonObject:
    """Parallel single-buffer fill."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var arr = np.empty(n, dtype=np.float64)
    var p = _f64_ptr(arr)
    var workers = _nworkers(n)

    @parameter
    def work(i: Int):
        p[unsafe_offset=i] = Float64(i)

    parallelize[work](n, workers)
    return arr


def two_write_f64(n_obj: PythonObject) raises -> PythonObject:
    """Two float64 write buffers, no read."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var a = np.empty(n, dtype=np.float64)
    var b = np.empty(n, dtype=np.float64)
    var ap = _f64_ptr(a)
    var bp = _f64_ptr(b)
    var i = 0
    while i < n:
        ap[unsafe_offset=i] = Float64(i)
        bp[unsafe_offset=i] = Float64(i) * 0.5
        i += 1
    var out = Python.dict()
    out["a"] = a
    out["b"] = b
    return out


def two_write_i64_f64(n_obj: PythonObject) raises -> PythonObject:
    """One int64 + one float64 write buffer, no read."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var row = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)
    var row_p = _i64_ptr(row)
    var w_p = _f64_ptr(weight)
    var i = 0
    while i < n:
        row_p[unsafe_offset=i] = Int64(i)
        w_p[unsafe_offset=i] = Float64(i) * 0.5
        i += 1
    var out = Python.dict()
    out["row"] = row
    out["weight"] = weight
    return out


def read_one_write_f64(n_obj: PythonObject) raises -> PythonObject:
    """Read one buffer, write one buffer."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var fx = np.arange(n, dtype=np.float64)
    var weight = np.empty(n, dtype=np.float64)
    var fx_p = _f64_ptr(fx)
    var w_p = _f64_ptr(weight)
    var i = 0
    while i < n:
        w_p[unsafe_offset=i] = fx_p[unsafe_offset=i] * 0.5
        i += 1
    return weight


def three_write_no_read(n_obj: PythonObject) raises -> PythonObject:
    """Three writes (row/col/weight), no read of another numpy buffer."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var row = np.empty(n, dtype=np.int64)
    var col = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)
    var row_p = _i64_ptr(row)
    var col_p = _i64_ptr(col)
    var w_p = _f64_ptr(weight)
    var i = 0
    while i < n:
        row_p[unsafe_offset=i] = Int64(i)
        col_p[unsafe_offset=i] = Int64(i * 10)
        w_p[unsafe_offset=i] = Float64(i) * 0.5
        i += 1
    var out = Python.dict()
    out["row"] = row
    out["col"] = col
    out["weight"] = weight
    return out


def stencil_like(n_obj: PythonObject) raises -> PythonObject:
    """Aether COO shape: read fx, write row/col/weight via raw pointers.

    Expected per i: row[i] = i, col[i] = i * 10, weight[i] = fx[i] * 0.5.
    """
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var fx = np.arange(n, dtype=np.float64)
    var row = np.empty(n, dtype=np.int64)
    var col = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)

    var fx_p = _f64_ptr(fx)
    var row_p = _i64_ptr(row)
    var col_p = _i64_ptr(col)
    var w_p = _f64_ptr(weight)

    var i = 0
    while i < n:
        var x = fx_p[unsafe_offset=i]
        row_p[unsafe_offset=i] = Int64(i)
        col_p[unsafe_offset=i] = Int64(i * 10)
        w_p[unsafe_offset=i] = x * 0.5
        i += 1

    var out = Python.dict()
    out["row"] = row
    out["col"] = col
    out["weight"] = weight
    return out


def stencil_like_parallel(n_obj: PythonObject) raises -> PythonObject:
    """Same as stencil_like but parallel."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var fx = np.arange(n, dtype=np.float64)
    var row = np.empty(n, dtype=np.int64)
    var col = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)

    var fx_p = _f64_ptr(fx)
    var row_p = _i64_ptr(row)
    var col_p = _i64_ptr(col)
    var w_p = _f64_ptr(weight)
    var workers = _nworkers(n)

    @parameter
    def work(i: Int):
        var x = fx_p[unsafe_offset=i]
        row_p[unsafe_offset=i] = Int64(i)
        col_p[unsafe_offset=i] = Int64(i * 10)
        w_p[unsafe_offset=i] = x * 0.5

    parallelize[work](n, workers)

    var out = Python.dict()
    out["row"] = row
    out["col"] = col
    out["weight"] = weight
    return out


def stencil_like_keepalive(n_obj: PythonObject) raises -> PythonObject:
    """Keepalive probe: stencil_like plus a PythonObject use after the loop.

    Tests whether the corruption is eager destruction of the numpy objects:
    raw pointers carry ``MutUntrackedOrigin`` and do not extend their life.
    """
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var fx = np.arange(n, dtype=np.float64)
    var row = np.empty(n, dtype=np.int64)
    var col = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)

    var fx_p = _f64_ptr(fx)
    var row_p = _i64_ptr(row)
    var col_p = _i64_ptr(col)
    var w_p = _f64_ptr(weight)

    var i = 0
    while i < n:
        var x = fx_p[unsafe_offset=i]
        row_p[unsafe_offset=i] = Int64(i)
        col_p[unsafe_offset=i] = Int64(i * 10)
        w_p[unsafe_offset=i] = x * 0.5
        i += 1

    # Touch every object after the store loop so it stays live across it.
    var guard = Int(py=fx.size) + Int(py=row.size) + Int(py=col.size)
    guard += Int(py=weight.size)

    var out = Python.dict()
    out["row"] = row
    out["col"] = col
    out["weight"] = weight
    out["guard"] = guard
    return out


def stencil_like_list_fx(n_obj: PythonObject) raises -> PythonObject:
    """Copy fx into a Mojo List first, then write outs via raw pointers."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var fx = np.arange(n, dtype=np.float64)
    var row = np.empty(n, dtype=np.int64)
    var col = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)

    var fx_p = _f64_ptr(fx)
    var fx_list = List[Float64](capacity=n)
    var i = 0
    while i < n:
        fx_list.append(fx_p[unsafe_offset=i])
        i += 1

    var row_p = _i64_ptr(row)
    var col_p = _i64_ptr(col)
    var w_p = _f64_ptr(weight)
    i = 0
    while i < n:
        var x = fx_list[i]
        row_p[unsafe_offset=i] = Int64(i)
        col_p[unsafe_offset=i] = Int64(i * 10)
        w_p[unsafe_offset=i] = x * 0.5
        i += 1

    var out = Python.dict()
    out["row"] = row
    out["col"] = col
    out["weight"] = weight
    return out


def stencil_like_reacquire(n_obj: PythonObject) raises -> PythonObject:
    """Re-acquire each pointer inside the loop (single pointer at a time)."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var fx = np.arange(n, dtype=np.float64)
    var row = np.empty(n, dtype=np.int64)
    var col = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)

    var i = 0
    while i < n:
        var x = _f64_ptr(fx)[unsafe_offset=i]
        _i64_ptr(row)[unsafe_offset=i] = Int64(i)
        _i64_ptr(col)[unsafe_offset=i] = Int64(i * 10)
        _f64_ptr(weight)[unsafe_offset=i] = x * 0.5
        i += 1

    var out = Python.dict()
    out["row"] = row
    out["col"] = col
    out["weight"] = weight
    return out


def stencil_like_bitcast(n_obj: PythonObject) raises -> PythonObject:
    """Store weights as bitcast int64 into the float64 buffer."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var fx = np.arange(n, dtype=np.float64)
    var row = np.empty(n, dtype=np.int64)
    var col = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)

    var fx_p = _f64_ptr(fx)
    var row_p = _i64_ptr(row)
    var col_p = _i64_ptr(col)
    var w_as_i = _i64_ptr(weight)

    var i = 0
    while i < n:
        var x = fx_p[unsafe_offset=i]
        row_p[unsafe_offset=i] = Int64(i)
        col_p[unsafe_offset=i] = Int64(i * 10)
        w_as_i[unsafe_offset=i] = bitcast[DType.int64](x * 0.5)
        i += 1

    var out = Python.dict()
    out["row"] = row
    out["col"] = col
    out["weight"] = weight
    return out


def apply_prealloc_pointer(n_obj: PythonObject) raises -> PythonObject:
    """Apply-style writeback into prealloc via raw pointer."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var out = np.empty(n, dtype=np.float64)
    var p = _f64_ptr(out)
    var i = 0
    while i < n:
        p[unsafe_offset=i] = Float64(i) * 1.25
        i += 1
    return out


# ===------------------------------------------------------------------=== #
# Supported-API cases (from_numpy_array spans / copy_to_numpy_array)
# ===------------------------------------------------------------------=== #


def span_stencil(n_obj: PythonObject) raises -> PythonObject:
    """Aether COO shape using origin-tracked spans (supported API)."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var fx = np.arange(n, dtype=np.float64)
    var row = np.empty(n, dtype=np.int64)
    var col = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)

    var fx_s = from_numpy_array[DType.float64](fx)
    var row_s = from_numpy_array[DType.int64](row)
    var col_s = from_numpy_array[DType.int64](col)
    var w_s = from_numpy_array[DType.float64](weight)

    var i = 0
    while i < n:
        var x = fx_s[i]
        row_s[i] = Int64(i)
        col_s[i] = Int64(i * 10)
        w_s[i] = x * 0.5
        i += 1

    var out = Python.dict()
    out["row"] = row
    out["col"] = col
    out["weight"] = weight
    return out


def span_stencil_parallel(n_obj: PythonObject) raises -> PythonObject:
    """Span-based COO build under parallelize."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var fx = np.arange(n, dtype=np.float64)
    var row = np.empty(n, dtype=np.int64)
    var col = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)

    var fx_s = from_numpy_array[DType.float64](fx)
    var row_s = from_numpy_array[DType.int64](row)
    var col_s = from_numpy_array[DType.int64](col)
    var w_s = from_numpy_array[DType.float64](weight)

    var fx_p = fx_s.unsafe_ptr()
    var row_p = row_s.unsafe_ptr()
    var col_p = col_s.unsafe_ptr()
    var w_p = w_s.unsafe_ptr()
    var workers = _nworkers(n)

    @parameter
    def work(i: Int):
        var x = fx_p[unsafe_offset=i]
        row_p[unsafe_offset=i] = Int64(i)
        col_p[unsafe_offset=i] = Int64(i * 10)
        w_p[unsafe_offset=i] = x * 0.5

    parallelize[work](n, workers)

    # Keep the spans (and therefore the numpy arrays) live across the kernel.
    var guard = len(fx_s) + len(row_s) + len(col_s) + len(w_s)

    var out = Python.dict()
    out["row"] = row
    out["col"] = col
    out["weight"] = weight
    out["guard"] = guard
    return out


def span_apply_prealloc(n_obj: PythonObject) raises -> PythonObject:
    """Target arch: Python preallocates out[n]; Mojo fills it via span."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var out = np.empty(n, dtype=np.float64)
    var out_s = from_numpy_array[DType.float64](out)
    var i = 0
    while i < n:
        out_s[i] = Float64(i) * 1.25
        i += 1
    return out


def span_apply_into(dest: PythonObject, n_obj: PythonObject) raises -> PythonObject:
    """Fill a caller-provided prealloc array (true zero-copy writeback)."""
    var n = Int(py=n_obj)
    # Rebind to a local `var` so the borrow (and span) is mutable.
    var arr = dest
    var out_s = from_numpy_array[DType.float64](arr)
    if len(out_s) < n:
        raise Error("span_apply_into: out too small")
    var i = 0
    while i < n:
        out_s[i] = Float64(i) * 1.25
        i += 1
    return PythonObject(n)


def span_apply_into_parallel(
    dest: PythonObject, n_obj: PythonObject
) raises -> PythonObject:
    """Parallel fill of a caller-provided prealloc array."""
    var n = Int(py=n_obj)
    var arr = dest
    var out_s = from_numpy_array[DType.float64](arr)
    if len(out_s) < n:
        raise Error("span_apply_into_parallel: out too small")
    var out_p = out_s.unsafe_ptr()
    var workers = _nworkers(n)

    @parameter
    def work(i: Int):
        out_p[unsafe_offset=i] = Float64(i) * 1.25

    parallelize[work](n, workers)
    var guard = len(out_s)
    return PythonObject(guard)


def option_c_bulk_dump(n_obj: PythonObject) raises -> PythonObject:
    """Option C: Mojo-owned List arena → one memcpy per prealloc buffer."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var row = np.empty(n, dtype=np.int64)
    var col = np.empty(n, dtype=np.int64)
    var weight = np.empty(n, dtype=np.float64)

    var rows = List[Int64](capacity=n)
    var cols = List[Int64](capacity=n)
    var wts = List[Float64](capacity=n)
    var i = 0
    while i < n:
        rows.append(Int64(i))
        cols.append(Int64(i * 10))
        wts.append(Float64(i) * 0.5)
        i += 1

    var row_s = from_numpy_array[DType.int64](row)
    var col_s = from_numpy_array[DType.int64](col)
    var w_s = from_numpy_array[DType.float64](weight)
    unsafe_memcpy(dest=row_s.unsafe_ptr(), src=rows.unsafe_ptr(), count=n)
    unsafe_memcpy(dest=col_s.unsafe_ptr(), src=cols.unsafe_ptr(), count=n)
    unsafe_memcpy(dest=w_s.unsafe_ptr(), src=wts.unsafe_ptr(), count=n)

    var out = Python.dict()
    out["row"] = row
    out["col"] = col
    out["weight"] = weight
    return out


def option_c_copy_to_numpy(n_obj: PythonObject) raises -> PythonObject:
    """Option C variant: build Lists, return fresh arrays via stdlib copy."""
    var n = Int(py=n_obj)
    var rows = List[Int64](capacity=n)
    var cols = List[Int64](capacity=n)
    var wts = List[Float64](capacity=n)
    var i = 0
    while i < n:
        rows.append(Int64(i))
        cols.append(Int64(i * 10))
        wts.append(Float64(i) * 0.5)
        i += 1

    var out = Python.dict()
    out["row"] = copy_to_numpy_array(rows)
    out["col"] = copy_to_numpy_array(cols)
    out["weight"] = copy_to_numpy_array(wts)
    return out


def fill_f64_via_python_index(n_obj: PythonObject) raises -> PythonObject:
    """Control: PythonObject indexing (slow, correct)."""
    var np = Python.import_module("numpy")
    var n = Int(py=n_obj)
    var arr = np.empty(n, dtype=np.float64)
    var i = 0
    while i < n:
        arr[i] = Float64(i)
        i += 1
    return arr


@export
def PyInit_numpy_ptr_repro() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("numpy_ptr_repro")
        m.def_function[fill_f64]("fill_f64")
        m.def_function[fill_i64]("fill_i64")
        m.def_function[fill_f64_parallel]("fill_f64_parallel")
        m.def_function[two_write_f64]("two_write_f64")
        m.def_function[two_write_i64_f64]("two_write_i64_f64")
        m.def_function[read_one_write_f64]("read_one_write_f64")
        m.def_function[three_write_no_read]("three_write_no_read")
        m.def_function[stencil_like]("stencil_like")
        m.def_function[stencil_like_parallel]("stencil_like_parallel")
        m.def_function[stencil_like_keepalive]("stencil_like_keepalive")
        m.def_function[stencil_like_list_fx]("stencil_like_list_fx")
        m.def_function[stencil_like_reacquire]("stencil_like_reacquire")
        m.def_function[stencil_like_bitcast]("stencil_like_bitcast")
        m.def_function[apply_prealloc_pointer]("apply_prealloc_pointer")
        m.def_function[span_stencil]("span_stencil")
        m.def_function[span_stencil_parallel]("span_stencil_parallel")
        m.def_function[span_apply_prealloc]("span_apply_prealloc")
        m.def_function[span_apply_into]("span_apply_into")
        m.def_function[span_apply_into_parallel]("span_apply_into_parallel")
        m.def_function[option_c_bulk_dump]("option_c_bulk_dump")
        m.def_function[option_c_copy_to_numpy]("option_c_copy_to_numpy")
        m.def_function[fill_f64_via_python_index]("fill_f64_via_python_index")
        return m.finalize()
    except e:
        abort(String("failed to create numpy_ptr_repro: ", e))
