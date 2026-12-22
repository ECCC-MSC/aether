# Mojo ↔ numpy buffer access repro

Isolation harness for the aether numpy writeback bug. **Resolved** — see
[`../../docs/performance.md#mojo-numpy-buffer-bug`](../../docs/performance.md#mojo-numpy-buffer-bug)
for the full write-up.

## Run

```bash
cd scripts/mojo_numpy_pointer_repro
rm -rf __mojocache__
pixi run --manifest-path ../../pyproject.toml python run_repro.py     # -v for values
```

Prints a case × size matrix over n = 1, 2, 8, 64, 4096, 65536.

## Conclusion

The bug was a **read-after-free of the source array**, not corrupt stores.
`UnsafePointer(unsafe_from_address=Int(py=arr.ctypes.data))` has
`MutUntrackedOrigin`, so it does not keep the numpy object alive; the array was
destroyed after the pointer was taken and the kernel then read freed memory.
Weights looked like heap addresses because they were computed from a freed
`fx`, while pure-store channels (`row`, `col`) always looked fine.

Every case that reads a numpy buffer through a raw pointer fails at n ≥ 4096
(`read_one_write_f64`, `stencil_like*`, `stencil_like_list_fx`,
`stencil_like_bitcast`). Cases that keep the object alive pass:
`stencil_like_keepalive` (touches the objects after the loop) and
`stencil_like_reacquire` (re-takes the pointer each iteration). Pure-store
cases never fail.

## The fix

`std.python.numpy.from_numpy_array` — the span's origin is tied to the numpy
binding, so the compiler keeps the array alive:

```mojo
from std.python.numpy import from_numpy_array

var fx_s = from_numpy_array[DType.float64](fx)
var w_s = from_numpy_array[DType.float64](weight)
w_s[i] = fx_s[i] * 0.5
```

Mutability follows the binding, so rebind a function argument to a local `var`
before borrowing it for writes. The `span_*` and `option_c_*` cases pass at
every size, serial and under `parallelize`.

The failing raw-pointer cases are kept deliberately as regression coverage.
