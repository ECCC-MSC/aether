"""Experimental GPU apply_weights via MAX DeviceContext / TileTensor.

This module is compiled separately (`mojo build`) on accelerator hosts.
The Python package imports `aether_kernels.apply_weights_gpu` (CPU stub) by
default; swap or extend when DeviceBuffer scatter-add is ready.
"""

from std.sys.info import has_accelerator
from max.gpu.host import DeviceContext, DeviceBuffer
from layout import TileTensor, row_major


def apply_coo_gpu_demo[
    dtype: DType
](
    n_src: Int,
    n_dst: Int,
    nnz: Int,
) raises:
    """Allocate device buffers for a COO apply — scaffold only."""
    if not has_accelerator():
        raise Error("no accelerator")
    var ctx = DeviceContext()
    var src_buf = ctx.enqueue_create_buffer[dtype](n_src)
    var dst_buf = ctx.enqueue_create_buffer[dtype](n_dst)
    var row_buf = ctx.enqueue_create_buffer[DType.int64](nnz)
    var col_buf = ctx.enqueue_create_buffer[DType.int64](nnz)
    var w_buf = ctx.enqueue_create_buffer[dtype](nnz)
    _ = src_buf
    _ = dst_buf
    _ = row_buf
    _ = col_buf
    _ = w_buf
    # Kernel launch placeholder: scatter-add dst[row[k]] += w[k] * src[col[k]]
    ctx.synchronize()


def main() raises:
    if has_accelerator():
        apply_coo_gpu_demo[DType.float64](4, 4, 4)
        print("aether GPU scaffold OK")
    else:
        print("aether GPU scaffold: no accelerator")
