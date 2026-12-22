"""Aether remapping kernels.

Numpy buffers are accessed through ``std.python.numpy.from_numpy_array`` spans.
Their origin is tied to the numpy binding, so the array stays alive for as long
as the span is used. Raw ``UnsafePointer(unsafe_from_address=arr.ctypes.data)``
carries ``MutUntrackedOrigin`` and does **not** keep the array alive: on Mojo
1.0b3 the source array could be destroyed before the kernel loop finished,
producing silent read-after-free garbage (see ``SEGV_bug.md``).

Domain implementations live in ``aether_kernel_parts/``; this file is the
shared-lib build entry that registers ``PyInit_aether_kernels``.
"""

from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from aether_kernel_parts.stencil import (
    build_stencil_weights,
    build_stencil_weights_fast,
)
from aether_kernel_parts.conservative import (
    build_conservative_weights,
    build_polygon_conservative_weights,
)
from aether_kernel_parts.apply import (
    apply_weights,
    apply_weights_csr,
    apply_weights_gpu,
)
from aether_kernel_parts.uv_rotate import (
    o_uv2wd_compact,
    o_wd2uv_compact,
    e_uv2wd_compact,
    labg_uv2wd_compact,
    n_uv2wd_compact,
    s_uv2wd_compact,
)
from aether_kernel_parts.vertical import (
    find_pos_weights,
    interp_linear_column,
    interp_linear_uniform,
    interp_linear_uniform_zyx,
    interp_nearest_column,
    interp_cubic_lagrange_column,
    interp_cubic_with_derivs_column,
    apply_extrap_column,
    levels_column,
)
from aether_kernel_parts.o_grid import o_ll_to_xy, o_xy_to_ll
from aether_kernel_parts.rpn import (
    geographic_to_rotated_egrid,
    rotated_egrid_to_lonlat,
    ps_ll_to_xy,
    t_ll_to_xy,
    lambert_ll_to_xy_m,
    lambert_xy_m_to_ll,
)
from aether_kernel_parts.spi_average import (
    spi_scatter_celldim1,
    spi_scatter_celldim2,
)
from aether_kernel_parts.aggregation import build_aggregation_coo
from aether_kernel_parts.extrema import extrema_disk_stats, extrema_flags
from aether_kernel_parts.isoline import isolines_segments
from aether_kernel_parts.barbs import barbs_batch
from aether_kernel_parts.spatial_weighted import spatial_weighted_average
from aether_kernel_parts.stenfilt import stenfilt


@export
def PyInit_aether_kernels() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("aether_kernels")
        m.def_function[build_stencil_weights]("build_stencil_weights")
        m.def_function[build_stencil_weights_fast]("build_stencil_weights_fast")
        m.def_function[build_conservative_weights]("build_conservative_weights")
        m.def_function[build_polygon_conservative_weights](
            "build_polygon_conservative_weights"
        )
        m.def_function[apply_weights]("apply_weights")
        m.def_function[apply_weights_csr]("apply_weights_csr")
        m.def_function[apply_weights_gpu]("apply_weights_gpu")
        m.def_function[o_uv2wd_compact]("o_uv2wd_compact")
        m.def_function[o_wd2uv_compact]("o_wd2uv_compact")
        m.def_function[e_uv2wd_compact]("e_uv2wd_compact")
        m.def_function[labg_uv2wd_compact]("labg_uv2wd_compact")
        m.def_function[n_uv2wd_compact]("n_uv2wd_compact")
        m.def_function[s_uv2wd_compact]("s_uv2wd_compact")
        m.def_function[find_pos_weights]("find_pos")
        m.def_function[interp_linear_column]("interp_linear")
        m.def_function[interp_linear_uniform]("interp_linear_uniform")
        m.def_function[interp_linear_uniform_zyx]("interp_linear_uniform_zyx")
        m.def_function[interp_nearest_column]("interp_nearest")
        m.def_function[interp_cubic_lagrange_column]("interp_cubic_lagrange")
        m.def_function[interp_cubic_with_derivs_column]("interp_cubic_with_derivs")
        m.def_function[apply_extrap_column]("apply_extrap")
        m.def_function[levels_column]("levels")
        m.def_function[o_ll_to_xy]("o_ll_to_xy")
        m.def_function[o_xy_to_ll]("o_xy_to_ll")
        m.def_function[geographic_to_rotated_egrid]("geographic_to_rotated_egrid")
        m.def_function[rotated_egrid_to_lonlat]("rotated_egrid_to_lonlat")
        m.def_function[ps_ll_to_xy]("ps_ll_to_xy")
        m.def_function[t_ll_to_xy]("t_ll_to_xy")
        m.def_function[lambert_ll_to_xy_m]("lambert_ll_to_xy_m")
        m.def_function[lambert_xy_m_to_ll]("lambert_xy_m_to_ll")
        m.def_function[spi_scatter_celldim1]("spi_scatter_celldim1")
        m.def_function[spi_scatter_celldim2]("spi_scatter_celldim2")
        m.def_function[build_aggregation_coo]("build_aggregation_coo")
        m.def_function[extrema_disk_stats]("extrema_disk_stats")
        m.def_function[extrema_flags]("extrema_flags")
        m.def_function[isolines_segments]("isolines_segments")
        m.def_function[barbs_batch]("barbs_batch")
        m.def_function[spatial_weighted_average]("spatial_weighted_average")
        m.def_function[stenfilt]("stenfilt")
        return m.finalize()
    except e:
        abort(String("failed to create aether_kernels: ", e))
