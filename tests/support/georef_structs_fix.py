"""Fixed GeoOptions binding for SSM/inspiration georef (avoids circular import).

Upstream ``structs.py`` does ``import georef`` then ``georef.get_default_GeoOptions``
while ``georef`` is still partially initialized. Bind the C symbol from
``shared_lib.libgeoref`` instead.
"""

from __future__ import annotations

import ctypes

import numpy as np

from georef.shared_lib import libgeoref


class GeoOptions(ctypes.Structure):
    _fields_ = [
        ("Interp", ctypes.c_int32),
        ("Extrap", ctypes.c_int32),
        ("Combine", ctypes.c_int32),
        ("Transform", ctypes.c_int32),
        ("CIndex", ctypes.c_int32),
        ("Symmetric", ctypes.c_int32),
        ("Segment", ctypes.c_int32),
        ("Sampling", ctypes.c_int32),
        ("PolarCorrect", ctypes.c_int8),
        ("VectorMode", ctypes.c_int8),
        ("DistTreshold", ctypes.c_float),
        ("NoData", ctypes.c_float),
        ("Table", ctypes.c_void_p),
        ("_lutDef", ctypes.c_void_p),
        ("lutSize", ctypes.c_int32),
        ("lutDim", ctypes.c_int32),
        ("Ancilliary", ctypes.c_void_p),
    ]

    @property
    def lutDef(self):
        return self._lutDef_ndarray

    @lutDef.setter
    def lutDef(self, value: np.ndarray):
        self._lutDef_ndarray = value
        self._lutDef = value.ctypes.data
        self.lutSize = value.size
        self.lutDim = value.shape[1]

    @lutDef.deleter
    def lutDef(self):
        self._lutDef_ndarray = None
        self._lutDef = None
        self.lutSize = 0
        self.lutDim = 0

    @property
    def table(self):
        return self._table

    @table.setter
    def table(self, value):
        self._table = value

    @property
    def ancilliary(self):
        return self._ancilliary

    @ancilliary.setter
    def ancilliary(self, value):
        self._ancilliary = value

    def __new__(cls, *args, **kwargs):
        obj = _get_default_GeoOptions()
        for k, v in kwargs.items():
            setattr(obj, k, v)
        return obj


_get_default_GeoOptions = libgeoref.get_default_GeoOptions
_get_default_GeoOptions.argtypes = tuple()
_get_default_GeoOptions.restype = GeoOptions


class GeoRefError(Exception):
    """Exception raised for georef-specific errors."""
