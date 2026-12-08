"""Call the pinned NLopt C library with the released QAOA optimizer settings."""

from __future__ import annotations

import ctypes as ct
from collections.abc import Callable
from math import tau
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray


DoublePointer = ct.POINTER(ct.c_double)
ObjectiveCallback = ct.CFUNCTYPE(ct.c_double, ct.c_uint, DoublePointer, DoublePointer, ct.c_void_p)


def bobyqa(
    library: Path, objective: Callable[[NDArray[np.float64]], float], start: ArrayLike,
) -> tuple[NDArray[np.float64], int, int]:
    """Minimize over [0, 2π] in every coordinate; return angles, status and evaluation count."""
    lib = ct.CDLL(str(library.resolve()))
    signatures = {
        "algorithm_from_string": ((ct.c_char_p,), ct.c_int),
        "create": ((ct.c_int, ct.c_uint), ct.c_void_p),
        "destroy": ((ct.c_void_p,), None),
        "set_xtol_rel": ((ct.c_void_p, ct.c_double), ct.c_int),
        "set_lower_bounds1": ((ct.c_void_p, ct.c_double), ct.c_int),
        "set_upper_bounds1": ((ct.c_void_p, ct.c_double), ct.c_int),
        "set_min_objective": ((ct.c_void_p, ObjectiveCallback, ct.c_void_p), ct.c_int),
        "optimize": ((ct.c_void_p, DoublePointer, DoublePointer), ct.c_int),
        "get_numevals": ((ct.c_void_p,), ct.c_int),
        "force_stop": ((ct.c_void_p,), ct.c_int),
    }
    for name, (argtypes, restype) in signatures.items():
        function = getattr(lib, f"nlopt_{name}")
        function.argtypes, function.restype = argtypes, restype

    angles = np.asarray(start, dtype=np.float64).ravel().copy()
    optimizer = lib.nlopt_create(lib.nlopt_algorithm_from_string(b"LN_BOBYQA"), angles.size)
    if not optimizer:
        raise RuntimeError("NLopt could not create a BOBYQA optimizer")

    error: BaseException | None = None

    @ObjectiveCallback
    def callback(size, pointer, gradient, userdata):
        nonlocal error
        del gradient, userdata
        try:
            return float(objective(np.ctypeslib.as_array(pointer, shape=(size,))))
        except BaseException as exc:
            # ctypes would otherwise print and swallow exceptions from callbacks.
            error = exc
            lib.nlopt_force_stop(optimizer)
            return float("inf")

    try:
        settings = [
            lib.nlopt_set_xtol_rel(optimizer, 1e-6),
            lib.nlopt_set_lower_bounds1(optimizer, 0.0),
            lib.nlopt_set_upper_bounds1(optimizer, tau),
            lib.nlopt_set_min_objective(optimizer, callback, None),
        ]
        if any(result < 0 for result in settings):
            raise RuntimeError(f"NLopt rejected optimizer settings {settings}")
        value = ct.c_double()
        status = lib.nlopt_optimize(optimizer, angles.ctypes.data_as(DoublePointer), ct.byref(value))
        if error is not None:
            raise error
        return angles, status, lib.nlopt_get_numevals(optimizer)
    finally:
        lib.nlopt_destroy(optimizer)
