"""Batched native Q4MOE encoders. Matrix inputs and calibration rows are FP32."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(None)
def library():
    src = Path(__file__).with_suffix('.cpp')
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/'fit_affine.dylib'
        subprocess.run([os.environ.get('CXX', 'clang++'), '-std=c++20', '-O3', '-ffp-contract=off',
                        '-shared', '-fPIC', str(src), '-framework', 'Accelerate', '-o', str(lib)],
                       check=True)
        dll = ct.CDLL(str(lib))
    p, i = ct.c_void_p, ct.c_int
    for fn in (dll.fit_q4_clip_ls_batch, dll.fit_q6_batch, dll.fit_q8_batch):
        fn.argtypes = (p, ct.c_size_t, p, p, i)
        fn.restype = ct.c_bool
    dll.fit_ple_q4_batch.argtypes = (p, ct.c_size_t, p)
    dll.fit_ple_q4_batch.restype = ct.c_bool
    for fn in (dll.fit_q4_gptaq_batch, dll.fit_q6_gptq_batch):
        fn.argtypes = (p, p, p, i, i, i, p, p, p, p, p, ct.c_float, p, p)
        fn.restype = None
    return dll


def array(x, shape=None):
    a = np.ascontiguousarray(x, dtype=np.float32)
    if (shape is not None and a.shape != shape) or not np.isfinite(a).all():
        raise ValueError(f'invalid affine input {a.shape}, expected {shape} and finite values')
    return a


def ptr(a):
    return None if a is None else a.ctypes.data


def geometry(bits):
    return {4: (128, 68), 6: (64, 52), 8: (64, 68)}[bits]


def clip_ls(values, bits, diagonal=None):
    """Return one packed byte row per group in input order."""
    g, size = geometry(bits)
    x = array(values)
    if not x.size or x.shape[-1] % g:
        raise ValueError('incomplete affine row')
    if diagonal is not None:
        diagonal = array(diagonal, (x.shape[-1],))
        if np.any(diagonal <= 0):
            raise ValueError('nonpositive diagonal')
    lib = library()
    fn = {4: lib.fit_q4_clip_ls_batch, 6: lib.fit_q6_batch, 8: lib.fit_q8_batch}[bits]
    dst = np.empty((x.size//g, size), np.uint8)
    if not fn(ptr(x), len(dst), ptr(dst), ptr(diagonal), x.shape[-1]):
        raise ValueError('unrepresentable FP16 affine group')
    return dst


def ple_q4(values):
    x = array(values)
    if x.ndim != 2 or x.shape[1] not in (16, 128):
        raise ValueError('expected Mini or full PLE rows')
    if x.shape[1] == 16:
        x = np.pad(x, ((0, 0), (0, 112)))
    dst = np.empty((len(x), 80), np.uint8)
    if not library().fit_ple_q4_batch(ptr(x), len(x), ptr(dst)):
        raise ValueError('unrepresentable FP16 PLE group')
    return dst


def gptaq(weights, x, bounds, ridge, *, dy=None, prior=None, alpha=.5, bits=4, debug=None):
    """Return wire rows and their FP32 reconstruction, including feedback.

    x and dy are premultiplied by student affinities, with consecutive rows
    for each expert. Supply a common PSD layer prior and a positive ridge
    per expert. For a single matrix, use bounds [0, n] and weights[None].
    """
    w = array(weights)
    count, m, d = w.shape
    g, size = geometry(bits)
    if bits not in (4, 6) or not w.size or d % g or m*d >= 2**31 or d*d >= 2**31:
        raise ValueError('invalid GPTAQ dimensions')
    a = array(x)
    idx = np.asarray(bounds)
    if (a.shape != (len(a), d) or len(a) >= 2**31 or idx.shape != (count+1,)
            or idx.dtype.kind not in 'iu' or idx[0] != 0 or idx[-1] != len(a)
            or np.any(idx[1:] < idx[:-1])):
        raise ValueError('invalid GPTAQ assignment bounds')
    idx = np.ascontiguousarray(idx, np.int32)
    if dy is not None:
        dy = array(dy, (len(a), m))
    if prior is not None:
        prior = array(prior, (d, d))
    r = array(ridge, (count,))
    if np.any(r <= 0) or not np.isfinite(alpha):
        raise ValueError('invalid GPTAQ regularization')
    if debug is not None and not (count == 1 and debug.shape == (m+d, d)
                                  and debug.flags.c_contiguous and debug.flags.writeable
                                  and debug.dtype == np.float32):
        raise ValueError('invalid GPTAQ debug buffer')
    status = np.empty(count, np.int32)
    packed = np.empty((count, m, d//g*size), np.uint8)
    out = np.empty_like(w)
    fn = library().fit_q4_gptaq_batch if bits == 4 else library().fit_q6_gptq_batch
    fn(ptr(w), ptr(out), ptr(packed), count, m, d, ptr(a), ptr(idx), ptr(dy),
       ptr(prior), ptr(r), alpha, ptr(status), ptr(debug))
    if status.any() or not np.isfinite(out).all():
        raise ValueError(f'GPTAQ factorization or quantization failed {status}')
    return packed, out
