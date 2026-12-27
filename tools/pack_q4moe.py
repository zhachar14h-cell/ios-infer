#!/usr/bin/env python3
"""Q4MOE v1 exporter. Mini and shortened benchmarks are opt-in test profiles.

Use --dry-run-plan for a complete offline check of the pinned source inventory.
Convert a complete checkpoint with --from-local or stream with --from-hf and
--streaming-shards. --probe-only is Range bounded.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
from dataclasses import asdict, dataclass
import errno
import fcntl
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from urllib.parse import quote
import uuid

import numpy as np

import fit_affine

from audit_layout import (BF16, CORE_MODES, ENTRY, I64, MIXED_CORES, MIXED_Q4, PAGE, PREFIX, RANK,
                          Q6, Q8, Q8_SENS_Q6_BULK,
                          align, encoding, fit_q2, norm_flags)
from fetch_refs import HF, REV, PROXY
from qwen4_schema import (BASE, Config, HASH_NAMES, MINI, PLE, REAL, REF, ROOT, audit_checkpoint,
                          hash_parameters, schema, table_rows, visual_schema)

CORE, ROUTED, TABLE = 1, 2, 3
NAMES = {CORE: 'resident_core.q4moe', ROUTED: 'routed_experts.q4moe', TABLE: 'ple_layer2.q4moe'}
VISUAL = 4
VISUAL_NAME = 'visual_encoder.q4moe'
PACK_NAMES = {**NAMES, VISUAL: VISUAL_NAME}
FP16, Q2, Q3, Q4, PLE_I8, PLE_Q4, FP32 = 1, 3, 4, 5, 6, 7, 9
CODECS = {'q2_5': Q2, 'q3_5': Q3, 'q4_25': Q4, 'bf16': BF16, 'fp32': FP32}
UNITS = {FP16: (1, 2), I64: (1, 8), Q2: (64, 20), Q3: (64, 28),
         Q4: (128, 68), Q6: (64, 52), Q8: (64, 68),
         PLE_I8: (128, 144), PLE_Q4: (128, 80), BF16: (1, 2), FP32: (1, 4)}
AFFINE = (Q2, Q3, Q4)
HC_UP = '.input_mix_weight_up.weight'
HC_UP_LIMITS = {'q8_0': 127, 'q6': 31}
HASH_KEYS = {PLE + name for name in HASH_NAMES}
# Pinned verbatim inputs from the Phase 1 snapshot. Synthetic generation is offline.
CONFIG_SHA = bytes.fromhex('14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba')
INDEX_SHA = bytes.fromhex('0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947')
TENSOR_COUNT, VISUAL_COUNT = 1466, 333
Q2_BUILD_DIR = ContextVar('q2_build_dir', default=None)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path, zero_field=False, uncached=False):
    h = hashlib.sha256()
    with path.open('rb', buffering=0) as src:
        if uncached and sys.platform == 'darwin':
            fcntl.fcntl(src, fcntl.F_NOCACHE, 1)
        if zero_field:
            h.update(src.read(216))
            h.update(bytes(32))
            src.seek(248)
        buf = bytearray(4 << 20)
        while True:
            n = src.readinto(buf)
            if not n:
                break
            h.update(memoryview(buf)[:n])
    return h.digest()


@dataclass(frozen=True)
class Span:
    role: int
    offset: int
    length: int
    codec: int
    # For a stack, write one span per expert. Gate and up are adjacent.
    count: int = 1
    stride: int = 0


@dataclass
class File:
    role: int
    directory: bytes
    entry_size: int
    codec: int
    stride: int
    records: int
    extent: int

    @property
    def start(self):
        return align(PREFIX.size + len(self.directory))

    @property
    def size(self):
        return self.start + align(self.extent)

    def header(self, c, generation, config_sha, index_sha):
        count = len(self.directory) // self.entry_size if self.entry_size else 0
        prefix = PREFIX.pack(b'Q4MOE', 1, self.role, 0x01020304, PAGE, 0, self.start,
                             self.size, self.extent, 256 if count else 0, count,
                             self.entry_size, self.codec, self.stride, self.records,
                             c.hidden, c.intermediate, c.layers, c.experts, c.streams,
                             1, c.topk, c.vocab, generation.bytes, bytes.fromhex(REV),
                             0, config_sha, index_sha, bytes(32), 0)
        return (prefix + self.directory).ljust(self.start, b'\0')


def row_bytes(width, codec, mini):
    group, unit = UNITS[codec]
    if mini and codec == Q4 and width == 64:
        width = 128  # one zero-extended group for the Mini down projection
    require(width % group == 0, 'group must end at a row boundary')
    return width // group * unit


def core_codec(name, profile, mini=False):
    if name in HASH_KEYS:
        return I64
    if profile in MIXED_CORES:
        return encoding(name, profile, mini)[1]
    if profile not in AFFINE:
        return profile
    # Mini has the same keys as a subset of the full checkpoint.
    return encoding(name, profile-1)[1]


def indexed_file(role, shapes, codecs, mini):
    """Build the shared CoreEntry layout, preserving the original source shapes."""
    data, spans = bytearray(), {}
    cursor = start = align(PREFIX.size + len(codecs)*ENTRY.size)
    for name, codec in sorted(codecs.items()):
        shape = shapes[name]
        if name == 'model.visual.patch_embed.proj.weight':
            shape = (shape[0], math.prod(shape[1:]))
        cols = shape[-1]
        group = UNITS[codec][0]
        if role == VISUAL and codec == Q4:
            require(cols % 4 == 0, 'unaligned visual projection: '+name)
            cols = align(cols, group)
        row = row_bytes(cols, codec, mini)
        length = math.prod(shape[:-1])*row
        cursor = align(cursor, 256)
        require(len(name.encode('ascii')) < 128, name)
        data.extend(ENTRY.pack(name.encode(), cursor, length, *shape,
                               *([0]*(4-len(shape))), len(shape), codec,
                               group, row, norm_flags(name) if role == CORE else 0))
        spans[name] = Span(role, cursor, length, codec)
        cursor += length
    return File(role, bytes(data), ENTRY.size, 0, 0, len(spans), cursor-start), spans


def mini_visual_schema():
    return visual_schema(width=32, side=4, patch=2, depth=2, intermediate=64, output=MINI.hidden)


def mini_visual_weights():
    rng = np.random.default_rng(0x514D4F45 ^ 0x564953)
    return {k: rng.standard_normal(shape, dtype=np.float32)*np.float32(0.07) +
            np.float32(1.0 if 'norm' in k and k.endswith('weight') else 0.0)
            for k, shape in mini_visual_schema().items()}


class VisualPlan:
    def __init__(self, c=REAL, visual_codec=None):
        self.config = c
        mini = c == MINI
        if visual_codec is None:
            visual_codec = 'bf16' if mini else 'q4_25'
        projection = CODECS.get(visual_codec, visual_codec)
        require(projection in (BF16, Q4), 'unsupported visual codec')
        self.shapes = mini_visual_schema() if mini else visual_schema()
        # In the source schema the patch kernel is still rank five. Only the
        # position table and the attention, MLP and merger weights are rank two.
        codecs = {name: projection if len(shape) == 2 and name != 'model.visual.pos_embed.weight'
                  else BF16 for name, shape in self.shapes.items()}
        file, self.spans = indexed_file(VISUAL, self.shapes, codecs, mini)
        self.files = {VISUAL: file}


def factor_group_hessians(H, damp, *, ridge_floor=0.):
    """Factor (..., 64, 64) Hessians in FP64. Damping affects only U.

    A positive ridge_floor adds the empirical-Bayes prior covariance to h_score
    so rank-deficient expert slices have rank 64 in quad_loss and the 2x2 (s, b)
    least-squares fit. With zero floor, h_score is bit-identical to h in FP32.
    """
    h = np.asarray(H, dtype=np.float64)
    require(h.shape[-2:] == (64, 64) and h.size and np.isfinite(h).all(), 'invalid group Hessian')
    require(np.isfinite(damp) and damp >= 0, 'invalid Hessian damping')
    h = .5*(h+h.swapaxes(-1, -2))
    diag = h.diagonal(axis1=-2, axis2=-1)
    require((diag >= 0).all(), 'negative Hessian diagonal')
    perm = np.argsort(-diag, axis=-1, kind='stable').astype('<i4')
    floors = np.broadcast_to(ridge_floor, h.shape[:-2])
    require(np.isfinite(floors).all() and (floors >= 0).all(), 'invalid Hessian ridge floor')
    u = np.empty(h.shape, dtype='<f4')
    eye = np.eye(64)
    for idx in np.ndindex(h.shape[:-2]):
        p = perm[idx]
        hp = h[idx][np.ix_(p, p)]
        mean = np.trace(hp)/64
        if mean <= 0:
            u[idx] = (1.0 / math.sqrt(floors[idx])) * eye if floors[idx] > 0 else eye
            continue
        ridge = max(damp*mean, floors[idx], 1e-12)
        for attempt in range(16):
            try:
                L = np.linalg.cholesky(hp + ridge*eye)
                linv = np.linalg.solve(L, eye)
                inv = linv.T @ linv
                u[idx] = np.linalg.cholesky(.5*(inv+inv.T)).T
                break
            except np.linalg.LinAlgError:
                if attempt == 15:
                    raise
                ridge = max(2*ridge, 1e-7*mean)
    # Skip the addition at zero floor to preserve signed zeros.
    h_score = h + floors[..., None, None] * eye if floors.any() else h
    return np.ascontiguousarray(h_score, dtype='<f4'), np.ascontiguousarray(perm), u


def checked_factors(factors, shape):
    """Validate every extent before exposing raw contiguous pointers to ctypes."""
    h, p, u = (np.asarray(a) for a in factors)
    e, _, cols = shape
    dims = (cols//64, 64, 64)
    require(h.shape in (dims, (e, *dims)) and p.shape == h.shape[:-1] and u.shape == h.shape,
            'invalid activation Hessian shapes')
    require(p.dtype.kind in 'iu' and np.array_equal(np.sort(p, axis=-1),
            np.broadcast_to(np.arange(64), p.shape)), 'invalid Hessian permutation')
    h, p, u = (np.ascontiguousarray(a, dtype=t) for a, t in zip((h, p, u), ('<f4', '<i4', '<f4')))
    diag = h.diagonal(axis1=-2, axis2=-1)
    require(np.isfinite(h).all() and (diag >= 0).all() and np.array_equal(h, h.swapaxes(-1, -2))
            and (np.diff(np.take_along_axis(diag, p, axis=-1), axis=-1) <= 0).all(),
            'invalid Hessian or act_order')
    require(np.isfinite(u).all() and (u.diagonal(axis1=-2, axis2=-1) > 0).all()
            and not np.tril(u, -1).any(), 'invalid Hessian Cholesky factor')
    return h, p, u


def load_hessians(path, shapes):
    """NPZ keys are STACK.H, STACK.perm, STACK.U or STACK[.H] + [STACK.]damp.
    A directory manifest maps each STACK to a relative NPZ with keys H/perm/U
    or H/damp. It can also map to {"file": "...npz", "damp": 0.01}.
    """
    path = Path(path)
    stacks = {}
    metadata = hashlib.sha256(b'q2-hessian-v1')

    def load(name, data, prefix='', damp=.01):
        require(name in shapes and '.mlp.experts.' in name, 'unknown expert stack '+name)
        key = prefix+'H' if prefix+'H' in data else name
        require(key in data, 'missing H for '+name)
        h = data[key]
        if prefix+'perm' in data or prefix+'U' in data:
            require(prefix+'perm' in data and prefix+'U' in data, 'incomplete factors for '+name)
            factors = h, data[prefix+'perm'], data[prefix+'U']
        else:
            damping = data[prefix+'damp'] if prefix+'damp' in data else data.get('damp', damp)
            factors = factor_group_hessians(h, float(np.asarray(damping).item()))
        stacks[name] = checked_factors(factors, shapes[name])
        metadata.update(name.encode())
        for a in stacks[name]:
            metadata.update(memoryview(a).cast('B'))

    if path.is_dir():
        manifest = (path/'manifest.json').read_bytes()
        metadata.update(manifest)
        mapping = json.loads(manifest)
        for name, spec in sorted(mapping.get('stacks', mapping).items()):
            if isinstance(spec, str):
                spec = {'file': spec}
            filename = (path/spec['file']).resolve()
            require(path.resolve() in filename.parents, 'Hessian path outside manifest directory')
            with np.load(filename, allow_pickle=False) as data:
                load(name, data, damp=spec.get('damp', .01))
    else:
        metadata.update(digest(path))
        with np.load(path, allow_pickle=False) as data:
            names = {key if key in shapes else key.rsplit('.', 1)[0] for key in data.files if key != 'damp'}
            for name in sorted(names):
                load(name, data, name+'.')
    require(stacks, 'empty activation Hessians')
    return stacks, metadata.digest()


def expert_factors(factors, e):
    if factors is not None and factors[0].ndim == 4:
        return tuple(a[e] for a in factors)
    return factors


class Plan:
    def __init__(self, c=REAL, core=Q3, routed=Q2, ple=PLE_I8, layers=None, *,
                 quant_mode=None, act_scales=None, act_hessians=None, hc_up_sim='none'):
        self.config = c
        self.dynamic = core == Q8_SENS_Q6_BULK
        require(routed in AFFINE or (c == MINI and routed in (FP32, BF16)), 'unsupported routed codec')
        self.shapes = schema(c)
        require(hc_up_sim == 'none' or hc_up_sim in HC_UP_LIMITS, 'invalid HC_up simulation')
        self.hc_up_sim = hc_up_sim
        calibrated = act_hessians is not None or act_scales is not None
        self.refine = (core in MIXED_CORES or calibrated) if quant_mode is None else quant_mode == 'ls'
        self.act_hessians = {}
        self.hessian_digest = None
        if act_hessians is not None:
            require(self.refine and routed == Q2, '--act-hessians requires Q2_5 experts and LS')
            self.act_hessians, self.hessian_digest = load_hessians(act_hessians, self.shapes)
        self.act_scales = {}
        if act_scales is not None:
            require(self.refine and routed == Q2, '--act-scales requires Q2_5 experts and LS')
            with np.load(act_scales, allow_pickle=False) as data:
                require(data.files, 'empty activation scales')
                for name in data.files:
                    require(name in self.shapes and '.mlp.experts.' in name, 'unknown expert stack '+name)
                    w = np.ascontiguousarray(data[name], dtype='<f8')
                    cols = self.shapes[name][-1]
                    require(w.shape in ((cols,), (c.experts, cols)) and np.isfinite(w).all()
                            and (w >= 0).all() and w.any(axis=-1).all(), 'invalid activation scales for '+name)
                    self.act_scales[name] = w
        self.layers = c.layers if layers is None else layers
        self.reachable = sum(hash_parameters(c)['ngram_heads_vocab_sizes'])
        require(1 <= self.layers <= c.layers, 'invalid --expert-layers')
        mini = c == MINI
        codecs = {k: core_codec(k, core, mini) for k in self.shapes
                  if '.mlp.experts.' not in k and '.ngram_embedding.' not in k}
        file, self.spans = indexed_file(CORE, self.shapes, codecs, mini)
        self.files = {CORE: file}

        count = (self.layers+1)*c.experts
        rank = b''.join(RANK.pack(*divmod(i, c.experts), 0) for i in range(count))
        gate = c.intermediate*row_bytes(c.hidden, routed, mini)
        down = c.hidden*row_bytes(c.intermediate, routed, mini)
        stride = align(2*gate+down)
        require(mini or stride == 3*gate == 3*down, 'expert padding in v1')
        experts = File(ROUTED, rank, RANK.size, routed, stride, count, count*stride)
        self.files[ROUTED] = experts
        for i in range(self.layers+1):
            prefix = BASE+f'layers.{i}.' if i < self.layers else 'mtp.layers.0.'
            off = experts.start + i*c.experts*stride
            for part, delta, size in [('gate_up_proj', 0, 2*gate), ('down_proj', 2*gate, down)]:
                self.spans[prefix+'mlp.experts.'+part] = Span(
                    ROUTED, off+delta, size, routed, c.experts, stride)

        rows = table_rows(c)
        stride = UNITS[ple][1] if ple in (PLE_I8, PLE_Q4) else row_bytes(c.hidden//16, ple, mini)
        self.files[TABLE] = File(TABLE, b'', 0, ple, stride, rows, stride*rows)
        part_size = rows//c.shards * stride
        for j in range(c.shards):
            key = PLE+f'ngram_embedding.shard_{j}.weight'
            self.spans[key] = Span(TABLE, PAGE+j*part_size, part_size, ple)
        self.validate()

    def validate(self):
        c = self.config
        if self.layers == c.layers:
            require(self.shapes.keys() == self.spans.keys(), 'incomplete destination map')
        for role, file in self.files.items():
            intervals = []
            for name, span in self.spans.items():
                if span.role != role:
                    continue
                dims = self.shapes[name]
                if role == ROUTED:
                    require(dims[0] == span.count and span.stride == file.stride, name)
                    require(span.length == dims[1]*row_bytes(dims[2], span.codec, c == MINI), name)
                elif role == TABLE:
                    number = int(name.split('shard_')[1].split('.')[0])
                    require(span.length == dims[0]*file.stride and
                            span.offset == PAGE+number*span.length, name)
                for i in range(span.count):
                    a = span.offset+i*span.stride
                    intervals.append((a, a+span.length, name))
            end = file.start
            for a, b, name in sorted(intervals):
                if role == CORE:
                    end = align(end, 256)
                if role == ROUTED and name.endswith('gate_up_proj'):
                    end = align(end)
                require(end == a and a < b <= file.size, 'invalid destination '+name)
                end = b
            if role == ROUTED:
                end = align(end)
            require(end == file.start+file.extent, 'payload gap')
        if c == REAL:
            require(len([s for s in self.spans.values() if s.role == CORE]) == 923, 'core count')
            require(self.files[ROUTED].stride//PAGE == {Q2: 60, Q3: 84, Q4: 102}[
                self.files[ROUTED].codec], 'routed stride')


@dataclass
class Source:
    header: bytes
    size: int
    tensors: dict
    sha256: str


def local_header(path):
    require(path.is_file(), 'missing checkpoint shard '+str(path))
    with path.open('rb') as src:
        prefix = src.read(8)
        require(len(prefix) == 8, 'truncated header length in '+path.name)
        n, = struct.unpack('<Q', prefix)
        require(0 < n <= 64_000_000, 'invalid header length in '+path.name)
        header = prefix+src.read(n)
        require(len(header) == 8+n, 'truncated header in '+path.name)
        return header


def checkpoint(plan, local_dir=None, *, routed_only=False):
    root = REF if local_dir is None else local_dir
    require(root.is_dir(), 'missing checkpoint directory '+str(root))
    for name, expected in [('config.json', CONFIG_SHA), ('model.safetensors.index.json', INDEX_SHA)]:
        path = root/name
        require(path.is_file() and digest(path) == expected, 'missing or wrong source revision: '+name)
    index = json.loads((root/'model.safetensors.index.json').read_bytes())
    weights = index['weight_map']
    hashes = {f: h for h, f in (line.split() for line in
              (ROOT/'tools/qwen4_shards.sha256').read_text().splitlines())}
    require(set(hashes) == set(weights.values()), 'incomplete LFS manifest')
    visual_only = VISUAL in plan.files
    if visual_only:
        # Select from the authenticated index before opening any shard. A
        # mixed shard still needs its complete header and whole-file digest.
        visual = shapes = plan.shapes
        require({k for k in weights if k.startswith('model.visual.')} ==
                visual.keys() == plan.spans.keys(), 'visual coverage')
        names = {weights[k] for k in visual}
    else:
        inventory = (ROOT/'docs/checkpoint_tensors.tsv').read_text()
        if local_dir is None:
            # Also audit the separately cached config, headers and PLE constants.
            require(audit_checkpoint() == inventory, 'inventory drift')
        visual = visual_schema()
        shapes = {**plan.shapes, **visual}
        require(len(weights) == TENSOR_COUNT and len(visual) == VISUAL_COUNT and
                weights.keys() == shapes.keys() and plan.spans.keys() == plan.shapes.keys(), 'coverage')
        names = hashes.keys()
        if routed_only:
            names = {weights[k] for k, span in plan.spans.items() if span.role == ROUTED}
            lines = inventory.splitlines()
            inventory = '\n'.join([lines[0]] + [line for line in lines[1:] if line.split('\t')[3] in names])+'\n'
    rows = ['name\tdtype\tshape\tshard\tdata_begin\tdata_end']
    sources, total = {}, 0
    for name in sorted(names):
        header = (local_header(root/name) if local_dir is not None else
                  (REF/'headers'/Path(name).with_suffix('.header')).read_bytes())
        require(len(header) >= 8 and struct.unpack_from('<Q', header)[0] == len(header)-8,
                'invalid header length in '+name)
        meta = json.loads(header[8:])
        meta.pop('__metadata__', None)
        require(meta.keys() == {k for k, shard in weights.items() if shard == name},
                'index does not match '+name)
        end = 0
        for key, t in sorted(meta.items(), key=lambda x: x[1]['data_offsets']):
            dtype = 'I64' if key in HASH_KEYS else 'BF16'
            shape = t['shape']
            require(t['dtype'] == dtype and (key not in shapes or tuple(shape) == shapes[key]),
                    'wrong dtype or shape: '+key)
            if not visual_only and key not in visual:
                require((plan.spans[key].codec == I64) == (dtype == 'I64'), key)
            start, stop = t['data_offsets']
            require(start == end and stop == start+math.prod(shape)*(8 if dtype == 'I64' else 2),
                    'invalid tensor interval: '+key)
            rows.append('\t'.join((key, dtype, 'x'.join(map(str, shape)), name, str(start), str(stop))))
            end = stop
        total += end
        size = len(header)+end
        if local_dir is not None:
            require(size == (root/name).stat().st_size, 'wrong shard size: '+name)
        else:
            require(size < 25_000_000_000, 'shard exceeds scratch space cap')
        sources[name] = Source(header, size, meta, hashes[name])
    if visual_only:
        print(f'PASS {len(visual)} visual tensors in {len(sources)}/{len(hashes)} shards, '
              f'{total:,} source bytes including mixed shards.')
        return sources
    if not routed_only:
        require(total == index['metadata']['total_size'], 'wrong checkpoint size')
    require('\n'.join(rows)+'\n' == inventory, 'inventory drift')
    if routed_only:
        for src in sources.values():
            src.tensors = {k: v for k, v in src.tensors.items() if '.mlp.experts.' in k}
        require({k for src in sources.values() for k in src.tensors} ==
                {k for k, span in plan.spans.items() if span.role == ROUTED}, 'incomplete routed inventory')
        return sources
    core, routed, ple = (sum(s.role == role for s in plan.spans.values()) for role in (CORE, ROUTED, TABLE))
    print(f'PASS {len(weights)}/{TENSOR_COUNT} tensors in {len(sources)} shards, '
          f'{total:,} source bytes. {core} core + {routed} expert stacks + {ple} PLE shards mapped, '
          f'{len(visual)} vision excluded.')
    return text_shards(sources, report=True)


def text_shards(sources, report=False):
    # Mixed shards must still be downloaded and authenticated as whole files.
    needed = {n: s for n, s in sources.items()
              if not s.tensors or any(not k.startswith('model.visual.') for k in s.tensors)}
    if report:
        size = sum(s.size for s in needed.values())
        print(f'Text + MTP requires {len(needed)}/{len(sources)} shards, {size:,} B '
              f'({size/1e9:.9f} GB including headers). Skipping {len(sources)-len(needed)} vision-only.')
    return needed


@lru_cache(None)
def q2_functions():
    # ctypes releases the GIL during independent group batches.
    src = Path(__file__).with_name('fit_q2.cpp')
    with tempfile.TemporaryDirectory(dir=Q2_BUILD_DIR.get()) as tmp:
        lib = Path(tmp)/'fit_q2.dylib'
        subprocess.run([os.environ.get('CXX', 'clang++'), '-std=c++20', '-O3',
                        '-ffp-contract=off', '-shared', '-fPIC', str(src), '-o', str(lib)],
                       env=dict(os.environ, TMPDIR=tmp), check=True)
        dll = ctypes.CDLL(str(lib))
        fn = dll.fit_q2_batch
        fn.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                       ctypes.c_bool, ctypes.c_void_p, ctypes.c_size_t)
        fn.restype = ctypes.c_bool
        hess = dll.fit_q2_hessian_batch
        hess.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
        hess.restype = ctypes.c_bool
        return fn, hess


def q2_library():
    return q2_functions()[0]


@lru_cache(None)
def quant_workers():
    return ThreadPoolExecutor(min(os.cpu_count() or 1, 12))


def pack_q2(groups, refine=False, weights=None, hessians=None):
    groups = np.ascontiguousarray(groups, dtype='<f8')
    require(groups.ndim == 2 and groups.shape[1] == 64, 'invalid Q2 groups')
    if hessians is not None:
        fn = q2_functions()[1]
        per_row = len(hessians[0])
        dims = ((per_row, 64, 64), (per_row, 64), (per_row, 64, 64))
        require(per_row and len(hessians) == 3 and
                all(a.shape == shape and a.dtype == dtype and a.flags.c_contiguous
                    for a, shape, dtype in zip(hessians, dims, ('<f4', '<i4', '<f4'))), 'invalid Q2 factors')
        args = tuple(a.ctypes.data for a in hessians)
    else:
        fn = q2_library()
        if weights is not None:
            weights = np.ascontiguousarray(weights, dtype='<f8')
            require(weights.ndim == 1 and weights.size and weights.size % 64 == 0, 'invalid Q2 weights')
        per_row = len(weights)//64 if weights is not None else 1
        args = refine, weights.ctypes.data if weights is not None else None
    out = np.empty((len(groups), 20), dtype=np.uint8)
    # Start each worker on a row boundary so the same diagonal applies to all rows.
    target = 256 if hessians is not None else 1024
    batch = max(1, target//per_row)*per_row

    def fit(start):
        stop = min(len(groups), start+batch)
        if not fn(groups[start:].ctypes.data, stop-start, out[start:].ctypes.data,
                  *args, per_row):
            raise ValueError('unrepresentable Q2_5 group')

    list(quant_workers().map(fit, range(0, len(groups), batch)))
    return out.tobytes()


def pack_words(codes, bits):
    # Each 32-bit lane consumes consecutive columns, low bits first.
    per_word = 32//bits
    lanes = codes.reshape(len(codes), -1, per_word).astype('<u4')
    words = np.bitwise_or.reduce((lanes & ((1 << bits)-1)) <<
                                 (np.arange(per_word, dtype='<u4')*bits), axis=2)
    return words.view(np.uint8)


def refine_affine(x, q, params, qmax):
    """Three FP32 least-squares updates, accepting only strict stored-error improvements."""
    xf = x.astype('<f4')
    mean = xf.mean(axis=1)
    centered = xf - mean[:, None]
    scale, bias = params.astype('<f8').T
    best = np.square(x - (scale[:, None]*q + bias[:, None])).sum(axis=1)
    for _ in range(3):
        codes = q.astype('<f4')
        avg = codes.mean(axis=1)
        codes -= avg[:, None]
        var = np.einsum('ij,ij->i', codes, codes)
        cov = np.einsum('ij,ij->i', codes, centered)
        slope = np.divide(cov, var, out=np.ones_like(var), where=var > 0)
        with np.errstate(over='ignore', invalid='ignore'):
            proposal = np.column_stack((np.maximum(2**-24, slope), mean - slope*avg)).astype('<f2')
            scale, bias = proposal.astype('<f8').T
            candidate = np.rint((x - bias[:, None])/scale[:, None]).clip(0, qmax)
            error = np.square(x - (scale[:, None]*candidate + bias[:, None])).sum(axis=1)
        better = (var > 0) & (error < best)
        if not better.any():
            break
        params[better] = proposal[better]
        q[better] = candidate[better]
        best[better] = error[better]


def affine(values, codec, mini=False, *, pad_partial_group=False, refine=False, weights=None, hessians=None):
    group, unit = UNITS[codec]
    cols = values.shape[-1]
    tail = cols % group
    if pad_partial_group and tail:
        require(codec == Q4 and cols % 4 == 0, 'invalid partial Q4_25 group')
        # Pad each row with its final group's own minimum. Including zero
        # would change the quantization range for a one-sided group.
        rows = values.reshape(-1, cols)
        values = np.empty((len(rows), align(cols, group)), dtype=rows.dtype)
        values[:, :cols] = rows
        values[:, cols:] = rows[:, -tail:].min(axis=1, keepdims=True)
    elif mini and codec == Q4 and cols == 64:
        values = np.pad(values.reshape(-1, 64), ((0, 0), (0, 64)))
    require(values.shape[-1] % group == 0, 'affine group across rows')
    if codec in (Q6, Q8):
        require(hessians is None, 'use fit_affine.gptaq for full-width Cholesky')
        return fit_affine.clip_ls(values, 6 if codec == Q6 else 8, weights).tobytes()
    x = np.ascontiguousarray(values, dtype='<f8').reshape(-1, group)
    require(np.isfinite(x).all(), 'nonfinite weights')
    if weights is not None:
        weights = np.ascontiguousarray(weights, dtype='<f8')
        require(codec == Q2 and weights.shape == (cols,) and np.isfinite(weights).all()
                and (weights >= 0).all() and weights.any(), 'invalid Q2 column weights')
    if hessians is not None:
        require(codec == Q2 and len(hessians[0])*64 == cols, 'wrong Hessian group count')
    if codec == Q2:
        return pack_q2(x, refine, weights, hessians)
    qmax = 7 if codec == Q3 else 15
    lo = x.min(axis=1)
    delta = x.max(axis=1) - lo
    params = np.column_stack((np.where(delta == 0, 1, np.maximum(2**-24, delta/qmax)), lo))
    with np.errstate(over='ignore'):
        params = params.astype('<f2')
    require(np.isfinite(params).all(), 'unrepresentable affine group')
    s, b = params.astype('<f8').T
    q = np.rint((x-b[:, None])/s[:, None]).clip(0, qmax).astype(np.uint8)
    q[delta == 0] = 0
    if refine:
        refine_affine(x, q, params, qmax)
    result = np.empty((len(x), unit), np.uint8)
    result[:, :4] = params.view(np.uint8)
    if codec == Q3:
        result[:, 4:20] = pack_words(q, 2)
        result[:, 20:] = pack_words(q >> 2, 1)  # one high word per lane pair
    else:
        result[:, 4:] = pack_words(q, 4)
    return result.tobytes()


def ple_rows(values, codec, *, refine=False):
    if codec == PLE_Q4 and refine:
        return fit_affine.ple_q4(values).tobytes()
    if values.shape[-1] == 16:
        values = np.pad(values, ((0, 0), (0, 112)))
    x = values.astype('<f8').reshape(-1, 8, 16)
    require(np.isfinite(x).all(), 'nonfinite PLE weights')
    limit = 127 if codec == PLE_I8 else 7
    peak = np.abs(x).max(axis=2)
    with np.errstate(over='ignore'):
        scales = np.where(peak == 0, 1, np.maximum(2**-24, peak/limit)).astype('<f2')
    require(np.isfinite(scales).all(), 'unrepresentable PLE scale')
    q = np.rint(x/scales[:, :, None]).clip(-limit, limit).astype(np.int8).reshape(-1, 128)
    out = np.empty((len(x), UNITS[codec][1]), np.uint8)
    out[:, :16] = scales.view(np.uint8)
    out[:, 16:] = q.view(np.uint8) if limit == 127 else pack_words(q, 4)
    return out.tobytes()


def widen_bf16(raw):
    return (raw.astype('<u4') << 16).view('<f4')


def sim_quantize_hc_up_bf16(values, mode, group_size=64):
    """Return v1-compatible BF16 bytes and the pre-BF16 FP32 reconstruction."""
    require(mode in HC_UP_LIMITS, 'expected q8_0 or q6')
    values = np.asarray(values)
    require(values.ndim and values.size and values.dtype in ('<u2', '<f4', '<f8'),
            'expected nonempty BF16 or floating-point HC_up weights')
    cols = values.shape[-1]
    require(group_size == 64 and (cols == 32 or cols % group_size == 0),
            'expected HC_up width 32 or a multiple of 64')
    width = min(cols, group_size)
    x = widen_bf16(values) if values.dtype == '<u2' else values
    x = x.astype('<f8', copy=False).reshape(-1, width)
    require(np.isfinite(x).all(), 'nonfinite HC_up weights')
    limit = HC_UP_LIMITS[mode]
    peak = np.abs(x).max(axis=1)
    with np.errstate(over='ignore'):
        scales = np.where(peak == 0, 1., np.maximum(2**-24, peak/limit)).astype('<f2')
    require(np.isfinite(scales).all(), 'unrepresentable HC_up scale')
    q = np.rint(x/scales.astype('<f8')[:, None]).clip(-limit, limit).astype(np.int8)
    restored = (scales.astype('<f4')[:, None]*q.astype('<f4')).reshape(values.shape)
    return encode(restored, BF16, False), restored


def encode(raw, codec, mini, *, visual=False, refine=False, weights=None, hessians=None):
    if codec == I64:
        return raw.tobytes()
    if raw.dtype == np.dtype('<u2'):
        if codec == BF16:
            return raw.tobytes()  # do not narrow BF16 through binary16
        x = widen_bf16(raw)
    else:
        x = raw
    if codec == FP32:
        return x.tobytes()
    if codec == BF16:
        bits = x.view('<u4')
        return ((bits+0x7fff+((bits >> 16) & 1)) >> 16).astype('<u2').tobytes()
    if codec in (PLE_I8, PLE_Q4):
        return ple_rows(x, codec, refine=refine)
    return affine(x, codec, mini, pad_partial_group=visual, refine=refine, weights=weights, hessians=hessians)


def write_at(fd, off, data):
    remaining = memoryview(data).cast('B')
    while remaining:
        n = os.pwrite(fd, remaining, off)
        if n <= 0:
            raise OSError('short pwrite')
        remaining = remaining[n:]
        off += n


def write_tensor(plan, fds, name, raw):
    span = plan.spans[name]
    mini = plan.config == MINI
    if span.role == VISUAL:
        require(raw.shape == plan.shapes[name], 'wrong visual source shape: '+name)
    dynamic = span.role != VISUAL and plan.dynamic
    refine = (span.role in (CORE, ROUTED) and plan.refine) or (dynamic and span.role == TABLE)
    weights = plan.act_scales.get(name) if span.role == ROUTED else None
    factors = plan.act_hessians.get(name) if span.role == ROUTED else None
    if span.codec == I64:
        expected = hash_parameters(plan.config)[name[len(PLE):]]
        require(raw.tolist() == expected, 'wrong hash buffer '+name)
    for e in range(span.count):
        src = raw[e] if span.role == ROUTED else raw
        diagonal = weights[e] if weights is not None and weights.ndim == 2 else weights
        pos = span.offset + e*span.stride
        start = pos
        # gate_up_proj is [E, 2I, H], contiguous gate then up for this e.
        # Explicitly split at I. Do not pair gate[e] with up[e+1].
        if name.endswith('.gate_up_proj'):
            batch = plan.config.intermediate
        else:
            batch = max(1, (1 << 20)//math.prod(src.shape[1:]))
        for i in range(0, len(src), batch):
            part = src[i:i+batch]
            if span.role == TABLE and span.codec in (PLE_I8, PLE_Q4):
                first = (span.offset-PAGE)//plan.files[TABLE].stride + i
                if first+len(part) > plan.reachable:
                    part = part.copy()
                    part[max(0, plan.reachable-first):] = 0
            if dynamic and span.codec == Q4:
                x = (part.astype('<u4') << 16).view('<f4') if part.dtype == np.uint16 else part
                if mini and x.shape[-1] == 64:
                    x = np.pad(x, ((0, 0), (0, 64)))
                data = fit_affine.clip_ls(x, 4).tobytes()
            else:
                data = encode(part, span.codec, mini, visual=span.role == VISUAL, refine=refine,
                              weights=diagonal, hessians=expert_factors(factors, e))
            if (span.role == CORE and span.codec == BF16 and name.endswith(HC_UP)
                    and plan.hc_up_sim != 'none'):
                # Mini sources are FP32. Start from the same BF16 as a cloned pack.
                bf16 = np.frombuffer(data, '<u2').reshape(part.shape)
                data, _ = sim_quantize_hc_up_bf16(bf16, plan.hc_up_sim)
            write_at(fds[span.role], pos, data)
            pos += len(data)
        require(pos-start == span.length, 'wrong output length '+name)


def mini_source(root):
    manifest = json.loads((root/'manifest.json').read_bytes())
    config = json.dumps(asdict(MINI), sort_keys=True).encode()
    require(manifest['version'] == 1 and manifest['config'] == json.loads(config)
            and manifest['ple_layer_ids'] == [2], 'wrong Mini config')
    weights = manifest['files']['weights.bin']
    path = root/'weights.bin'
    require(path.stat().st_size == weights['bytes'] and
            digest(path).hex() == weights['sha256'], 'bad Mini digest')
    tensors = weights['tensors']
    shapes = schema(MINI)
    require(tensors.keys() == shapes.keys(), 'wrong Mini keys')
    arrays = {}
    end = 0
    for key, t in sorted(tensors.items(), key=lambda x: x[1]['offset']):
        dtype = '<i8' if key in HASH_KEYS else '<f4'
        require(t['dtype'] == dtype and tuple(t['shape']) == shapes[key] and
                t['offset'] == align(end, 64), key)
        a = np.memmap(path, dtype=dtype, mode='r', offset=t['offset'], shape=shapes[key])
        require(a.nbytes == t['nbytes'] and np.isfinite(a).all(), key)
        end = t['offset']+a.nbytes
        arrays[key] = a
    require(end == weights['bytes'], 'unexpected trailing Mini data')
    return arrays, hashlib.sha256(config).digest(), digest(root/'manifest.json')


DEFAULT_JOBS = 8
CURL_PROTOCOLS = '=https'
# DNS/connect, HTTP/2, partial transfer, timeout, empty reply, send/receive.
TRANSIENT_CURL_ERRORS = {5, 6, 7, 16, 18, 28, 52, 55, 56, 92}
ORIGINS = {'ModelScope': f'https://www.modelscope.cn/api/v1/models/{HF}/repo?Revision=master&FilePath=',
           'HF': f'https://huggingface.co/{HF}/resolve/{REV}/'}
PROBE_BYTES = 2_000_000
TOKENIZER_SHA = 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e'
TOKENIZER_TEMP_PREFIX = '.tokenizer.json.tmp-'


@dataclass(frozen=True)
class MirrorOrder:
    first: str
    hf_proxy: str = PROXY


def transport(origin, proxy):
    direct = isinstance(proxy, MirrorOrder) and origin == 'ModelScope'
    if isinstance(proxy, MirrorOrder):
        proxy = '' if direct else proxy.hf_proxy
    env = os.environ.copy()
    # Both origins are HTTPS. Honor HTTP_PROXY as a fallback and allow an
    # explicit empty --proxy to opt out even when ALL_PROXY is set.
    if proxy is None:
        # Keep credentials supplied through the environment out of argv.
        value = (env.get('HTTPS_PROXY') or env.get('https_proxy') or
                 env.get('HTTP_PROXY') or env.get('http_proxy'))
        if value:
            env['https_proxy'] = env['HTTPS_PROXY'] = value
    else:
        env['NO_PROXY'] = env['no_proxy'] = ''
    proxy_args = ['--proxy', proxy] if proxy is not None else []
    if direct:
        proxy_args.extend(['--noproxy', '*'])
    return proxy_args, env


def mirror_url(origin, name):
    return ORIGINS[origin]+quote(name, safe='' if origin == 'ModelScope' else '/')


def routes(name, proxy):
    first = proxy.first if isinstance(proxy, MirrorOrder) else 'ModelScope'
    for origin in sorted(ORIGINS, key=lambda k: k != first):
        yield mirror_url(origin, name), *transport(origin, proxy)


def probe_mirrors(sources, proxy=None):
    name, src = next((n, s) for n, s in sources.items() if s.size >= PROBE_BYTES)
    policy = MirrorOrder('ModelScope', PROXY if proxy is None else proxy)
    speed = {}
    print(f'Range probe {name}, {PROBE_BYTES:,} B per origin, including connection and redirects')
    for origin in ORIGINS:
        args, env = transport(origin, policy)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'prefix'
            result = subprocess.run(['curl', '-q', '-fsSL', '--proto', CURL_PROTOCOLS, *args,
                '--connect-timeout', '6', '--max-time', '25', '--range', f'0-{PROBE_BYTES-1}',
                '--max-filesize', str(PROBE_BYTES), '--output', str(path),
                '-w', '%{http_code} %{time_total}', mirror_url(origin, name)],
                env=env, capture_output=True, text=True)
            info = result.stdout.split()
            if (result.returncode or len(info) != 2 or info[0] != '206' or not path.exists()
                    or path.stat().st_size != PROBE_BYTES or not path.read_bytes().startswith(src.header)
                    or float(info[1]) <= 0):
                print(f'{origin} unavailable: curl {result.returncode}, {result.stdout} {result.stderr.strip()}')
                continue
            speed[origin] = PROBE_BYTES / 1e6 / float(info[1])
            print(f'{origin} HTTP 206 in {info[1]} s = {speed[origin]:.6f} MB/s')
    if not speed:
        raise OSError('neither CDN returned a verified range')
    # Prefer direct traffic when the rates are within 10%.
    first = 'ModelScope' if speed.get('ModelScope', 0) >= .9*max(speed.values()) else 'HF'
    print('Preferred origin:', first)
    return MirrorOrder(first, policy.hf_proxy)


def fetch_tokenizer(dest, proxy=None):
    # The pinned release places its HF byte-level JSON under tokenizer-compat/.
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/'tokenizer.json'
    if path.is_file() and not path.is_symlink() and digest(path).hex() == TOKENIZER_SHA:
        return
    with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
        part = Path(tmp.name)
    try:
        cached = REF/'tokenizer.json'
        if cached.is_file() and digest(cached).hex() == TOKENIZER_SHA:
            shutil.copyfile(cached, part)
        else:
            for url, args, env in routes('tokenizer-compat/tokenizer.json', proxy):
                result = subprocess.run(['curl', '-q', '-fsSL', '--proto', CURL_PROTOCOLS, *args,
                    '--max-time', '90', '--max-filesize', '20000000', '--output', str(part), url], env=env)
                if not result.returncode and digest(part).hex() == TOKENIZER_SHA:
                    break
        require(digest(part).hex() == TOKENIZER_SHA, 'tokenizer SHA-256 mismatch')
        with part.open('rb') as f:
            os.fsync(f.fileno())
        os.replace(part, path)
        fsync_directory(dest)
    finally:
        part.unlink(missing_ok=True)


def copy_local_tokenizer(path, staging):
    tmp = tempfile.NamedTemporaryFile(dir=staging, prefix=TOKENIZER_TEMP_PREFIX, delete=False)
    part = Path(tmp.name)
    try:
        with tmp as dst, path.open('rb') as src:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        require(digest(part).hex() == TOKENIZER_SHA, 'copied tokenizer SHA-256 mismatch')
        os.replace(part, staging/'tokenizer.json')
        fsync_directory(staging)
    finally:
        part.unlink(missing_ok=True)


def chunk_size(size):
    return min(32 << 20, (size+7)//8)


def shard_parts(cache, name, size):
    # Bound assembly scratch to one chunk. Stable offsets let a retry change
    # --jobs, and a legacy single-stream .part remains a valid prefix.
    width = chunk_size(size)
    for start in range(0, size, width):
        suffix = f'.{start}' if start else ''
        yield start, min(start+width, size), cache/(name+suffix+'.part')


def download_range(route, part, base, end, size, cancelled=None):
    url, args, env = route
    if cancelled is None:
        cancelled = threading.Event()
    # Append only the missing suffix. Roll back HTTP errors and ignored or
    # misdirected ranges. Keep a short but correctly addressed 206 on EOF.
    with part.open('ab') as dst:
        for delay in (0, .1, .2):
            if cancelled.wait(delay):
                return False
            offset = dst.tell()
            first = base+offset
            if first == end:
                return True
            # curl also checks intermediate redirect bodies against this limit.
            result = subprocess.run([
                'curl', '-q', '-fsSL', '--proto', CURL_PROTOCOLS, *args,
                '--connect-timeout', '20', '--speed-limit', '1024', '--speed-time', '60',
                '--max-filesize', str(max(end-first, 65536)), '--range', f'{first}-{end-1}',
                '--write-out', r'%{stderr}\n%{http_code} %header{content-range}', url],
                env=env, stdout=dst, stderr=subprocess.PIPE)
            status = result.stderr.decode(errors='replace').split('\n')[-1].strip().lower()
            pos = dst.tell()
            valid_range = status == f'206 bytes {first}-{end-1}/{size}'
            if valid_range and pos == end-base and not result.returncode:
                return True
            if not (valid_range and offset < pos < end-base):
                dst.seek(offset)
                dst.truncate()
            elif not result.returncode:
                continue
            if (status.partition(' ')[0] not in ('429', '503') and
                    result.returncode not in TRANSIENT_CURL_ERRORS):
                return False
    return False


def download_ranges(path, parts, size, route, jobs):
    prefix = path.stat().st_size if path.exists() else 0
    failed = threading.Event()

    def fetch(chunk):
        start, end, part = chunk
        if failed.is_set() or end <= prefix:
            return
        if start < prefix:
            # An interrupted assembly may already have this whole suffix.
            if part != path and part.exists() and part.stat().st_size == end-start:
                return
            start, part = 0, path
        if not download_range(route, part, start, end, size, failed):
            failed.set()

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(fetch, parts))
    if failed.is_set():
        return False
    # Assemble in order and free each suffix immediately. An interruption
    # here leaves an ordinary contiguous prefix and any unconsumed chunks.
    with path.open('ab', buffering=0) as dst:
        for start, end, part in parts[1:]:
            if dst.tell() < end:
                require(dst.tell() >= start, 'noncontiguous shard prefix')
                with part.open('rb') as src:
                    src.seek(dst.tell()-start)
                    shutil.copyfileobj(src, dst, 1 << 20)
                require(dst.tell() == end, 'truncated range during assembly')
            part.unlink(missing_ok=True)
    return True


def fetch_shard(cache, name, src, proxy=None, jobs=DEFAULT_JOBS):
    require(jobs > 0 and src.size > 0, 'expected positive jobs and shard length')
    parts = list(shard_parts(cache, name, src.size))
    path = parts[0][2]
    for start, end, part in parts:
        require(not part.is_symlink(), 'unexpected shard symlink')
        if part.exists() and part.stat().st_size > (end-start if start else src.size):
            part.unlink()
    for route in routes(name, proxy):
        # If a resumed prefix was corrupt, give this mirror one clean try.
        resumed = any(part.exists() and part.stat().st_size for _, _, part in parts)
        for _ in range(2 if resumed else 1):
            if not download_ranges(path, parts, src.size, route, jobs):
                break
            if path.stat().st_size == src.size and digest(path).hex() == src.sha256:
                with path.open('rb') as f:
                    require(f.read(len(src.header)) == src.header, 'shard header drift')
                return path
            path.unlink()
    raise OSError('both mirrors failed or SHA-256 mismatch for '+name)


@contextmanager
def locked_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(lock)


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_output_space(plan, fds, volume, extra, description):
    # Sparse file lengths alone say nothing about allocated blocks.
    remaining = sum(max(0, file.size - (os.fstat(fds[role]).st_blocks*512 if role in fds else 0))
                    for role, file in plan.files.items())
    needed = remaining + extra
    free = shutil.disk_usage(volume).free
    if free < needed:
        raise OSError(errno.ENOSPC, f'need {needed:,} B for remaining output and {description}, '
                                   f'only {free:,} B free', str(volume))


def check_space(plan, fds, sources, cache):
    # The scratch cache and staging directory are siblings on the output volume.
    # One suffix briefly exists in both files while it is being appended.
    scratch = max((src.size+chunk_size(src.size) for src in sources.values()), default=0)
    # The existing partial is consumed first and then released. Never charge
    # its already allocated blocks twice on a tight-volume retry.
    for name, src in sources.items():
        allocated = 0
        for _, _, partial in shard_parts(cache, name, src.size):
            if partial.exists():
                stat = partial.stat()
                allocated += min(stat.st_size, stat.st_blocks*512)
        if allocated:
            scratch -= min(src.size, allocated)
            break
    check_output_space(plan, fds, cache if cache.exists() else cache.parent, scratch, 'one shard')


def convert_shard(plan, fds, src, path):
    for key, meta in src.tensors.items():
        if key not in plan.spans:
            continue
        data = np.memmap(path, mode='r', dtype='<i8' if key in HASH_KEYS else '<u2',
                         offset=len(src.header)+meta['data_offsets'][0], shape=tuple(meta['shape']))
        write_tensor(plan, fds, key, data)
        del data


def stream_sources(plan, fds, sources, cache, proxy=None, *, completed=(), commit=None, jobs=DEFAULT_JOBS):
    if VISUAL not in plan.files:
        sources = text_shards(sources)
    with locked_directory(cache):
        pending = {k: s for k, s in sources.items() if k not in completed}
        if pending:
            check_space(plan, fds, pending, cache)
        # A crash can fall between the durable checkpoint and unlink.
        for name in completed:
            (cache/(name+'.part')).unlink(missing_ok=True)
        # Resume an interrupted shard first, so there is never a second BF16 file.
        order = sorted(pending, key=lambda f: not any(p.exists() for _, _, p in
                                                        shard_parts(cache, f, pending[f].size)))
        for i, name in enumerate(order, len(completed)+1):
            src = sources[name]
            print(f'[{i}/{len(sources)}] {name}', flush=True)
            path = fetch_shard(cache, name, src, proxy, jobs)
            convert_shard(plan, fds, src, path)
            # Retain a verified shard on any conversion or checkpoint error.
            if commit:
                commit(name)
            path.unlink()


def synthetic(plan, fds):
    """Materialize all routed pages. Use valid nonzero, key-dependent code words."""
    rng = np.random.default_rng(0x514D4F45)

    def groups(codec, n):
        if codec == BF16:
            return rng.integers(0x3d00, 0x3f80, size=n, dtype='<u2').tobytes()
        a = rng.integers(0, 256, (n, UNITS[codec][1]), dtype=np.uint8)
        # Center the synthetic weights. Repeated, biased rows collapse the
        # router and head to tied logits in an end-to-end benchmark.
        bits = {Q2: 2, Q3: 3, Q4: 4, Q6: 6, Q8: 8}[codec]
        scale = 1/(16 << bits)
        bias = -scale*((1 << bits)-1)/2
        a[:, :4] = np.frombuffer(struct.pack('<ee', scale, bias), 'u1')
        return a.tobytes()

    for key, span in plan.spans.items():
        if span.role != CORE:
            continue
        if span.codec == I64:
            raw = np.array(hash_parameters(REAL)[key[len(PLE):]], dtype='<i8')
            write_tensor(plan, fds, key, raw)
            continue
        unit = UNITS[span.codec][1]
        if key.endswith('.mlp.gate.weight'):
            # Independent signed BF16 rows with modest rank-dependent variance.
            # The warm prior pins the same low ranks across layers.
            ranks = np.arange(1, REAL.experts+1)[:, None]
            router = rng.standard_normal(plan.shapes[key]) * (.05 / ranks**.15)
            write_at(fds[CORE], span.offset, (router.astype('<f4').view('<u4') >> 16).astype('<u2').tobytes())
            continue
        for i in range(0, span.length, unit*262144):
            n = min(262144, (span.length-i)//unit)
            write_at(fds[CORE], span.offset+i, groups(span.codec, n))

    routed = plan.files[ROUTED]
    unit = UNITS[routed.codec][1]
    # Distinct contents even at the far end of every slot for GPU reuse tests.
    block = bytearray(groups(routed.codec, routed.stride//unit))
    for key in range(routed.records):
        struct.pack_into('<I', block, 4, key)
        struct.pack_into('<I', block, routed.stride-4, key*7919)
        write_at(fds[ROUTED], routed.start+key*routed.stride, block)

    table = plan.files[TABLE]
    tile = ple_rows(rng.standard_normal((16384, 128)), table.codec)
    for i in range(0, plan.reachable, 16384):
        n = min(16384, plan.reachable-i)
        write_at(fds[TABLE], PAGE+i*table.stride, tile[:n*table.stride])
    tail = np.zeros((table.records-plan.reachable, 128))
    write_at(fds[TABLE], PAGE+plan.reachable*table.stride, ple_rows(tail, table.codec))


def publish(tmp, out):
    fsync_directory(tmp)
    exchange_generation(tmp, out)
    fsync_directory(out.parent)
    if tmp.parent != out.parent:
        fsync_directory(tmp.parent)


def exchange_generation(tmp, out):
    require(not out.is_symlink(), 'refusing to replace symlink '+str(out))
    if not out.exists() or not any(out.iterdir()):
        os.replace(tmp, out)
        return
    names = {p.name for p in out.iterdir()}
    required = set(NAMES.values())
    optional = {'tokenizer.json', VISUAL_NAME}
    if required <= names and not (out/NAMES[CORE]).is_symlink() and (out/NAMES[CORE]).is_file():
        with (out/NAMES[CORE]).open('rb') as src:
            previous = src.read(128)[112:128]
        if len(previous) == 16:
            optional.add(f'hot-{str(uuid.UUID(bytes=previous)).upper()}.tsv')
    require(required <= names <= required | optional
            and all(p.is_file() and not p.is_symlink() for p in out.iterdir()),
            'refusing to replace unrelated files in '+str(out))
    # Atomically exchange complete generations, including readers holding old FDs.
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == 'darwin':
        status = libc.renamex_np(os.fsencode(tmp), os.fsencode(out), 2)  # RENAME_SWAP
    else:
        status = libc.renameat2(-100, os.fsencode(tmp), -100, os.fsencode(out), 2)
    if status:
        raise OSError(ctypes.get_errno(), 'atomic directory exchange failed')


def seal_file(fd, path, size, uncached=False):
    os.fsync(fd)
    sha = digest(path, zero_field=True, uncached=uncached)
    write_at(fd, 216, sha)
    os.fsync(fd)
    require(os.pread(fd, 32, 216) == sha == digest(path, True, uncached)
            and path.stat().st_size == size, 'installation checksum')
    return sha.hex()


def match_core(path, generation, config_sha, index_sha):
    if path.is_dir():
        path = path/NAMES[CORE]
    with path.open('rb') as src:
        header = src.read(PREFIX.size)
    require(len(header) == PREFIX.size and
            struct.unpack_from('<8sHH', header) == (b'Q4MOE\0\0\0', 1, CORE),
            '--match-core requires a Q4MOE v1 Core file')
    current = uuid.UUID(bytes=header[112:128])
    require(current.int, '--match-core generation UUID cannot be nil')
    require(generation is None or generation == current, '--uuid and --match-core generation UUID mismatch')
    require(header[152:184] == config_sha and header[184:216] == index_sha,
            '--match-core config or index SHA-256 mismatch')
    return current


def export_visual(plan, out, config_sha, index_sha, writer, generation=None, *, source=None):
    """Install one sidecar atomically, preserving any other files in its directory."""
    path = out if out.name.endswith('.q4moe') else out/VISUAL_NAME
    require(not path.is_symlink(), 'refusing to replace symlink '+str(path))
    path = path.resolve()
    if source is not None:
        require(not contains_directory(source.resolve(), path),
                'output must be separate from the local checkpoint: '+str(path))
    generation = generation or uuid.uuid4()
    require(generation.int != 0, 'generation UUID cannot be nil')
    path.parent.mkdir(parents=True, exist_ok=True)
    file = plan.files[VISUAL]
    check_output_space(plan, {}, path.parent, 0, 'visual encoder')
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix='.'+path.name+'-', delete=False)
    part = Path(tmp.name)
    try:
        with tmp:
            fd = tmp.fileno()
            os.ftruncate(fd, file.size)
            write_at(fd, 0, file.header(plan.config, generation, config_sha, index_sha))
            writer({VISUAL: fd})
            checksum = seal_file(fd, part, file.size)
        os.replace(part, path)
        fsync_directory(path.parent)
        print(f'PASS {path.name} {file.size:,} B  {checksum}', flush=True)
    finally:
        part.unlink(missing_ok=True)


def export(plan, out, mode, config_sha, index_sha, writer, generation=None, *,
           staging=None, before_publish=None):
    out.parent.mkdir(parents=True, exist_ok=True)
    generation = generation or uuid.uuid4()
    require(generation.int != 0, 'generation UUID cannot be nil')
    tmp = staging or Path(tempfile.mkdtemp(dir=out.parent, prefix='.'+out.name+'-'))
    if staging:
        tmp.mkdir(mode=0o700, exist_ok=True)
        require(not tmp.is_symlink(), 'refusing staging symlink '+str(tmp))
        # A hard stop during the final tokenizer copy can leave a temporary
        # file behind. Remove it under the conversion lock before resuming.
        for part in tmp.glob(TOKENIZER_TEMP_PREFIX+'*'):
            part.unlink()
        require({p.name for p in tmp.iterdir()} <= set(NAMES.values()) | {'tokenizer.json'},
                'unexpected staging contents')
    fds = {}
    published = False
    try:
        for role, file in plan.files.items():
            path = tmp/PACK_NAMES[role]
            header = file.header(plan.config, generation, config_sha, index_sha)
            resume = staging and path.exists()
            if resume:
                require(path.lstat().st_nlink == 1, 'refusing hard-linked staged output '+str(path))
            flags = os.O_NOFOLLOW | os.O_RDWR
            fd = os.open(path, flags if resume else flags | os.O_CREAT | os.O_EXCL, 0o600)
            fds[role] = fd
            if resume:
                previous = os.pread(fd, len(header), 0)
                require(os.fstat(fd).st_size == file.size and
                        previous[:216]+bytes(32)+previous[248:] == header,
                        'incompatible staged output '+str(path))
            else:
                os.ftruncate(fd, file.size)
                write_at(fd, 0, header)
            if mode == 'synthetic' and sys.platform == 'darwin':
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        if staging:
            fsync_directory(tmp)
        writer(fds)
        digests = {}
        for role, fd in fds.items():
            path = tmp/PACK_NAMES[role]
            digests[path.name] = seal_file(fd, path, plan.files[role].size, mode == 'synthetic')
            print(f'PASS {path.name} {path.stat().st_size:,} B  {digests[path.name]}', flush=True)
        if before_publish:
            before_publish(digests)
        publish(tmp, out)
        published = True
    finally:
        for fd in fds.values():
            os.close(fd)
        if tmp.exists() and (published or not staging):
            shutil.rmtree(tmp)


def shard_output_digest(plan, fds, src):
    """Hash just the encoded spans belonging to one input shard, in source order."""
    sha = hashlib.sha256()
    for key in src.tensors:
        if key.startswith('model.visual.'):
            continue
        span = plan.spans[key]
        for i in range(span.count):
            offset = span.offset+i*span.stride
            for j in range(0, span.length, 4 << 20):
                n = min(4 << 20, span.length-j)
                data = os.pread(fds[span.role], n, offset+j)
                require(len(data) == n, 'truncated staged tensor '+key)
                sha.update(data)
    return sha.hexdigest()


def verify_published(plan, out, generation, digests, *, tokenizer_sha=None):
    verify_text_files(plan.files, out, generation, digests, tokenizer_sha)


def verify_text_files(files, out, generation, digests, tokenizer_sha):
    require(out.is_dir() and not out.is_symlink() and set(digests) == set(NAMES.values()),
            'missing published output or final checksums')
    for role, file in files.items():
        path = out/NAMES[role]
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == file.size,
                'missing or incomplete published output '+str(path))
        with path.open('rb') as src:
            prefix = src.read(PREFIX.size)
        require(prefix[112:128] == generation.bytes and
                prefix[216:248].hex() == digests[path.name] == digest(path, zero_field=True).hex(),
                'published output checksum mismatch for '+path.name)
    if tokenizer_sha is not None:
        tokenizer = out/'tokenizer.json'
        require(tokenizer.is_file() and not tokenizer.is_symlink() and
                digest(tokenizer).hex() == tokenizer_sha, 'published tokenizer mismatch')


def partial_directory(out):
    return out.parent/('.'+out.name+'.partial')


def export_resumable(plan, out, sources, generation, *, preflight, write_shards, install_tokenizer):
    """Durably record each shard's encoded spans before advancing to the next shard."""
    out.parent.mkdir(parents=True, exist_ok=True)
    work = partial_directory(out)
    manifest = work/'progress.json'
    staging = work/'files'
    # Include every layout byte and source digest. A retry may change the
    # transport, but must never mix checkpoint revisions or encoding plans.
    layout = hashlib.sha256()
    if plan.hc_up_sim != 'none':
        layout.update(b'hc-up-sim-v1:' + plan.hc_up_sim.encode())
    if plan.refine:
        layout.update(b'ls-q34-3-q2-2')
        if plan.hessian_digest is not None:
            layout.update(plan.hessian_digest)
        for key, weights in sorted(plan.act_scales.items()):
            layout.update(key.encode()+weights.tobytes())
    for file in plan.files.values():
        layout.update(file.header(plan.config, uuid.UUID(int=0), CONFIG_SHA, INDEX_SHA))
    for name, src in sorted(sources.items()):
        layout.update(name.encode()+bytes.fromhex(src.sha256))

    with locked_directory(work):
        def save():
            pending = work/'progress.tmp'
            # Never truncate a stale temporary file that could alias a source.
            pending.unlink(missing_ok=True)
            with pending.open('x') as dst:
                json.dump(state, dst, sort_keys=True)
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(pending, manifest)
            fsync_directory(work)

        if manifest.exists():
            state = json.loads(manifest.read_bytes())
            require(state['layout'] == layout.hexdigest() and state['done'].keys() <= sources.keys(),
                    'staged conversion uses a different layout or source manifest')
            saved = uuid.UUID(state['generation'])
            require(generation is None or generation == saved, 'staged generation UUID mismatch')
            generation = saved
        else:
            require(not staging.exists(), 'staging area has no progress manifest')
            preflight()
            generation = generation or uuid.uuid4()
            state = dict(layout=layout.hexdigest(), generation=str(generation), done={})
            save()

        def convert(fds):
            done = state['done']
            for name, expected in done.items():
                require(shard_output_digest(plan, fds, sources[name]) == expected,
                        'staged output checksum mismatch for '+name)

            def commit(name):
                for fd in fds.values():
                    os.fsync(fd)
                done[name] = shard_output_digest(plan, fds, sources[name])
                save()

            write_shards(fds, done, commit)

        def record_final(digests):
            if install_tokenizer:
                install_tokenizer(staging)
            state['final'] = digests
            save()

        # Publication moves the staged directory before progress.json is removed.
        if not staging.exists() and ('final' in state or state['done']):
            require(state['done'].keys() == sources.keys(), 'missing staged output for incomplete conversion')
            verify_published(plan, out, generation, state.get('final', {}))
            if install_tokenizer:
                tokenizer = out/'tokenizer.json'
                require(tokenizer.is_file() and not tokenizer.is_symlink() and
                        digest(tokenizer).hex() == TOKENIZER_SHA, 'published tokenizer mismatch')
        else:
            export(plan, out, 'checkpoint', CONFIG_SHA, INDEX_SHA, convert, generation,
                   staging=staging, before_publish=record_final)
        manifest.unlink()
        work.rmdir()


def export_hf(plan, out, sources, cache, proxy=None, generation=None, *, jobs=DEFAULT_JOBS):
    sources = text_shards(sources)

    def write_shards(fds, done, commit):
        stream_sources(plan, fds, sources, cache, proxy, completed=done, commit=commit, jobs=jobs)

    def install_tokenizer(staging):
        fetch_tokenizer(staging, proxy)

    export_resumable(plan, out, sources, generation, preflight=lambda: check_space(plan, {}, sources, cache),
                     write_shards=write_shards, install_tokenizer=install_tokenizer if plan.config == REAL else None)


def contains_directory(parent, path):
    # Compare existing directory identities even on case-insensitive volumes.
    return parent.is_dir() and any(p.is_dir() and p.samefile(parent) for p in (path, *path.parents))


def convert_local(plan, fds, sources, local_dir, completed=(), commit=None):
    for i, (name, src) in enumerate(sources.items(), 1):
        if name in completed:
            continue
        path = local_dir/name
        print(f'[{i}/{len(sources)}] {name}', flush=True)
        require(digest(path).hex() == src.sha256, 'shard SHA-256 mismatch: '+name)
        convert_shard(plan, fds, src, path)
        if commit:
            commit(name)


def check_clone_inputs(base):
    require(base.is_dir(), 'missing clone base')
    for name in (*NAMES.values(), 'tokenizer.json'):
        path = base/name
        require(path.is_file() and not path.is_symlink(), 'missing or unsafe clone input '+str(path))


def clone_profile(base, c):
    """Infer unchanged core and table codecs from the base, including mixed v2 cores."""
    check_clone_inputs(base)
    size = (base/NAMES[CORE]).stat().st_size
    with (base/NAMES[TABLE]).open('rb') as f:
        table = PREFIX.unpack(f.read(PREFIX.size))[12]
    require(table in (PLE_Q4, PLE_I8), 'invalid clone base PLE codec')
    for core in (*MIXED_CORES, Q2, Q3, Q4):
        if Plan(c, core, Q2, table).files[CORE].size == size:
            return core, table
    raise ValueError('unrecognized clone base core layout')


def apfs_clone(src, dst):
    # cp -c falls back to a physical copy if clonefile fails. Check the APFS
    # clone IDs immediately, before any CoW changes to the destination.
    require(sys.platform == 'darwin' and src.stat().st_dev == dst.parent.stat().st_dev,
            'APFS cloning requires the same macOS volume')
    libc = ctypes.CDLL(None, use_errno=True)

    def clone_id(path):
        # struct attrlist, ATTR_CMNEXT_CLONEID, FSOPT_ATTR_CMN_EXTENDED
        attrs = struct.pack('<HH5I', 5, 0, 0, 0, 0, 0, 0x100)
        result = ctypes.create_string_buffer(12)
        if libc.getattrlist(os.fsencode(path), attrs, result, len(result), 0x20):
            raise OSError(ctypes.get_errno(), 'cannot check APFS clone ID', str(path))
        length, number = struct.unpack('<IQ', result.raw)
        require(length == 12 and number, 'APFS clone ID unavailable for '+str(path))
        return number

    clone_id(src)
    subprocess.run(['/bin/cp', '-c', src, dst], check=True)
    require(dst.is_file() and not dst.is_symlink() and not src.samefile(dst)
            and clone_id(src) == clone_id(dst), 'APFS clone failed for '+str(src))


@dataclass(frozen=True)
class TextHeader:
    config: Config
    generation: uuid.UUID
    config_sha: bytes
    index_sha: bytes
    file_sha: bytes
    file: File

    @property
    def identity(self):
        return self.config, self.generation, self.config_sha, self.index_sha


def read_text_header(path, role):
    """Check the v1 prefix and directory geometry without scanning payloads."""
    with path.open('rb') as src:
        prefix = src.read(PREFIX.size)
        require(len(prefix) == PREFIX.size, 'truncated Q4MOE header '+str(path))
        fields = PREFIX.unpack(prefix)
        c = {MINI.hidden: MINI, REAL.hidden: REAL}.get(fields[15])
        require(c is not None, 'unknown Q4MOE dimensions')
        generation = uuid.UUID(bytes=fields[23])
        config_sha, index_sha, file_sha = fields[26:29]
        require(generation.int and any(file_sha) and
                (c == MINI or (config_sha, index_sha) == (CONFIG_SHA, INDEX_SHA)),
                'invalid generation, checksum or checkpoint '+str(path))
        count, entry_size, codec, stride, records = fields[10:15]
        expected = {CORE: (131 if c == MINI else 923, ENTRY.size),
                    ROUTED: ((c.layers+1)*c.experts, RANK.size), TABLE: (0, 0)}
        require((count, entry_size) == expected[role], 'invalid directory geometry '+str(path))
        directory = src.read(count*entry_size)
        file = File(role, directory, entry_size, codec, stride, records, fields[8])
        # Rebuilding the prefix also checks the pinned revision, role and dimensions.
        actual = prefix[:216]+bytes(32)+prefix[248:]+directory+src.read(file.start-PREFIX.size-len(directory))
        require(file.size == os.fstat(src.fileno()).st_size and
                actual == file.header(c, generation, config_sha, index_sha),
                'incompatible Q4MOE header '+str(path))
    return TextHeader(c, generation, config_sha, index_sha, file_sha, file)


def core_directory(header):
    """Validate all names, shapes, offsets and row strides before using any span."""
    shapes = schema(header.config)
    names = {k for k in shapes if '.mlp.experts.' not in k and '.ngram_embedding.' not in k}
    codecs = {row[0].rstrip(b'\0').decode('ascii'): row[8]
              for row in ENTRY.iter_unpack(header.file.directory)}
    require(codecs.keys() == names and all(v in UNITS for v in codecs.values()),
            'invalid core directory')
    file, spans = indexed_file(CORE, shapes, codecs, header.config == MINI)
    require(file == header.file, 'invalid core tensor layout')
    return spans


def copy_hot_table(base, tmp, old, generation):
    hot = base/f'hot-{str(old).upper()}.tsv'
    if hot.exists() or hot.is_symlink():
        require(hot.is_file() and not hot.is_symlink(), 'invalid hot table')
        shutil.copyfile(hot, tmp/f'hot-{str(generation).upper()}.tsv')


def patch_hc_up(fd, spans, c, mode):
    """Measure the actual stored BF16 round trip, including its final rounding."""
    count = elements = 0
    max_err = squared_err = power = 0.
    for name, span in spans.items():
        if not name.endswith(HC_UP) or span.codec != BF16:
            continue
        data = os.pread(fd, span.length, span.offset)
        require(len(data) == span.length, 'truncated HC_up '+name)
        values = np.frombuffer(data, '<u2').reshape(c.wide, c.rank)
        encoded, _ = sim_quantize_hc_up_bf16(values, mode)
        write_at(fd, span.offset, encoded)
        x = widen_bf16(values).astype('<f8')
        diff = x-widen_bf16(np.frombuffer(encoded, '<u2').reshape(values.shape))
        count += 1
        elements += x.size
        max_err = max(max_err, float(np.abs(diff).max()))
        squared_err += float(np.square(diff).sum())
        power += float(np.square(x).sum())
    require(count, 'no BF16 HC_up tensors in clone base')
    snr = 10*math.log10(power/squared_err) if squared_err else math.inf
    return count, max_err, math.sqrt(squared_err/elements), snr


def export_core_clone(base, out, *, hc_up_sim='none', generation=None):
    """Repack a text generation by CoW, without the original HF checkpoint."""
    require(hc_up_sim == 'none' or hc_up_sim in HC_UP_LIMITS, 'invalid HC_up simulation')
    check_clone_inputs(base)
    require(not out.is_symlink(), 'refusing output symlink')
    base, out = base.resolve(), out.resolve()
    require(not contains_directory(base, out) and not contains_directory(out, base),
            'output must not overlap clone base')
    headers = {role: read_text_header(base/name, role) for role, name in NAMES.items()}
    core = headers[CORE]
    require(all(h.identity == core.identity for h in headers.values()), 'mixed clone base generations')
    spans = core_directory(core)
    files = {role: h.file for role, h in headers.items()}
    old = core.generation
    generation = generation or uuid.uuid4()
    require(generation.int and generation != old, 'clone requires a fresh nonzero UUID')
    out.parent.mkdir(parents=True, exist_ok=True)
    needed = files[CORE].size + (512 << 20)
    if shutil.disk_usage(out.parent).free < needed:
        raise OSError(errno.ENOSPC, f'need {needed:,} B for core output and safety margin', str(out))
    tokenizer_sha = digest(base/'tokenizer.json').hex() if core.config == MINI else TOKENIZER_SHA
    digests = {NAMES[role]: h.file_sha.hex() for role, h in headers.items()}
    stats = (0, 0., 0., math.inf)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.'+out.name+'-') as staging:
        tmp = Path(staging)
        for name in (*NAMES.values(), 'tokenizer.json'):
            apfs_clone(base/name, tmp/name)
        # Check the actual clones before resealing, so a damaged payload cannot
        # acquire a fresh, apparently valid checksum.
        verify_text_files(files, tmp, old, digests, tokenizer_sha)
        for role, name in NAMES.items():
            path = tmp/name
            path.chmod(0o600)
            with path.open('r+b', buffering=0) as f:
                fd = f.fileno()
                if role == CORE and hc_up_sim != 'none':
                    stats = patch_hc_up(fd, spans, core.config, hc_up_sim)
                write_at(fd, 112, generation.bytes)
                sha = digest(path, zero_field=True)
                write_at(fd, 216, sha)
                os.fsync(fd)
                digests[name] = sha.hex()
            require(read_text_header(path, role).identity ==
                    (core.config, generation, core.config_sha, core.index_sha),
                    'unexpected cloned header '+name)
        copy_hot_table(base, tmp, old, generation)
        verify_text_files(files, tmp, generation, digests, tokenizer_sha)
        publish(tmp, out)
    count, maximum, rmse, snr = stats
    print(f'PASS core-only HC_up={hc_up_sim} modified={count} max_abs_err={maximum:.9g} '
          f'RMSE={rmse:.9g} SNR={snr:.6g} dB generation {generation} in {out}', flush=True)


def export_routed(plan, out, base, source, config_sha, index_sha, writer, generation=None):
    """Clone immutable payloads and atomically install a new three-file generation."""
    require(not out.is_symlink(), 'refusing output symlink')
    out = out.resolve()
    for directory in (base.resolve(), source.resolve()):
        require(not contains_directory(directory, out) and not contains_directory(out, directory),
                'output must not overlap clone base or source '+str(directory))
    require(plan.files[ROUTED].codec == Q2 and set(plan.files) == set(NAMES), 'expected Q2_5 text pack')
    old = match_core(base, None, config_sha, index_sha)
    generation = generation or uuid.uuid4()
    require(generation.int and generation != old, 'clone requires a fresh nonzero UUID')
    tokenizer = base/'tokenizer.json'
    tokenizer_sha = TOKENIZER_SHA
    if plan.config == MINI:
        require(isinstance(json.loads(tokenizer.read_bytes()), dict), 'invalid Mini tokenizer')
        tokenizer_sha = digest(tokenizer).hex()
    digests = {}
    for role, file in plan.files.items():
        path = base/NAMES[role]
        with path.open('rb') as f:
            header = f.read(file.start)
        require(header[:216]+bytes(32)+header[248:] == file.header(plan.config, old, config_sha, index_sha),
                'incompatible clone base '+str(path))
        digests[path.name] = header[216:248].hex()
    verify_published(plan, base, old, digests, tokenizer_sha=tokenizer_sha)

    out.parent.mkdir(parents=True, exist_ok=True)
    routed = plan.files[ROUTED]
    needed = routed.size + (512 << 20)
    if shutil.disk_usage(out.parent).free < needed:
        raise OSError(errno.ENOSPC, f'need {needed:,} B for routed output and safety margin', str(out))
    tmp = Path(tempfile.mkdtemp(dir=out.parent, prefix='.'+out.name+'-'))
    token = Q2_BUILD_DIR.set(tmp)
    try:
        for name in (NAMES[CORE], NAMES[TABLE], 'tokenizer.json'):
            apfs_clone(base/name, tmp/name)
        for role in (CORE, TABLE):
            path = tmp/NAMES[role]
            # Only the generation and the self-excluding fileSha on page 0 change.
            path.chmod(0o600)
            with path.open('r+b', buffering=0) as f:
                write_at(f.fileno(), 112, generation.bytes)
                sha = digest(path, zero_field=True)
                write_at(f.fileno(), 216, sha)
                os.fsync(f.fileno())
            digests[path.name] = sha.hex()
        copy_hot_table(base, tmp, old, generation)
        path = tmp/NAMES[ROUTED]
        with path.open('x+b', buffering=0) as f:
            f.truncate(routed.size)
            write_at(f.fileno(), 0, routed.header(plan.config, generation, config_sha, index_sha))
            writer({ROUTED: f.fileno()})
            digests[path.name] = seal_file(f.fileno(), path, routed.size)
        verify_published(plan, tmp, generation, digests, tokenizer_sha=tokenizer_sha)
        publish(tmp, out)
        print(f'PASS routed-only generation {generation} in {out}', flush=True)
    finally:
        Q2_BUILD_DIR.reset(token)
        if tmp.exists():
            shutil.rmtree(tmp)


def export_local(plan, out, local_dir, generation=None, *, clone_base=None):
    if clone_base is not None:
        sources = checkpoint(plan, local_dir, routed_only=True)
        export_routed(plan, out, clone_base, local_dir, CONFIG_SHA, INDEX_SHA,
                      lambda fds: convert_local(plan, fds, sources, local_dir), generation)
        return
    sources = checkpoint(plan, local_dir)
    tokenizer = local_dir/'tokenizer-compat/tokenizer.json'
    if not tokenizer.exists():
        tokenizer = local_dir/'tokenizer.json'
    require(tokenizer.is_file() and digest(tokenizer).hex() == TOKENIZER_SHA,
            'missing local tokenizer.json or tokenizer SHA-256 mismatch')

    # Resolve before mkdir so even a path with symlinked parents or ".." cannot
    # create intermediate directories or lock the checkpoint itself.
    require(not out.is_symlink(), 'refusing to replace symlink '+str(out))
    out = out.resolve()
    local_dir = local_dir.resolve()
    for path in (out, partial_directory(out)):
        require(not contains_directory(local_dir, path) and not contains_directory(path, local_dir),
                'output and staging must be separate from the local checkpoint: '+str(path))

    def space(fds):
        check_output_space(plan, fds, out.parent, tokenizer.stat().st_size, 'tokenizer')

    def write_shards(fds, done, commit):
        space(fds)
        convert_local(plan, fds, sources, local_dir, done, commit)

    # Even a TMPDIR inside the checkpoint must not receive compiler temporaries.
    token = Q2_BUILD_DIR.set(out.parent)
    try:
        export_resumable(plan, out, sources, generation, preflight=lambda: space({}),
                         write_shards=write_shards, install_tokenizer=lambda dst: copy_local_tokenizer(tokenizer, dst))
    finally:
        Q2_BUILD_DIR.reset(token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--from-parity-vectors', type=Path)
    modes.add_argument('--synthetic-full-35b', action='store_true')
    modes.add_argument('--from-hf', choices=[HF])
    modes.add_argument('--from-local', type=Path, metavar='DIR',
                       help='convert a complete local BF16 checkpoint directory read-only')
    modes.add_argument('--core-only', action='store_true',
                       help='clone a text pack and patch only BF16 HC up matrices (requires APFS)')
    modes.add_argument('--dry-run-plan', action='store_true')
    modes.add_argument('--probe-only', action='store_true', help='two bounded 2 MB ranges, no conversion')
    modes.add_argument('--tokenizer-only', action='store_true')
    parser.add_argument('--mirror-first', action='store_true', help='probe direct ModelScope and proxied HF')
    parser.add_argument('--streaming-shards', action='store_true')
    parser.add_argument('--jobs', type=int,
                        help='parallel HTTP Range connections per shard (default 8)')
    parser.add_argument('--proxy', help='override HTTPS_PROXY/HTTP_PROXY, use an empty string for direct access')
    parser.add_argument('--uuid', type=uuid.UUID, help='fixed nonzero generation UUID for reproducible fixtures')
    parser.add_argument('--visual-only', action='store_true',
                        help='plan or write only the optional visual encoder sidecar')
    parser.add_argument('--match-core', type=Path, metavar='PATH',
                        help='inherit the generation UUID from a matching resident_core.q4moe or its directory')
    parser.add_argument('--visual-codec', type=str.lower, choices=['bf16', 'q4_25'],
                        help='visual projection codec (default Q4_25 for v1, BF16 for Mini)')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--expert-layers', type=int, help='synthetic backbone subset, plus MTP')
    parser.add_argument('--codec', '--routed-codec', type=str.lower, choices=CODECS,
                        help='routed codec (Mini also uses it for core), default FP32 Mini / Q2_5 full')
    parser.add_argument('--core-codec', type=str.lower, choices=CORE_MODES,
                        help='projection codec, default Q3_5 for full models. q4_down_bf16_up keeps '
                             'the HC up matrices in BF16 and uses mixed_q4 elsewhere. '
                             'q8_sens_q6_bulk defaults to Q4_25 routed and refined PLE_Q4. '
                             'Use pack_gptaq.py for sequential calibration.')
    parser.add_argument('--ple-codec', type=str.lower, choices=['i8', 'q4', 'ple_i8', 'ple_q4'])
    parser.add_argument('--hc-up-sim', choices=['none', *HC_UP_LIMITS], default='none',
                        help='simulate symmetric HC up quantization while retaining BF16 storage')
    parser.add_argument('--quant-mode', choices=['minmax', 'ls'],
                        help='default ls for mixed core profiles, legacy minmax and Q2 clip search otherwise')
    parser.add_argument('--act-scales', type=Path, metavar='NPZ',
                        help='LS Q2 column weights (cols,) or (E, cols) keyed by full expert stack name.')
    parser.add_argument('--act-hessians', type=Path, metavar='PATH',
                        help='NPZ with STACK.H and STACK.perm/STACK.U or STACK.damp, or manifest directory')
    parser.add_argument('--routed-only', action='store_true', help='rebuild only routed Q2_5, using APFS clones')
    parser.add_argument('--clone-base', type=Path, metavar='DIR', help='base text pack for --routed-only or --core-only')
    args = parser.parse_args()
    if args.uuid is not None and not args.uuid.int:
        parser.error('--uuid must be nonzero')
    if args.core_only:
        if not args.clone_base or not args.out:
            parser.error('--core-only requires --clone-base DIR and --out DIR')
        if (args.routed_only or args.visual_only or args.match_core or args.visual_codec or
                args.streaming_shards or args.mirror_first or args.proxy is not None or
                args.jobs is not None or args.expert_layers is not None or args.codec or
                args.core_codec or args.ple_codec or args.quant_mode or args.act_scales or args.act_hessians):
            parser.error('--core-only accepts only --clone-base, --out, --hc-up-sim and --uuid')
        export_core_clone(args.clone_base, args.out, hc_up_sim=args.hc_up_sim, generation=args.uuid)
        return
    if args.hc_up_sim != 'none' and (args.routed_only or args.visual_only or args.synthetic_full_35b or
                                     args.tokenizer_only or args.probe_only):
        parser.error('--hc-up-sim requires a text conversion, --core-only or --dry-run-plan')
    if args.jobs is None:
        args.jobs = DEFAULT_JOBS
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.visual_only and not (args.from_local or args.from_hf or args.from_parity_vectors or args.dry_run_plan):
        parser.error('--visual-only requires --from-local, --from-hf, --from-parity-vectors or --dry-run-plan')
    if args.match_core and not args.visual_only:
        parser.error('--match-core requires --visual-only')
    if args.visual_codec and not (args.visual_only or args.from_parity_vectors):
        parser.error('--visual-codec requires --visual-only or --from-parity-vectors')
    if args.routed_only != bool(args.clone_base) or (args.routed_only and
            (args.visual_only or not (args.from_local or args.from_parity_vectors))):
        parser.error('--routed-only and --clone-base require each other and a local text or Mini source')
    if args.routed_only:
        if args.codec and args.codec != 'q2_5':
            parser.error('--routed-only requires q2_5')
        args.codec = 'q2_5'
        args.quant_mode = args.quant_mode or 'ls'
    calibrated = args.act_scales or args.act_hessians
    if args.core_codec == Q8_SENS_Q6_BULK:
        args.ple_codec = args.ple_codec or 'q4'
        if not calibrated:
            args.codec = args.codec or 'q4_25'
    args.ple_codec = args.ple_codec or 'i8'
    if calibrated and (args.visual_only or args.synthetic_full_35b or args.tokenizer_only or args.probe_only):
        parser.error('--act-scales/--act-hessians require a text checkpoint, parity vectors or a dry run')
    if args.from_local is not None and (args.streaming_shards or args.mirror_first or
                                        args.proxy is not None or args.expert_layers is not None):
        parser.error('--from-local is incompatible with --streaming-shards, --mirror-first, '
                     '--proxy and --expert-layers')
    if args.expert_layers is not None and not args.synthetic_full_35b:
        parser.error('--expert-layers is for synthetic benchmarks')
    if bool(args.from_hf) != args.streaming_shards:
        parser.error('use --from-hf and --streaming-shards together')
    if args.mirror_first and not (args.dry_run_plan or args.from_hf or args.probe_only):
        parser.error('--mirror-first requires --probe-only, --dry-run-plan or --from-hf')
    if not (args.dry_run_plan or args.probe_only) and args.out is None:
        parser.error('--out is required')
    if args.tokenizer_only:
        fetch_tokenizer(args.out, MirrorOrder('ModelScope', PROXY if args.proxy is None else args.proxy))
        return
    ple = PLE_I8 if args.ple_codec in (None, 'i8', 'ple_i8') else PLE_Q4
    if args.from_parity_vectors:
        if args.core_codec and args.core_codec not in (MIXED_Q4, Q8_SENS_Q6_BULK):
            parser.error('Mini uses --codec for uniform core and routed weights')
        arrays, config_sha, index_sha = mini_source(args.from_parity_vectors)
        visual = VisualPlan(MINI, args.visual_codec)

        def write_visual(fds):
            for key, a in mini_visual_weights().items():
                write_tensor(visual, fds, key, a)

        if args.visual_only:
            if args.match_core:
                args.uuid = match_core(args.match_core, args.uuid, config_sha, index_sha)
            export_visual(visual, args.out, config_sha, index_sha, write_visual, args.uuid,
                          source=args.from_parity_vectors)
            return
        codec = CODECS[args.codec or ('q2_5' if args.core_codec or calibrated else 'fp32')]
        if args.core_codec and codec not in AFFINE:
            parser.error('mixed core requires affine routed weights')
        core = args.core_codec or codec
        if args.clone_base:
            core, ple = clone_profile(args.clone_base, MINI)
        plan = Plan(MINI, core, codec, ple if codec in AFFINE else codec,
                    quant_mode=args.quant_mode, act_scales=args.act_scales, act_hessians=args.act_hessians,
                    hc_up_sim=args.hc_up_sim)
        if args.routed_only:
            def write_routed(fds):
                for key, a in arrays.items():
                    if plan.spans[key].role == ROUTED:
                        write_tensor(plan, fds, key, a)
            export_routed(plan, args.out, args.clone_base, args.from_parity_vectors,
                          config_sha, index_sha, write_routed, args.uuid)
            return
        # Stage all four packs in one atomic generation exchange.
        plan.files.update(visual.files)

        def write_mini(fds):
            for key, a in arrays.items():
                write_tensor(plan, fds, key, a)
            write_visual(fds)

        export(plan, args.out, 'mini', config_sha, index_sha, write_mini, args.uuid)
        print(f'PASS {len(arrays)}/142 Mini weights, {plan.reachable} reachable PLE rows')
        return
    if args.visual_only:
        plan = VisualPlan(REAL, args.visual_codec)
        file = plan.files[VISUAL]
        print(f'{VISUAL_NAME}  {file.records:,} records, header {file.start:,}, total {file.size:,} B')
        if args.match_core:
            args.uuid = match_core(args.match_core, args.uuid, CONFIG_SHA, INDEX_SHA)
        sources = checkpoint(plan, args.from_local)
        if args.mirror_first:
            args.proxy = probe_mirrors(sources, args.proxy)
        if args.dry_run_plan:
            return

        def write_sidecar(fds):
            if args.from_local:
                convert_local(plan, fds, sources, args.from_local)
            else:
                cache = args.out.parent/('.q4moe-'+REV)
                stream_sources(plan, fds, sources, cache, args.proxy, jobs=args.jobs)

        export_visual(plan, args.out, CONFIG_SHA, INDEX_SHA, write_sidecar, args.uuid, source=args.from_local)
        return
    codec = CODECS[args.codec or 'q2_5']
    if codec not in AFFINE:
        parser.error('v1 full experts require an affine codec')
    core = args.core_codec if args.core_codec in MIXED_CORES else CODECS[args.core_codec or 'q3_5']
    if args.clone_base:
        core, ple = clone_profile(args.clone_base, REAL)
    plan = Plan(REAL, core, codec, ple, args.expert_layers,
                quant_mode=args.quant_mode, act_scales=args.act_scales, act_hessians=args.act_hessians,
                hc_up_sim=args.hc_up_sim)
    for role, file in plan.files.items():
        print(f'{NAMES[role]}  {file.records:,} records, header {file.start:,}, '
              f'stride {file.stride:,}, total {file.size:,} B', flush=True)
    if args.synthetic_full_35b:
        export(plan, args.out, 'synthetic', CONFIG_SHA, INDEX_SHA, lambda f: synthetic(plan, f), args.uuid)
        return
    if args.from_local is not None:
        export_local(plan, args.out, args.from_local, args.uuid, clone_base=args.clone_base)
        return
    sources = checkpoint(plan)
    if args.probe_only or args.mirror_first:
        args.proxy = probe_mirrors(sources, args.proxy)
    if args.from_hf:
        cache = args.out.parent/('.q4moe-'+REV)
        export_hf(plan, args.out, sources, cache, args.proxy, args.uuid, jobs=args.jobs)


if __name__ == '__main__':
    main()
