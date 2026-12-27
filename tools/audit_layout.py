#!/usr/bin/env python3
"""Executable byte ledger for docs/01 and docs/02. No weight downloads or NumPy."""
import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import gcd, isclose, isfinite, prod
import struct
from qwen4_schema import REAL, BASE, HASH_NAMES, PLE, schema, table_rows

PAGE, BUDGET, CONTEXT = 16384, 7_200_000_000, 8192
FORMATS = {2: (64, 20, 60), 3: (64, 28, 84), 4: (128, 68, 102)}
MIXED_Q4 = 'mixed_q4'
Q4_DOWN_BF16_UP = 'q4_down_bf16_up'
Q8_SENS_Q6_BULK = 'q8_sens_q6_bulk'
Q6, Q8 = 10, 11
MIXED_CORES = (MIXED_Q4, Q4_DOWN_BF16_UP, Q8_SENS_Q6_BULK)
CORE_MODES = {'q2_5': 2, 'q3_5': 3, 'q4_25': 4, **{mode: mode for mode in MIXED_CORES}}
EXPERTS = 41 * 256
DRAM, SLOW, FAST = 115.2e9, 2.2e9, 3.25e9
SSM = 30*32*128*128*4
PREFIX = struct.Struct('<8sHHIIIQQQQIIIIQ8I16s20sI32s32s32sQ')
ENTRY = struct.Struct('<128sQQ4IHHIII16x')
RANK = struct.Struct('<HHI')
META = 7*PAGE  # six routed directory pages and the PLE header
I64, BF16, OFFSET_NORM = 2, 8, 1
OFFSET_NAMES = {'hc_norm', 'q_norm', 'k_norm', 'q_layernorm', 'k_layernorm',
                'pre_fc_norm_embedding', 'pre_fc_norm_hidden', 'norm_key', 'norm_query', 'norm_conv'}
SCHEMA = schema(REAL)
TILE = 128
BASELINE = 512*1024**2  # placeholder until measured on device
GUARD = 128*1024**2
PLE_MIN, PLE_MAX = 16*4096, 16*PAGE
FIRST_BYTE = 50e-6
FORECAST_CAP, PRECISION, ON_TIME = 39, .8, .75
ETAS = (1., .8)


def align(n, size=PAGE):
    return (n+size-1)//size*size


def fit_q2(values, search=16):
    """Reference v1 clip search, scored after rounding both binary16 parameters."""
    if len(values) != 64 or not all(map(isfinite, values)):
        raise ValueError('Expected 64 finite weights')
    lo, hi = min(values), max(values)
    best = None
    for i in range(search+1):
        for j in range(search+1):
            bias = lo + (hi-lo)*i/64
            scale = max(2**-24, (hi-lo)*(64-i-j)/192) if hi != lo else 1.
            try:
                s, b = struct.unpack('<ee', struct.pack('<ee', scale, bias))
            except OverflowError:
                continue
            codes = [min(3, max(0, round((v-b)/s))) for v in values] if hi != lo else [0]*64
            error = sum((v-(s*q+b))**2 for v, q in zip(values, codes))
            if best is None or error < best[0]:
                best = (error, s, b, codes)
    if best is None:
        raise ValueError('Unrepresentable Q2 group')
    return best


def pack(bits, codes, scale=.25, bias=-1.):
    group, size, _ = FORMATS[bits]
    low = 4 if bits == 4 else 2
    words = [0] * (size//4-1)
    assert len(codes) == group
    for j, code in enumerate(codes):
        assert 0 <= code < (1 << bits)
        words[j*low//32] |= (code % (1 << low)) << (j*low % 32)
        if bits == 3:
            words[4+j//32] |= (code >> 2) << (j%32)
    return struct.pack('<ee' + 'I'*len(words), scale, bias, *words)


def test_packing(bits):
    group, size, pages = FORMATS[bits]
    # Every native code in every slot. The reader uses byte addressing independently.
    for i in range(1 << bits):
        codes = [(i+5*j+j//7) % (1 << bits) for j in range(group)]
        blob = pack(bits, codes)
        assert len(blob) == size and struct.unpack_from('<ee', blob) == (.25, -1.)
        for j, code in enumerate(codes):
            if bits == 4:
                actual = blob[4+j//2] >> (4*(j%2)) & 15
            else:
                actual = blob[4+j//4] >> (2*(j%4)) & 3
                if bits == 3:
                    actual |= ((blob[20+j//8] >> (j%8)) & 1) << 2
            assert code == actual
    matrix = 2048*512//group*size
    assert 3*matrix == PAGE*pages and matrix % PAGE == 0
    assert 4*size % 16 == 0
    assert all(n % group == 0 and n//group*size % 16 == 0 for n in (512, 2048))
    return 3*matrix


def test_ple(bits):
    limit = (1 << (bits-1))-1
    # Include both signs, zero and the quantizer endpoints in each nibble position.
    for offset in range(2*limit+1):
        codes = [(i+offset) % (2*limit+1)-limit for i in range(128)]
        row = struct.pack('<8e', *([.125]*8))
        if bits == 8:
            row += struct.pack('<128b', *codes)
        else:
            row += bytes((lo & 15) | ((hi & 15) << 4)
                         for lo, hi in zip(codes[::2], codes[1::2]))
        for j, expected in enumerate(codes):
            raw = row[16+j*bits//8] >> (j*bits % 8) & ((1 << bits)-1)
            sign_bit = 1 << (bits-1)
            assert (raw ^ sign_bit) - sign_bit == expected
    return len(row)


def norm_flags(name):
    if name.endswith('.linear_attn.norm.weight'):
        return 0
    if name.split('.')[-2] in OFFSET_NAMES:
        return OFFSET_NORM
    assert 'norm' not in name, name  # require an explicit convention for any new norm
    return 0


def is_hc_mix(name):
    return name.endswith(('.input_mix_weight_down.weight', '.input_mix_weight_up.weight'))


def encoding(name, precision, mini=False):
    """Return category, codec ID, group length and group bytes for a core entry."""
    dims = SCHEMA[name]
    if name in {PLE+k for k in HASH_NAMES}:
        return 'I64', I64, 1, 8
    if 'hyper_connection' in name:
        if precision == Q8_SENS_Q6_BULK:
            if name.endswith('.input_mix_weight_down.weight'):
                return 'HC mix', Q8, 64, 68
            return 'HC', BF16, 1, 2
        if (precision in MIXED_CORES and not mini and is_hc_mix(name)
                and (precision == MIXED_Q4 or name.endswith('.input_mix_weight_down.weight'))):
            return 'HC mix', 5, *FORMATS[4][:2]
        return 'HC', BF16, 1, 2
    if len(dims) != 2 or any(x in name for x in ('.mlp.gate.', '.shared_expert_gate.',
                                                '.in_proj_a.', '.in_proj_b.')):
        return 'BF16', BF16, 1, 2
    kind = 'vocab' if name in ('lm_head.weight', BASE+'embed_tokens.weight') else 'matrices'
    if precision == Q8_SENS_Q6_BULK:
        if name == 'lm_head.weight' or name.endswith(('.linear_attn.in_proj_qkv.weight',
                                                     '.linear_attn.in_proj_z.weight')):
            return kind, Q6, 64, 52
        return kind, Q8, 64, 68
    if precision in MIXED_CORES:
        precision = 3 if name == BASE+'embed_tokens.weight' else 4
    group, size, _ = FORMATS[precision]
    return kind, precision+1, group, size


def validate_entry(blob, precision, offset):
    key, start, size, *fields = ENTRY.unpack(blob)
    name = key.split(b'\0')[0].decode('ascii')
    if (name not in SCHEMA or '.experts.' in name or '.ngram_embedding.' in name
            or len(name) >= 128 or key != name.encode().ljust(128, b'\0') or any(blob[176:])):
        raise ValueError('Invalid core entry')
    dims = SCHEMA[name]
    _, codec, group, unit = encoding(name, precision)
    shape = list(dims) + [0]*(4-len(dims))
    row = dims[-1]//group * unit
    if (start != offset or start % 256 or dims[-1] % group or size != prod(dims[:-1])*row
            or fields != [*shape, len(dims), codec, group, row, norm_flags(name)]):
        raise ValueError('Core entry disagrees with schema: ' + name)


def core(precision):
    sizes, totals = {}, Counter()
    names = sorted(n for n in SCHEMA if '.experts.' not in n and '.ngram_embedding.' not in n)
    header = offset = align(PREFIX.size + ENTRY.size*len(names))
    for name in names:
        dims = SCHEMA[name]
        kind, codec, group, unit = encoding(name, precision)
        sizes[name] = size = prod(dims)//group * unit
        totals[kind] += size
        offset = align(offset, 256)
        blob = ENTRY.pack(name.encode(), offset, size, *dims, *([0]*(4-len(dims))),
                          len(dims), codec, group, dims[-1]//group*unit, norm_flags(name))
        validate_entry(blob, precision, offset)
        # Flip the norm convention even on non-norm records. Also reject unknown
        # flags and an FP16 substitution for any baseline BF16 record.
        if precision == 3:
            for byte, mask in [(172, 1), (172, 2)] + ([(162, BF16 ^ 1)] if codec == BF16 else []):
                bad = bytearray(blob)
                bad[byte] ^= mask
                try:
                    validate_entry(bad, precision, offset)
                except ValueError:
                    continue
                raise AssertionError('Accepted bad flags or codec: '+name)
        offset += size
    return sizes, totals, header, align(offset)


def prefill_parts(tile=TILE, context=CONTEXT):
    """FP32 tile buffers. One layer at a time, 64-row solves, packed top-8 assignments."""
    return dict(streams=4*tile*8192*4,
                gdn=tile*32*(8*128 + 3*64 + 4)*4,
                qsa_scores=16*tile*2051*4,
                index=tile*(4*(context//4) + 2051)*4,
                expert_waves=tile*(8*(2*512+2048+3) + 2048 + 256)*4,
                ple_windows=tile*4096)


# One full row of mutable state. Append-only KV and complete pooled keys live elsewhere.
STATE = SSM + 30*8192*4*2 + 9*8192*2 + 2*8 + 11*4*(128+2*64)*2
ARENA = align(STATE)


def working_set(stride, context=CONTEXT, width=3, measured_baseline=BASELINE, tile=TILE):
    assert 1 <= width <= 3 and tile >= 1 and measured_baseline >= 0
    kv = align(11*(context*2048 + (context//4)*256))
    return dict(live=ARENA, checkpoints=(width-1)*ARENA, kv=kv, stage=2*24*stride,
                ple=align(2*3*4096), scratch=32*1024**2,
                prefill_tile_arena=align(sum(prefill_parts(tile, context).values())),
                measured_baseline=align(measured_baseline))


def pool_limit(resident, stride, ws, available=BUDGET, prefill=False):
    """Total footprint envelope, including guard and tile even at decode."""
    headroom = available-resident-META-sum(ws.values())-GUARD
    slots = min(EXPERTS, headroom//stride)
    if prefill:
        slots -= align(ws['prefill_tile_arena'], stride)//stride
    return max(0, slots)


@lru_cache(None)
def inclusion(s):
    # Exactly 8 distinct experts per token. Clip the inclusion marginals at one.
    lo, hi = 0., 256.**s
    for _ in range(100):
        a = (lo+hi)/2
        probs = [min(1., a/i**s) for i in range(1, 257)]
        if sum(probs) < 8:
            lo = a
        else:
            hi = a
    assert abs(sum(probs)-8) < 1e-10
    return tuple(probs)


@dataclass(frozen=True)
class Traffic:
    misses: float
    flash: float
    dram: float
    layers: float  # expected number of layers with at least one miss


@dataclass(frozen=True)
class Estimate:
    demand: Traffic
    replay: Traffic
    checkpoint_writes: int
    rebase: float
    committed: float
    issued: float
    wasted: float
    hidden: float
    exposed_layers: float
    predictor: int
    overlap: tuple
    serial: tuple
    prefetch: tuple


def core_reads(sizes):
    base = sum(n for k, n in sizes.items() if k.startswith(BASE)
               and k != BASE+'embed_tokens.weight' and not k.startswith(PLE))
    draft = sum(n for k, n in sizes.items() if k.startswith('mtp.'))
    # Historical draft rows need only fusion, attention input and KV/index projections.
    prefix = 'mtp.layers.0.self_attn.'
    rebase = sum(n for k, n in sizes.items()
                 if k.startswith(('mtp.pre_fc_', 'mtp.fc_', 'mtp.layers.0.attn_hyper_connection.',
                                  prefix+'k_', prefix+'v_', prefix+'indexer.'))
                 and not k.endswith(('block_inject_weight.weight', 'q_layernorm.weight')))
    return base, draft, rebase


def ceiling(sizes, stride, hot, exponent, width=1, rho=0., accept=.75, *,
            eta=.8, first_byte=FIRST_BYTE, ple_bytes=PLE_MAX, f=FORECAST_CAP,
            p=PRECISION, u=ON_TIME, rollback='checkpoint'):
    """Expected bytes and tok/s at both flash endpoints. hot includes 256 draft slots."""
    assert 256 <= hot <= EXPERTS and 1 <= width <= 3 and rollback in ('checkpoint', 'replay')
    assert all(0 <= x <= 1 for x in (rho, accept, p, u)) and 0 < eta <= 1
    assert first_byte >= 0 and f >= 0 and ple_bytes >= 0
    pi = inclusion(exponent)
    k, extra = divmod(hot-256, 40)
    base, mtp, kv_rebase = core_reads(sizes)
    head = sizes['lm_head.weight']
    row = sizes[BASE+'embed_tokens.weight']//REAL.vocab

    def cache(b):
        return (2048-b)*2048 + 2046*256

    def target(b):
        # Systematic sampling in rank order. A cold suffix with mass x is hit
        # with probability min(1,x). Each additional row copies or draws afresh.
        def touched(prob):
            return 1 - (1-prob)*(1-(1-rho)*prob)**(b-1)

        union = [touched(prob) for prob in pi]
        missing = layers = 0.
        for n, count in ((k, 40-extra), (k+1, extra)):
            missing += count*sum(union[n:])
            layers += count*touched(min(1., sum(pi[n:])))
        flash = missing*stride + ple_bytes*b
        dram = base + head + b*row + 2*SSM + 10*cache(b) + 40*sum(union)*stride + flash
        return Traffic(missing, flash, dram, layers)

    main = target(width)
    draft = (width-1)*(mtp + head + row + 8*stride + cache(width))
    committed = sum(accept**i for i in range(width))
    rebase = kv_rebase + committed*(row+2048+256/4) if width > 1 else 0.
    writes = (width-1)*STATE if rollback == 'checkpoint' else 0
    # Replay reads old immutable state and pays again for retained rows. No
    # assumed survival of cold records, prefetch, or second drafting pass.
    replay = Traffic(0., 0., 0., 0.)
    if rollback == 'replay':
        for m in range(1, width):
            prob = (1-accept)*accept**(m-1)
            again = target(m)
            replay = Traffic(replay.misses + prob*again.misses, replay.flash + prob*again.flash,
                             replay.dram + prob*again.dram, replay.layers + prob*again.layers)
    demand = Traffic(main.misses+replay.misses, main.flash+replay.flash,
                     main.dram+draft+writes+rebase+replay.dram, main.layers+replay.layers)
    # No forecast for the first router. Assume exchangeable layer quotas and
    # throttle issue volume to expected eligible misses (at most 2 per transition).
    issued = min(f, 78., main.misses*39/40)
    wasted = issued*(1-p)*stride
    covered = issued*p*u
    hidden = covered*stride
    predictor = 39*sizes[BASE+'layers.1.mlp.gate.weight'] if issued else 0
    # An exposed layer needs >=1 outstanding record. Use the conservative
    # min(original miss probability, expected uncovered count) upper bound.
    exposed = main.layers/40 + min(main.layers*39/40, main.misses*39/40-covered) + replay.layers
    gpu = demand.dram/(eta*DRAM)
    pref_gpu = (demand.dram + wasted + predictor)/(eta*DRAM)
    overlap, serial, prefetch = [], [], []
    for rate in (SLOW, FAST):
        overlap.append(committed/max(gpu, demand.flash/rate))
        serial.append(committed/(gpu + demand.flash/rate + demand.layers*first_byte))
        physical = (demand.flash+wasted)/rate
        # Charge wrong reads and late hits. Even on-time reads occupy the link.
        pref_time = max(physical, pref_gpu + (demand.flash+wasted-hidden)/rate + exposed*first_byte)
        prefetch.append(committed/pref_time)
    return Estimate(demand, replay, writes, rebase, committed, issued, wasted, hidden, exposed,
                    predictor, tuple(overlap), tuple(serial), tuple(prefetch))


def test_costs(sizes, stride, hot):
    def estimate(**kwargs):
        return ceiling(sizes, stride, hot, 1., **kwargs)

    off = estimate(f=0)
    assert off.prefetch == off.serial
    probe = estimate(f=20, p=.75, u=.6, first_byte=0.)
    assert probe.wasted == 5*stride and probe.hidden == 9*stride
    for i, rate in enumerate((SLOW, FAST)):
        assert isclose(1/off.serial[i] - 1/probe.serial[i], FIRST_BYTE*off.demand.layers)
        expected = ((off.demand.dram + probe.predictor + 5*stride)/(.8*DRAM)
                    + (off.demand.flash-4*stride)/rate)
        assert isclose(1/probe.prefetch[i], max(expected, (off.demand.flash+5*stride)/rate))
    assert estimate(u=0).prefetch[0] < off.serial[0]  # no timely hits, same waste
    perfect = estimate(p=1, u=1)
    assert perfect.wasted == 0 and perfect.hidden == perfect.issued*stride
    for rate, actual in zip((SLOW, FAST), perfect.prefetch):
        # Use the same transfer time as ceiling(). Dividing rate by bytes directly can round down by one ULP.
        assert actual <= 1/(perfect.demand.flash/rate)
    assert estimate(eta=1).serial[0] > off.serial[0] > estimate(first_byte=2*FIRST_BYTE).serial[0]
    assert abs(off.demand.flash - estimate(ple_bytes=PLE_MIN).demand.flash - (PLE_MAX-PLE_MIN)) < 1e-6
    assert ceiling(sizes, stride, EXPERTS, 1.).demand.flash == PLE_MAX
    cold = ceiling(sizes, stride, 256, 1.)
    assert abs(cold.demand.flash-(320*stride+PLE_MAX)) < .01 and cold.demand.layers == 40
    for width in (1, 2, 3):
        keep = estimate(width=width, rho=.75)
        again = estimate(width=width, rho=.75, rollback='replay')
        assert keep.checkpoint_writes == (width-1)*STATE and keep.replay.dram == 0
        assert working_set(stride, width=width)['checkpoints'] == (width-1)*ARENA
        assert estimate(width=width, accept=1, rollback='replay').replay.dram == 0
        if width > 1:
            assert again.replay.dram > keep.checkpoint_writes and again.replay.flash > 0
            assert again.serial[1] < keep.serial[1]
            full_reject = estimate(width=width, accept=0, rollback='replay')
            assert full_reject.replay == off.demand
        assert all(s <= o and f <= o for s, f, o in zip(keep.serial, keep.prefetch, keep.overlap))


def rate_pair(rates):
    return ' → '.join(f'{v:.2f}' for v in rates)


def show_rates(label, estimates):
    e = estimates[0]
    t = e.demand
    print(f'| {label} | {t.misses:.2f} | {t.layers:.2f} | {t.flash/1e6:.3f} | {t.dram/1e9:.4f} | '
          + ' | '.join(rate_pair(r) for model in estimates
                       for r in (model.overlap, model.serial, model.prefetch)) + ' |')


def report(sizes, resident, strides):
    def pair(stride, hot, s=1., **opts):
        return [ceiling(sizes, stride, hot, s, eta=eta, **opts) for eta in ETAS]

    stride = strides[2]
    ws = working_set(stride)
    hot = pool_limit(resident, stride, ws)
    fixed = resident + META + sum(ws.values())
    assert fixed+hot*stride+GUARD <= BUDGET < fixed+(hot+1)*stride+GUARD
    print('prefill parts', prefill_parts(), 'raw state', STATE, 'arena', ARENA)
    print('B=1/2/3 checkpoint arena bytes',
          [working_set(stride, width=b)['checkpoints'] for b in (1, 2, 3)])
    print('fixed bytes', fixed, 'guard', GUARD, 'total budget', BUDGET)
    print('decode pool slots, bytes, prefill slots, bytes, charged, remaining, including tile and baseline')
    for b, s in strides.items():
        w = working_set(s)
        n = pool_limit(resident, s, w)
        smaller = pool_limit(resident, s, w, prefill=True)
        assert 256 <= smaller < n and (n-smaller)*s >= w['prefill_tile_arena']
        assert pool_limit(resident, s, working_set(s, measured_baseline=BASELINE+s)) == n-1
        total = resident + META + sum(w.values()) + n*s
        print('working', b, w, sum(w.values()))
        print(f'| {b} | {n:,} | {n*s:,} | {smaller:,} | {smaller*s:,} | {total:,} | {BUDGET-total:,} |')
        test_costs(sizes, s, n)
    print('First-byte µs', FIRST_BYTE*1e6, 'PLE bytes/row', PLE_MIN, PLE_MAX,
          'DRAM GB/s', [eta*DRAM/1e9 for eta in ETAS])
    print('Prefetch cap', FORECAST_CAP, 'precision p', PRECISION, 'on-time u', ON_TIME)
    print('Each rate table: scenario, misses, layers, F MB, D GB, overlap/serial/prefetch '
          'at η=1 then η=.8. Rates in tok/s at 2.2 → 3.25 GB/s.')
    print('Cold and PLE sensitivity')
    for b, s in strides.items():
        for ple in (PLE_MIN, PLE_MAX):
            show_rates(f'Q{b} cold {ple//1024} KiB', pair(s, 256, ple_bytes=ple))
    show_rates('Q2 warm 64 KiB', pair(stride, hot, ple_bytes=PLE_MIN))
    print('Warm Zipf (default physical PLE = 256 KiB)')
    for b, s in strides.items():
        n = pool_limit(resident, s, working_set(s))
        for exponent in (0., .8, 1., 1.2):
            values = pair(s, n, exponent)
            hit = 100*(1-values[0].demand.misses/320)
            show_rates(f'Q{b} s={exponent:g} ({hit:.2f}%)', values)
    default = pair(stride, hot)[1]
    print(f'Q2 s=1: f={default.issued:g}, waste={default.wasted:.0f} B, '
          f'hidden={default.hidden:.0f} B, predictor={default.predictor} B, '
          f'exposed layers={default.exposed_layers:.2f}')
    print('Slot sweep, including over-budget counterfactuals')
    for n in (3_600_000_000//stride, 4_000_000_000//stride, hot, 4_200_000_000//stride,
              4_500_000_000//stride, 4_800_000_000//stride):
        left = BUDGET-fixed-n*stride
        show_rates(f'{n:,} ({left/1e6:+.2f} MB)', pair(stride, n))
    # Find the best admissible pool independently for both rates and policies.
    best = {}
    for n in range(256, hot+1):
        result = ceiling(sizes, stride, n, 1.)
        for policy in ('serial', 'prefetch'):
            for rate, speed in zip((SLOW, FAST), getattr(result, policy)):
                key = policy, rate
                best[key] = max(best.get(key, (0, 0)), (speed, n))
    assert {n for _, n in best.values()} == {hot}
    print('Best admissible pool for serial and prefetch at both flash rates (s=1, η=.8):',
          hot, 'slots,', hot*stride, 'bytes')
    print('MTP ρ, width, acceptance, rollback')
    for rho in (0., .75, 1.):
        for width in (2, 3):
            for a, mode in ((.75, 'checkpoint'), (1., 'checkpoint'), (.75, 'replay')):
                values = pair(stride, hot, rho=rho, width=width, accept=a, rollback=mode)
                show_rates(f'{rho:g} / {width} / {a:g} / {mode}', values)
                if rho == .75:
                    e = values[0]
                    print('E', e.committed, 'additional checkpoint writes', e.checkpoint_writes,
                          'KV rebase', e.rebase, 'replay', e.replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core-codec', choices=CORE_MODES, default='q3_5')
    precision = CORE_MODES[parser.parse_args().core_codec]
    if not __debug__:
        raise RuntimeError('Run without -O')
    assert (PREFIX.size, ENTRY.size, RANK.size) == (256, 192, 8)
    assert len(SCHEMA) == 923 + 82 + 128
    for bits in dict.fromkeys((2, 4, 3, precision)):
        sizes, totals, header, resident = core(bits)
        print('core', bits, len(sizes), totals, 'header', header, 'file', resident,
              'slack', resident-header-sum(sizes.values()))
    if precision in (2, 4):
        sizes, totals, header, resident = core(precision)
    assert sum(map(norm_flags, sizes)) == 133
    assert sum(k.endswith('.linear_attn.norm.weight') for k in sizes) == 30
    assert sum(encoding(k, 3)[1] == BF16 for k in sizes) == 646
    # A BF16 payload is the upper half of a binary32 word, including values
    # outside binary16's range. No conversion through a half is allowed.
    for raw in (0x0001, 0x8000, 0x3f80, 0x7f7f, 0xff7f):
        value, = struct.unpack('<f', struct.pack('<I', raw << 16))
        assert isfinite(value) and struct.pack('<f', value)[2:] == struct.pack('<H', raw)
    bf16 = sum(encoding(k, precision)[1] == BF16 for k in sizes)
    if precision == MIXED_Q4:
        assert bf16 == 478 and resident == 1525809152
    elif precision == Q4_DOWN_BF16_UP:
        assert bf16 == 562 and resident == 1784545280
    elif precision == Q8_SENS_Q6_BULK:
        assert resident == 2936127488
        assert Counter(encoding(k, precision)[1] for k in sizes) == {I64: 3, BF16: 562, Q6: 61, Q8: 297}
    print(f'PASS 923 directory entries, 133 offset and 30 direct norms, {bf16} BF16 records')
    print('target, draft, KV rebase core reads', core_reads(sizes))
    sample = [-1., -.5, .5, 1.]*15 + [0., 0., 0., 6.]
    error, scale, bias, codes = fit_q2(sample)
    assert error < fit_q2(sample, 0)[0]
    blob = pack(2, codes, scale, bias)
    s, b = struct.unpack_from('<ee', blob)
    decoded = [b+s*((blob[4+i//4] >> (2*(i%4))) & 3) for i in range(64)]
    assert sum((x-y)**2 for x, y in zip(sample, decoded)) == error
    assert fit_q2([1.]*64) == (0., 1., 1., [0]*64)
    directory = align(PREFIX.size + RANK.size*EXPERTS)
    assert len(sizes) == 923 and header == 11*PAGE and directory + PAGE == META
    strides = {b: test_packing(b) for b in (2, 3, 4)}
    for b, stride in strides.items():
        print('expert', b, stride, 'directory', directory, 'file', directory+stride*EXPERTS)
    for row in (test_ple(8), test_ple(4)):
        data = row*table_rows(REAL)
        print('PLE', row, data, 'file', PAGE+align(data), 'slack', align(data)-data)
        for i in range(PAGE//gcd(row, PAGE)):
            assert (i*row % 128) + row <= 256
        assert data + 256 < align(data)
    print('PASS clip search, all packing codes, offsets, page counts and row read bounds')
    report(sizes, resident, strides)
    print('PASS memory limits, three Roofline models, checkpoint and replay costs')


if __name__ == '__main__':
    main()
