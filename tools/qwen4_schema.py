"""Shape contract shared by the Mini oracle and the actual checkpoint audit."""
from dataclasses import dataclass
import json
from math import isqrt, prod
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'third_party_refs/Qwen/Qwen4-35B-A3B'
BASE = 'model.language_model.'
PLE = BASE + 'layers.1.ple.ple_embedding.'
MIX = 'hyper_connection_mixer.'
HASH_NAMES = ('layer_multipliers', 'ngram_heads_vocab_sizes', 'ngram_heads_offsets')


@dataclass(frozen=True)
class Config:
    hidden: int = 2048
    rank: int = 256
    streams: int = 4
    vocab: int = 248320
    eos: int = 248044
    layers: int = 40
    experts: int = 256
    topk: int = 8
    intermediate: int = 512
    q_heads: int = 16
    kv_heads: int = 2
    head: int = 256
    k_heads: int = 16
    v_heads: int = 32
    linear_dim: int = 128
    index_heads: int = 4
    index_dim: int = 128
    ratio: int = 4
    budget: int = 2048
    prime_base: int = 10_000_000
    seed: int = 1234
    shards: int = 128
    eps: float = 1e-6
    theta: int = 10_000_000
    sections: tuple = (11, 11, 10)

    @property
    def wide(self):
        return self.hidden * self.streams

    @property
    def rotary(self):
        return self.head // 4

    @property
    def types(self):
        return (['linear_attention'] * 3 + ['full_attention']) * (self.layers // 4)


REAL = Config()
MINI = Config(hidden=256, rank=32, vocab=512, eos=510, layers=4, experts=32,
              intermediate=64, head=32, linear_dim=16, index_dim=16, budget=8,
              prime_base=257, shards=1, sections=(2, 1, 1))


def hash_parameters(c, ordinal=0):
    """Python integers implement SplitMix64's unsigned wrap; no NumPy overflow."""
    mask, gamma = (1 << 64) - 1, 0x9E3779B97F4A7C15
    half = max(1, ((1 << 63) - 1) // c.vocab // 2)
    multipliers = []
    for j in range(3):
        x = (c.seed + 10007 * ordinal + (j + 1) * gamma) & mask
        x = (x + gamma) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        multipliers.append(2 * ((x ^ (x >> 31)) % half) + 1)
    primes, n = [], c.prime_base
    while len(primes) < 16 * (ordinal + 1):
        if n >= 2 and all(n % d for d in range(2, isqrt(n) + 1)):
            primes.append(n)
        n += 1
    sizes = primes[-16:]
    return dict(zip(HASH_NAMES, (multipliers, sizes, [sum(sizes[:i]) for i in range(16)])))


def table_rows(c):
    return (sum(hash_parameters(c)[HASH_NAMES[1]]) + 511) // 512 * 512


def schema(c):
    """Return checkpoint names with physical row-major extents, including draft."""
    h, w, r, m, e = c.hidden, c.wide, c.rank, c.intermediate, c.experts
    v = c.v_heads * c.linear_dim
    conv = 2 * c.k_heads * c.linear_dim + v
    q, kv = c.q_heads * c.head, c.kv_heads * c.head
    out = {'lm_head.weight': (c.vocab, h), BASE + 'embed_tokens.weight': (c.vocab, h)}

    def weights(prefix, **dims):
        for k, shape in dims.items():
            out[prefix + k + '.weight'] = shape

    def connection(p, inject=True):
        weights(p, hc_norm=(w,), input_mix_weight_down=(r, w), input_mix_weight_up=(w, r))
        if inject:
            weights(p, block_inject_weight=(c.streams, w))

    connection(BASE + MIX, False)
    connection('mtp.' + MIX, False)
    weights('mtp.', pre_fc_norm_hidden=(w,), pre_fc_norm_embedding=(h,),
            fc_embedding=(h, h), fc_hidden=(h, h))
    for i in range(c.layers + 1):
        p = BASE + f'layers.{i}.' if i < c.layers else 'mtp.layers.0.'
        connection(p + 'attn_hyper_connection.')
        connection(p + 'mlp_hyper_connection.')
        weights(p + 'mlp.', gate=(e, h), shared_expert_gate=(1, h))
        weights(p + 'mlp.shared_expert.', gate_proj=(m, h), up_proj=(m, h), down_proj=(h, m))
        out[p + 'mlp.experts.gate_up_proj'] = (e, 2 * m, h)
        out[p + 'mlp.experts.down_proj'] = (e, h, m)
        if i != c.layers and c.types[i] == 'linear_attention':
            a = p + 'linear_attn.'
            out[a + 'A_log'] = out[a + 'dt_bias'] = (c.v_heads,)
            weights(a, in_proj_qkv=(conv, h), in_proj_z=(v, h), in_proj_a=(c.v_heads, h),
                    in_proj_b=(c.v_heads, h), conv1d=(conv, 1, 4),
                    norm=(c.linear_dim,), out_proj=(h, v))
        else:
            a = p + 'self_attn.'
            weights(a, q_proj=(2*q, h), k_proj=(kv, h), v_proj=(kv, h),
                    o_proj=(h, q), q_norm=(c.head,), k_norm=(c.head,))
            weights(a + 'indexer.', index_qk_proj=((c.index_heads + 1) * c.index_dim, h),
                    q_layernorm=(c.index_dim,), k_layernorm=(c.index_dim,))
    weights(BASE + 'layers.1.ple.', key_proj=(w, h), value_proj=(h, h),
            norm_query=(w,), norm_key=(w,), norm_conv=(w,), conv1d=(w, 1, 4))
    for name, arr in hash_parameters(c).items():
        out[PLE + name] = (len(arr),)
    rows = table_rows(c)
    assert rows % c.shards == 0
    for j in range(c.shards):
        out[PLE + f'ngram_embedding.shard_{j}.weight'] = (rows // c.shards, h // 16)
    return out


def visual_schema(width=1152, side=48, patch=16, depth=27, intermediate=4304, output=2048):
    out = {'model.visual.pos_embed.weight': (side**2, width)}
    def add(p, *dims):
        out['model.visual.' + p + '.weight'] = dims
        out['model.visual.' + p + '.bias'] = dims[:1]
    add('patch_embed.proj', width, 3, 2, patch, patch)
    add('merger.norm', width)
    add('merger.linear_fc1', 4*width, 4*width)
    add('merger.linear_fc2', output, 4*width)
    for i in range(depth):
        p = f'blocks.{i}.'
        add(p + 'norm1', width)
        add(p + 'norm2', width)
        add(p + 'attn.qkv', 3*width, width)
        add(p + 'attn.proj', width, width)
        add(p + 'mlp.linear_fc1', intermediate, width)
        add(p + 'mlp.linear_fc2', width, intermediate)
    return out


def audit_checkpoint():
    if not __debug__:
        raise RuntimeError('Run without -O so all invariants are checked')
    cfg = json.loads((REF / 'config.json').read_bytes())['text_config']
    assert cfg['layer_types'] == REAL.types and cfg['ple_layer_ids'] == [2]
    assert cfg['mtp']['layer_types'] == ['full_attention']
    assert not cfg['tie_word_embeddings'] and not cfg['mtp_use_dedicated_embeddings']
    assert cfg['output_gate_type'] == 'sigmoid' and cfg['hidden_act'] == 'silu'
    assert cfg['rope_parameters']['mrope_section'] == list(REAL.sections)
    assert cfg['rope_parameters']['rope_theta'] == REAL.theta
    assert cfg['rope_parameters']['mrope_interleaved']
    assert cfg.get('norm_topk_prob', True) and cfg.get('seed', 1234) == REAL.seed
    assert cfg['mamba_ssm_dtype'] == 'float32' and cfg['dtype'] == 'bfloat16'
    for name, value in dict(hidden_size=2048, hc_count=4, hc_lowrank=256, vocab_size=248320,
                            eos_token_id=248044, num_experts=256, num_experts_per_tok=8,
                            num_hidden_layers=40, mtp_num_hidden_layers=1, linear_conv_kernel_dim=4,
                            moe_intermediate_size=512, shared_expert_intermediate_size=512,
                            ple_embed_dim=2048, ngram_vocab_size_base=10_000_000,
                            make_ngram_vocab_size_divisible_by=512, max_position_embeddings=1048576,
                            head_dim=256, linear_key_head_dim=128, linear_value_head_dim=128,
                            linear_num_key_heads=16, linear_num_value_heads=32,
                            num_attention_heads=16, num_key_value_heads=2,
                            indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
                            indexer_compress_ratio=4, indexer_budget=2048, rms_norm_eps=1e-6,
                            ngram_size=3, heads_per_ngram=8, ple_conv_kernel_size=4,
                            partial_rotary_factor=0.25, split_ngram_parts=128).items():
        assert cfg[name] == value, name
    for name, values in hash_parameters(REAL).items():
        raw = (REF / 'headers' / (PLE + name + '.bin')).read_bytes()
        assert raw == struct.pack('<' + 'q' * len(values), *values), name
    index = json.loads((REF / 'model.safetensors.index.json').read_bytes())
    wm = index['weight_map']
    shapes = {**schema(REAL), **visual_schema()}
    assert set(wm) == set(shapes), set(wm) ^ set(shapes)
    rows = ['name\tdtype\tshape\tshard\tdata_begin\tdata_end']
    total = 0
    for file in sorted(set(wm.values())):
        raw = (REF / 'headers' / Path(file).with_suffix('.header')).read_bytes()
        assert struct.unpack_from('<Q', raw)[0] == len(raw) - 8
        tensors = json.loads(raw[8:])
        tensors.pop('__metadata__', None)
        assert set(tensors) == {k for k in wm if wm[k] == file}
        end = 0
        for k, t in sorted(tensors.items(), key=lambda item: item[1]['data_offsets']):
            dtype = 'I64' if k in [PLE + n for n in HASH_NAMES] else 'BF16'
            assert t['dtype'] == dtype and tuple(t['shape']) == shapes[k], k
            begin, size = end, prod(shapes[k]) * (8 if dtype == 'I64' else 2)
            end += size
            assert [begin, end] == t['data_offsets'], k
            rows.append('\t'.join((k, dtype, 'x'.join(map(str, shapes[k])), file, str(begin), str(end))))
        total += end
    assert total == index['metadata']['total_size'] == 113646523896
    return '\n'.join(rows) + '\n'


if __name__ == '__main__':
    data = audit_checkpoint()
    (ROOT / 'docs/checkpoint_tensors.tsv').write_text(data)
    print(f'PASS: {len(data.splitlines())-1} real tensors, shapes, dtypes, offsets and 35 PLE constants')
