#!/usr/bin/env python3
"""Fetch pinned official Qwen4-35B-A3B safetensors metadata headers (never weight shards)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import struct
import subprocess

BASE = Path(__file__).resolve().parents[1] / 'third_party_refs'
PROXY = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or ''
ENV = os.environ.copy()
HF = 'Qwen/Qwen4-35B-A3B'
REV = 'c93e56b88723044caa5fb44d752795e41f7a0cc8'


def download(url, start=None, end=None):
    cmd = ['curl', '-fsSL', '--retry', '4', '--connect-timeout',
           '15', '--max-time', '120', '--max-filesize', '8388608']
    if PROXY:
        cmd.extend(['--proxy', PROXY])
    if start is not None:
        cmd.extend(['--range', f'{start}-{end}'])
    payload = subprocess.check_output(cmd + [url], env=ENV)
    if start is not None and len(payload) != end - start + 1:
        raise ValueError('Unexpected range length for ' + url)
    return payload


def hf():
    dest = BASE / HF
    (dest / 'headers').mkdir(parents=True, exist_ok=True)
    url = f'https://huggingface.co/{HF}/resolve/{REV}/'
    for name in ['config.json', 'tokenizer_config.json', 'generation_config.json',
                 'model.safetensors.index.json', 'README.md', 'encoding_qwen4.py']:
        data = download(url + name)
        if name.endswith('.json'):
            json.loads(data)
        (dest / name).write_bytes(data)
    index = json.loads((dest / 'model.safetensors.index.json').read_bytes())
    wm = index['weight_map']

    def header(shard):
        # Fetch a bounded prefix and save only the original length + padded JSON.
        data = download(url + shard, 0, 131071)
        end = struct.unpack_from('<Q', data)[0] + 8
        if end < 10 or end > 8 * 1024 ** 2:
            raise ValueError('Invalid header length: ' + shard)
        if end > len(data):
            data = download(url + shard, 0, end - 1)
        entries = json.loads(data[8:end])
        prefix = dest / 'headers' / shard
        prefix.with_suffix('.header').write_bytes(data[:end])
        tensors = {k: v for k, v in entries.items() if k != '__metadata__'}
        if set(tensors) != {k for k, v in wm.items() if v == shard}:
            raise ValueError('Shard/index mismatch: ' + shard)
        for name, tensor in tensors.items():
            if '.ple_embedding.' in name and tensor['dtype'] == 'I64':
                a, b = (end + i for i in tensor['data_offsets'])
                buf = data[a:b] if b <= len(data) else download(url + shard, a, b - 1)
                (dest / 'headers' / (name + '.bin')).write_bytes(buf)
        return sum(t['data_offsets'][1] - t['data_offsets'][0] for t in tensors.values())

    with ThreadPoolExecutor(5) as pool:
        size = sum(pool.map(header, sorted(set(wm.values()))))
    if size != index['metadata']['total_size']:
        raise ValueError('Total shard size mismatch')
    print(HF, REV, len(wm), 'tensors,', size, 'bytes verified', flush=True)
    return dict(url='https://huggingface.co/' + HF, commit=REV,
                sha256={str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(dest.rglob('*')) if p.is_file()})


if __name__ == '__main__':
    BASE.mkdir(exist_ok=True)
    hf()
