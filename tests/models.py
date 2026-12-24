"""Makes small models with random weights: files to test the program with.

    python models.py OUT.gguf [seed]

They are complete GGUF files (family "llama", unquantized) with a vocabulary and a
chat template.  What they say makes no sense, but it is the same every time.
"""
import struct
import sys

import numpy as np

TEMPLATE = ("{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}"
            "{% if enable_thinking is defined and not enable_thinking %}{{ '<think></think>' }}{% endif %}{% endif %}")
WORDS = 700


def text(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b


def value(v):
    if isinstance(v, bool):
        return struct.pack('<I?', 7, v)
    if isinstance(v, int):
        return struct.pack('<II', 4, v)
    if isinstance(v, float):
        return struct.pack('<If', 6, v)
    if isinstance(v, str):
        return struct.pack('<I', 8) + text(v)
    kind = {str: 8, float: 6, int: 5}[type(v[0])]       # a list
    out = struct.pack('<IIQ', 9, kind, len(v))
    if kind == 8:
        return out + b''.join(text(x) for x in v)
    return out + struct.pack(f'<{len(v)}{"f" if kind == 6 else "i"}', *v)


def gguf(meta, tensors):
    head = struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), len(meta))
    head += b''.join(text(k) + value(v) for k, v in meta.items())
    at = 0
    for name, a in tensors.items():
        dims = a.shape[::-1]
        head += text(name) + struct.pack(f'<I{len(dims)}QIQ', len(dims), *dims, 0, at)
        at += (a.nbytes + 31) & -32
    head += bytes(-len(head) % 32)
    return head + b''.join(a.tobytes() + bytes(-a.nbytes % 32) for a in tensors.values())


def vocabulary():
    pieces = ['<unk>', '<s>', '</s>', '<|im_start|>', '<|im_end|>', '<think>', '</think>']
    kinds = [2, 3, 3, 3, 3, 4, 4]
    pieces += [f'<0x{i:02X}>' for i in range(256)]
    kinds += [6] * 256
    pieces += ['\u2581']
    kinds += [1]
    pieces += [f'w{i}' for i in range(WORDS - len(pieces))]
    kinds += [1] * (WORDS - len(kinds))
    return pieces, kinds


def model(seed=1, embd=64, ff=128, heads=4, layers=2, context=2048, parts=1, more=None, tensors=None):
    """-> the bytes of the file, or a list with those of every part"""
    rng = np.random.default_rng(seed)

    def matrix(rows, cols):
        return (rng.standard_normal((rows, cols)) / np.sqrt(cols)).astype(np.float32)

    pieces, kinds = vocabulary()
    a = 'llama.'
    meta = {
        'general.architecture': 'llama', 'general.name': f'random {seed}',
        a + 'context_length': context, a + 'embedding_length': embd, a + 'block_count': layers,
        a + 'feed_forward_length': ff, a + 'attention.head_count': heads, a + 'attention.head_count_kv': heads,
        a + 'attention.layer_norm_rms_epsilon': 1e-5, a + 'rope.dimension_count': embd // heads,
        'tokenizer.ggml.model': 'llama', 'tokenizer.ggml.tokens': pieces,
        'tokenizer.ggml.scores': [-float(i) for i in range(WORDS)],
        'tokenizer.ggml.token_type': kinds, 'tokenizer.ggml.bos_token_id': 1,
        'tokenizer.ggml.eos_token_id': 4, 'tokenizer.ggml.add_bos_token': True,
        'tokenizer.chat_template': TEMPLATE, **(more or {}),
    }
    ones = np.ones(embd, np.float32)
    t = {'token_embd.weight': matrix(WORDS, embd), 'output_norm.weight': ones, 'output.weight': matrix(WORDS, embd) * 8}
    for i in range(layers):
        b = f'blk.{i}.'
        t[b + 'attn_norm.weight'] = ones
        t[b + 'attn_q.weight'] = matrix(embd, embd)
        t[b + 'attn_k.weight'] = matrix(embd, embd)
        t[b + 'attn_v.weight'] = matrix(embd, embd)
        t[b + 'attn_output.weight'] = matrix(embd, embd)
        t[b + 'ffn_norm.weight'] = ones
        t[b + 'ffn_gate.weight'] = matrix(ff, embd)
        t[b + 'ffn_up.weight'] = matrix(ff, embd)
        t[b + 'ffn_down.weight'] = matrix(embd, ff)
    t['output.weight'][:263] *= 0.1     # control tokens and single bytes stay rare
    t.update(tensors or {})
    if parts == 1:
        return gguf(meta, t)
    names = list(t)
    out = []
    for n in range(parts):              # as llama-gguf-split writes them
        split = {'split.no': n, 'split.count': parts, 'split.tensors.count': len(t)}
        mine = {k: t[k] for k in names[len(names) * n // parts:len(names) * (n + 1) // parts]}
        out.append(gguf({**meta, **split} if n == 0 else split, mine))
    return out


if __name__ == '__main__':
    with open(sys.argv[1], 'wb') as f:
        f.write(model(int(sys.argv[2]) if len(sys.argv) > 2 else 1))
