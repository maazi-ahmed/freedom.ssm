"""Compares freedom.ssm with llama.cpp for every architecture, on tiny random models.

    python tests/archs.py --tools DIR [--exe bin/freedom.exe] [--work DIR] [names...]

DIR holds the two helpers built from tests/tiny.c and tests/ref_logits.c (see there), for T5 also
the one from tests/ref_t5.c, and
the llama.cpp libraries they need are found through PATH.  For each architecture a model
file is made with random weights and every optional tensor that llama.cpp knows, and more
of them without some of those tensors or with quantised weights.  Both programs then
calculate the scores for the same random tokens, and the two results must agree.
"""
import argparse, concurrent.futures, hashlib, os, random, re, struct, subprocess, sys
from array import array

U32, I32, F32, BOOL, STR, ARR, U64 = 4, 5, 6, 7, 8, 9, 10
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
CODES = {U32: 'I', I32: 'i', F32: 'f', BOOL: '?', U64: 'Q'}
KINDS = {bool: BOOL, int: U32, float: F32}


# ---- GGUF files --------------------------------------------------------------------

def text(s):
    s = s.encode()
    return struct.pack('<Q', len(s)) + s


def pack_value(v):
    if isinstance(v, bool): return struct.pack('<I?', BOOL, v)
    if isinstance(v, int): return struct.pack('<II', U32, v)
    if isinstance(v, float): return struct.pack('<If', F32, v)
    if isinstance(v, str): return struct.pack('<I', STR) + text(v)
    if isinstance(v, bytes): return v                       # as it was read
    kind, items = v if isinstance(v, tuple) else (None, v)
    if isinstance(items[0], str):
        return struct.pack('<IIQ', ARR, STR, len(items)) + b''.join(map(text, items))
    kind = kind or KINDS[type(items[0])]
    return struct.pack('<IIQ', ARR, kind, len(items)) + struct.pack(f'<{len(items)}{CODES[kind]}', *items)


def write_gguf(path, meta, tensors):
    """tensors: list of (name, dims, type, bytes)"""
    out = [b'GGUF', struct.pack('<IQQ', 3, len(tensors), len(meta))]
    for k, v in meta.items(): out += [text(k), pack_value(v)]
    at = 0
    for name, dims, kind, data in tensors:
        out += [text(name), struct.pack('<I', len(dims)), struct.pack(f'<{len(dims)}Q', *dims),
                struct.pack('<IQ', kind, at)]
        at += (len(data) + 31) // 32 * 32
    head = b''.join(out)
    with open(path, 'wb') as f:
        f.write(head + b'\0' * (-len(head) % 32))
        for _, _, _, data in tensors: f.write(data + b'\0' * (-len(data) % 32))


def read_gguf(path):
    d = open(path, 'rb').read(); at = 24
    n_tensors, n_kv = struct.unpack_from('<QQ', d, 8)

    def string():
        nonlocal at
        n = struct.unpack_from('<Q', d, at)[0]; at += 8 + n
        return d[at - n:at].decode()
    meta, tensors = {}, []
    for _ in range(n_kv):
        k = string(); start = at
        t = struct.unpack_from('<I', d, at)[0]; at += 4
        if t == STR: string()
        elif t == ARR:
            t, n = struct.unpack_from('<IQ', d, at); at += 12
            if t == STR:
                for _ in range(n): string()
            else: at += n * SIZES[t]
        else: at += SIZES[t]
        meta[k] = d[start:at]
    infos = []
    for _ in range(n_tensors):
        name = string(); n = struct.unpack_from('<I', d, at)[0]
        dims = struct.unpack_from(f'<{n}Q', d, at + 4); at += 4 + 8 * n
        kind, off = struct.unpack_from('<IQ', d, at); at += 12
        infos.append((name, dims, kind, off))
    base = (at + 31) // 32 * 32
    ends = sorted(o for *_, o in infos) + [len(d) - base]
    for name, dims, kind, off in infos:
        size = struct.calcsize('f')
        for x in dims: size *= x
        if kind != 0: size = min(e for e in ends if e > off) - off
        tensors.append((name, dims, kind, d[base + off:base + off + size]))
    return meta, tensors


# ---- metadata of the tiny models (after llama.cpp, tests/test-llama-archs.cpp) ------

MOE = set('''llama4 cohere2moe grok qwen2moe qwen3moe qwen3next qwen3vlmoe qwen35moe qwen4exp phimoe dbrx olmoe
    arctic deepseek deepseek2 deepseek32 dots3note deepseek4 glm4moe glm-dsa exaone-moe bailingmoe bailingmoe2 deepseek41
    bailingmoe3 dots1 afmoe ernie4_5-moe hunyuan-moe hy_v3 hy_v4 hy_v4_flash gpt-oss lfm2moe smallthinker llada-moe grovemoe
    minimax-01 minimax-m2 minimax-m3 rnd1 mimo2 kimi-linear kimi-k3 kimi-k31 glm5-next step35 mistral4 mistral-large4 mellum laguna
    maple granitemoe inkling2 inkling2_loop minicpm5_moe flint muse-spark maion-coder bienenelfe1 kolibri1 ergo
    beam nemochonk zaya1 raon1 xing4_0 metis16 clover_moe deepseek2-ocr'''.split())
SEQ = {'t5', 't5encoder'}      # one half of the model reads, the other one writes (or there is only the first one)
MLA = set('deepseek2 deepseek32 glm-dsa dots3note kimi-linear bailingmoe3 kimi-k3 kimi-k31 glm5-next mistral4 mistral-large4 hy_v4 hy_v4_flash raon1 xing4_0'.split())
HYBRID = set('plamo2 jamba nemotron_h nemotron_h_moe granitehybrid lfm2 lfm2moe lfm3 kimi-linear bailingmoe3 kimi-k3 kimi-k31'.split())
# llama.cpp lets it choose blocks only with the fast attention; that rounds the caches of layers without an index to F16
FAST = {'minimax-m3'}
SWA_LIST = set('''cohere2moe mimo2 step35 spark2_5 muse-glimmer muse-spark granite_swa dots3note maple flint
    bienenelfe1 kolibri1 ergo beam ricursive domynedge hy_v4_flash'''.split())

BOTH = set('''bert nomic-bert nomic-bert-moe jina-bert-v2 jina-bert-v3 neo-bert modern-bert eurobert llama-embed gemma-embedding
    gemma-embedding2'''.split())        # every token sees all the others


DIFFUSE = {'dream', 'llada', 'llada-moe', 'rnd1'}      # the same, but they write


def meta(arch, moe):
    ctx, vocab, embd, heads, ff, layers = 256, 128, 256, 2, 384, 2
    if arch in ('llama4', 'qwen4exp', 'maion-coder', 'beam', 'quark', 'limite'): layers = 4
    if arch == 'gemma4': embd, heads, ff, layers = 128, 2, 192, 5
    if arch == 'gemma3n': embd, heads, ff, layers = 64, 1, 96, 22
    if arch == 'deepseek4': embd, heads, ff, layers = 512, 8, 1024, 4
    if arch == 'deepseek41': embd, heads, ff, layers = 512, 8, 1024, 6
    if arch in ('step35', 'laguna'): embd = 160
    if arch in ('qwen3', 'muse-glimmer', 'afmoe', 'minicpm5_moe', 'maion-coder', 'beam', 'ricursive', 'limite'): heads = 4
    if arch == 'aion': heads, layers = 6, 4
    if arch in MLA: embd, heads, ff = 128, 1, 192
    if arch in ('mistral-large4', 'hy_v4_flash', 'metis16'): layers = 4
    if arch in ('nemotron_h', 'nemotron_h_moe', 'lfm3'): layers = 3
    if arch == 'smollm3' or arch == 'exaone4': layers = 5
    if arch in ('inkling2', 'inkling2_loop'): vocab, embd, heads, ff, layers = 130, 128, 4, 48, 6
    kv_heads = {'qwen3': 1, 'muse-glimmer': 2, 'muse-spark': 2, 'afmoe': 2, 'deepseek4': 1, 'deepseek41': 1, 'minicpm5_moe': 2, 'aion': 2, 'maion-coder': 2, 'bienenelfe1': 2,
                'kolibri1': 2, 'beam': 2, 'ricursive': 2, 'limite': 2}.get(arch, heads)
    head = 64 if arch == 'aion' else embd // heads * (2 if arch == 'minicpm5_moe' else 1)
    m = {'vocab_size': vocab, 'context_length': ctx, 'embedding_length': embd, 'features_length': embd,
         'block_count': layers, 'leading_dense_block_count': 1, 'feed_forward_length': ff,
         'use_parallel_residual': False, 'logit_scale': 1.0, 'full_attention_interval': 2,
         'attention.head_count': heads, 'attention.head_count_kv': kv_heads,
         'attention.max_alibi_bias': 8.0, 'attention.clamp_kqv': 1.0, 'attention.layer_norm_epsilon': 1e-5,
         'attention.layer_norm_rms_epsilon': 1e-5, 'attention.group_norm_epsilon': 1e-5,
         'attention.group_norm_groups': 8, 'attention.q_lora_rank': 512, 'attention.kv_lora_rank': 512,
         'attention.relative_buckets_count': 8, 'attention.sliding_window': ctx // 8,
         'attention.sliding_window_pattern': 2, 'attention.indexer.head_count': 64,
         'attention.indexer.key_length': 128, 'attention.indexer.top_k': 131072,
         'attention.indexer.block_size': 4, 'attention.indexer.kpool': 4,
         'attention.indexer.kpool_select_tail': True, 'attention.indexer.local_blocks': 1,
         'rope.dimension_sections': [head // 4, head // 8, head // 8, 0],       # the same as plain text for us
         'xielu.alpha_n': 1.0, 'xielu.alpha_p': 1.0, 'xielu.beta': 1.0, 'xielu.eps': 1e-7,
         'ssm.inner_size': 2 * embd, 'ssm.conv_kernel': 4, 'ssm.state_size': 128, 'ssm.time_step_rank': heads,
         'ssm.group_count': 0 if arch == 'plamo2' else 2, 'kda.head_dim': 128, 'kda.safe_gate': True,
         'kda.gate_lower_bound': -5.0, 'shortconv.l_cache': 3, 'residual_scale': 3.5565588200778455,
         'attn_res.block_size': 12, 'activation.situ_beta': 4.0, 'activation.situ_linear_beta': 25.0}
    if arch in ('qwen3next', 'qwen35', 'qwen35moe', 'qwen4exp', 'clover_moe'): m['ssm.inner_size'] = 256
    if arch == 'qwen4exp':
        m.update({'rope.dimension_count': 32, 'rope.dimension_sections': [6, 5, 5, 0], 'hyper_connection.count': 4,
                  'hyper_connection.low_rank': 24, 'attention.indexer.head_count': 12, 'attention.indexer.key_length': 48,   # many: blocks with the score 0 are all the same
                  'attention.indexer.top_k': 16, 'attention.compress_ratios': [0, 4] * (layers // 2),
                  'ple.layers': [2], 'ple.ngram_size': 3, 'ple.heads_per_ngram': 2, 'ple.conv_kernel': 3,
                  'ple.layer_multipliers': (U64, [23703573157769, 20109073645365, 8052911324071]),
                  'ple.head_offsets': (U64, [0, 31, 60, 97]), 'ple.head_vocab_sizes': (U64, [31, 29, 37, 23]),
                  'ple.eos_token_id': 5, 'embedding_length_per_layer_input': embd // 4})
    if arch in ('nemotron_h', 'nemotron_h_moe'): m['feed_forward_length'] = [0, 0, ff]
    if arch == 'nemochonk':
        m.update({'attention.head_count_kv': [0, 1], 'feed_forward_length': [ff, 0], 'ssm.inner_size': heads * 64, 'hyper_connection.count': 3,
                  'router_bias_space': 'logit', 'moe_latent_size': embd // 2})
    if arch in HYBRID:
        m['attention.head_count'] = m['attention.head_count_kv'] = [0 if i == 1 else heads for i in range(layers)]
    if arch in MLA:
        m.update({'attention.key_length': 576, 'attention.value_length': 512, 'rope.dimension_count': 64,
                  'attention.key_length_mla': 192, 'attention.value_length_mla': 128})
        if arch == 'mistral-large4':
            m.update({'attention.rope_pattern': [1, 1, 0, 0], 'attention.indexer.types': [1, 0, 1, 1], 'attention.kv_source_map': [0, 1, 2, 2], 'final_logit_softcapping': 30.0})
        if arch == 'dots3note':
            m.update({'attention.kv_lora_rank_swa': 512, 'attention.key_length_swa': 576, 'attention.value_length_swa': 512, 'attention.key_length_mla_swa': 192,
                      'attention.value_length_mla_swa': 128, 'rope.freq_base_swa': 10000.0, 'attention.indexer.types': [1 - i % 2 for i in range(layers)]})
        if arch == 'glm5-next': m.update({'attention.key_length': 512, 'rope.dimension_count': 0})
        if arch == 'raon1':
            m.update({'attention.head_count_kv': [1, 0], 'attention.latent_norm_rms_epsilon': 1e-6, 'expert_weights_scale': 1.0, 'expert_weights_norm': True,
                      'hyper_connection.count': 4, 'hyper_connection.epsilon': 1e-5, 'hyper_connection.magnitude': 2.0})
    if arch == 'glm5-next':
        embd, heads, ff = 128, 16, 192
        m.update({'attention.head_count': 16, 'attention.head_count_kv': [1, 0], 'hyper_connection.count': 4, 'hyper_connection.sinkhorn_iterations': 2,
                  'hyper_connection.epsilon': 1e-6, 'expert_weights_scale': 1.0, 'expert_weights_norm': True})
    if arch == 'hy_v4_flash':
        m.update({'attention.head_count': [heads * (1 + i % 2) for i in range(layers)], 'attention.head_count_kv': 1, 'rope.freq_base_swa': 10000.0, 'rope.dimension_sections': [12, 10, 10, 0],
                  'attention.indexer.head_count': 2, 'attention.indexer.key_length': 96, 'ple.layers': [1], 'ple.ngram_size': 3, 'ple.heads_per_ngram': 2, 'embedding_length_per_layer_input': 32,
                  'ple.layer_multipliers': (U64, [3, 5, 7]), 'ple.head_offsets': (U64, [0, 7, 18, 31]), 'ple.head_vocab_sizes': (U64, [7, 11, 13, 17]),
                  'engram.pad_token_id': 1, 'engram.token_map': (I32, list(range(vocab))), 'expert_latent_length': 64})
    if arch == 'metis16':
        m.update({'attention.head_count_kv': [heads * (1 - i % 2) for i in range(layers)], 'metis.pass_count': 2, 'metis.memory_length': 64, 'metis.route_length': 32,
                  'metis.continuation_logit_limit': 4.0, 'attention.pass_lora_rank': 8, 'hyper_connection.count': 4, 'ssm.norm_epsilon': 1e-5, 'moe_latent_size': embd // 2})
    if arch in ('hy_v4', 'hy_v4_flash'):
        m.update({'hyper_connection.count': 4, 'hyper_connection.epsilon': 1e-6, 'hyper_connection.magnitude': 2.0, 'swiglu_clamp_exp': 10.0,
                  'expert_weights_scale': 1.0, 'expert_weights_norm': True, 'attention.indexer.types': [1 - i % 2 for i in range(layers)]})
    if arch == 'sensenova_u1': m['rope.freq_base_spatial'] = 10000.0
    if arch in SEQ: m.update({'decoder_block_count': layers, 'decoder_start_token_id': 0})
    if arch == 'xing4_0': m.update({'hyper_connection.count': 4, 'hyper_connection.sinkhorn_iterations': 20, 'hyper_connection.epsilon': 1e-6})
    if arch in ('deepseek4', 'deepseek41'):
        m.update({'attention.key_length': head, 'attention.value_length': head, 'rope.dimension_count': head // 2,
                  'attention.q_lora_rank': 64, 'attention.output_group_count': 8, 'attention.output_lora_rank': 32,
                  'attention.compress_ratios': [0, 0, 4, 128], 'attention.compress_rope_freq_base': 160000.0,
                  'hyper_connection.count': 4, 'hyper_connection.sinkhorn_iterations': 2, 'hyper_connection.epsilon': 1e-6,
                  'hash_layer_count': 0, 'swiglu_clamp_exp': 10.0, 'expert_weights_scale': 1.0, 'expert_weights_norm': True})
    if arch == 'deepseek41':
        m.update({'attention.compress_ratios': [0, 0, 2, 2, 1, 1], 'attention.kv_source_layers': [2, 4],
                  'attention.indexer.source_layers': [2, 4, 5], 'attention.indexer.candidate_source_layer': 4,
                  'attention.indexer.candidate_top_k_blocks': 4096, 'attention.indexer.candidate_block_size': 4,
                  'ple.layers': [1, 3], 'ple.ngram_size': 3, 'ple.heads_per_ngram': 2, 'embedding_length_per_layer_input': 64,
                  'ple.layer_multipliers': (U64, [76632096046245, 4839876093313, 35959672319349, 67716810739261, 51510806800915, 30921347202721]),
                  'ple.head_offsets': (U64, [0, 101, 204, 311, 420, 533, 660, 791]),
                  'ple.head_vocab_sizes': (U64, [101, 103, 107, 109, 113, 127, 131, 137]),
                  'engram.pad_token_id': 2, 'engram.token_map': [i % 61 for i in range(vocab)]})
    if arch == 'minimax-m3': m.update({'rope.dimension_count': 64, 'attention.indexer.head_count': heads})
    if arch == 'gemma4':
        m.update({'embedding_length_per_layer_input': embd // 2, 'attention.shared_kv_layers': 0,
                  'attention.key_length_swa': head, 'attention.value_length_swa': head,
                  'rope.freq_base_swa': 10000.0, 'attention.sliding_window_pattern': [i % 5 != 4 for i in range(layers)]})
    if arch in SWA_LIST: m['attention.sliding_window_pattern'] = [i % 2 for i in range(layers)]
    if arch == 'lfm3': m.update({'attention.sliding_window_pattern': [0, 0, 1], 'rope.freq_base': 1000000.0, 'rope.freq_base_swa': 10000.0})
    if arch == 'maple': m['swiglu_clamp_exp'] = 7.0
    if arch == 'maion-coder': m.update({'attention.sliding_window_pattern': [1, 1, 0, 0], 'moe_latent_size': embd // 2})
    if arch == 'ricursive': m.update({'embedding_scale': 16.0, 'swiglu_clamp': [0.0 if i % 3 == 1 else 1e-3 for i in range(layers)]})
    if arch == 'domynedge':
        m.update({'attention.rope_pattern': m['attention.sliding_window_pattern'], 'attention.key_length_swa': head // 2,
                  'attention.value_length_swa': head // 2, 'rope.dimension_count_swa': head // 2})
    if arch == 'quark': m.update({'attention.sliding_window_pattern': [1, 1, 1, 0], 'rope.freq_base_swa': 10000.0})
    if arch == 'limite':
        m.update({'attention.scale': 0.1, 'attention.xsa_epsilon': 1e-4, 'final_logit_sigmoid_capping': [23.0, 5.0, 7.5],
                  'mudd.feed_forward_length': 8, 'mudd.tap_count': 2, 'mudd.tap_indices': (I32, [-1, -1, -1, -1, 0, 2, 1, 3])})
    if arch == 'flint': m['attention.rope_pattern'] = m['attention.sliding_window_pattern']
    if arch in ('aion', 'minicpm5_moe'): m.update({'attention.key_length': head, 'attention.value_length': head})
    if arch == 'aion':
        m.update({'rope.dimension_count': head, 'attention.sliding_window_pattern': [1, 0, 1, 1], 'rope.freq_base': 32000.0, 'rope.freq_base_swa': 10000.0,
                  'rope.scaling.type': 'yarn', 'rope.scaling.factor': 16.0, 'rope.scaling.original_context_length': 16})
    if arch == 'muse-spark':
        m.update({'post_norm_epsilon': 1e-5, 'rope.freq_base_swa': 10000.0, 'final_logit_softcapping': 30.0, 'moe_latent_size': embd // 2,
                  'expert_weights_scale': 1.0, 'expert_weights_norm': True})
    if arch == 'bailingmoe3':
        m.update({'swiglu_clamp_exp': [4.0 * (i % 2) for i in range(layers)], 'swiglu_clamp_shexp': [5.0 * (i % 2) for i in range(layers)]})
    if arch in ('inkling2', 'inkling2_loop'):
        m.update({'vocab_size_unpadded': vocab - 2, 'attention.relative_length': 16, 'attention.relative_extent': 16, 'attention.qk_clip': 0.25,
                  'attention.relative_clip': 0.1, 'attention.log_scale_floor': 4, 'attention.log_scale_alpha': 0.1, 'attn_res.block_size': 2,
                  'shortconv.l_cache': 4, 'activation.situ_beta': 0.2, 'activation.situ_linear_beta': 0.3, 'expert_weights_scale': 8.0,
                  'final_logit_softcapping': 30.0, 'attention.sliding_window_pattern': [i % 2 == 0 for i in range(layers)]})
        if arch == 'inkling2_loop': m.update({'loop.start': 2, 'loop.end': 4, 'loop.count': 2, 'loop.gate_rank': 8, 'loop.varying': False})
    if arch == 'k2-horizon': m.update({'rope.scaling.yarn_beta_fast': 128.0, 'rope.scaling.yarn_beta_slow': 4.0})
    if arch == 'plm':
        embd, heads, ff = 128, 2, 192
        m.update({'embedding_length': embd, 'feed_forward_length': ff,
                  'attention.head_count': heads, 'attention.head_count_kv': heads,
                  'attention.key_length': 64, 'attention.value_length': 48,
                  'rope.dimension_count': 16, 'attention.kv_lora_rank': 64})
    if arch == 'chameleon':
        m.update({'vocab_size': 10240})
    if arch == 'graniteswitch':         # the first adapter is not used, the others begin at the tokens 9 and 45 of the text
        m.update({'adapters.count': 3, 'adapters.lora_rank': 8, 'adapters.token_ids_activate': (I32, [0, 101, 16]),
                  'adapters.token_ids_substitute': (I32, [5, 6, 7])})
    if arch == 'hrm_text':
        layers = 6
        m.update({'block_count': layers, 'hrm.layers_per_stack': 1, 'hrm.h_cycles': 2, 'hrm.l_cycles': 2})
    if arch == 'zaya1':
        heads = 4
        m.update({'attention.head_count': heads, 'attention.head_count_kv': 2,
                  'ssm.conv_kernel': 2, 'router_hidden_size': embd, 'expert_used_count': 1})
    if arch in BOTH:
        m.update({'attention.causal': False, 'moe_every_n_layers': 2, 'pooling_type': 1})
        if arch == 'gemma-embedding2':
            m.update({'embedding_length_per_layer_input': embd // 4, 'embedding_length_out': 96, 'attention.key_length_swa': head,
                      'attention.value_length_swa': head})
    if arch in ('rwkv7', 'arwkv7', 'rwkv6', 'rwkv6qwen2'):
        embd, heads, ff = 128, 2, 192
        m.update({'embedding_length': embd, 'feed_forward_length': ff,
                  'attention.head_count': heads, 'attention.head_count_kv': heads,
                  'wkv.head_size': embd // heads, 'token_shift_count': 2 if arch in ('rwkv7', 'rwkv6') else 1,
                  'attention.decay_lora_rank': 16, 'attention.iclr_lora_rank': 16,
                  'attention.value_residual_mix_lora_rank': 16, 'attention.gate_lora_rank': 16,
                  'time_mix_extra_dim': 16, 'time_decay_extra_dim': 16})
    if moe:
        m.update({'expert_feed_forward_length': ff, 'expert_shared_feed_forward_length': ff // 2,
                  'expert_latent_length': ff, 'interleave_moe_layer_step': 2, 'expert_count': 2, 'expert_used_count': 2,
                  'expert_shared_count': 1, 'expert_gating_func': 2, 'expert_group_scale': 1.0, 'experts_per_group': 1})
        if arch in ('deepseek4', 'deepseek41', 'glm5-next'): m['expert_gating_func'] = 4
        if arch == 'flint': m['expert_weights_norm'] = True
        if arch in ('bienenelfe1', 'kolibri1'): m['expert_weights_norm'] = False
        if arch in ('ergo', 'beam'): m.update({'expert_weights_scale': 2.5, 'expert_weights_norm': True})
        if arch == 'maion-coder': m['expert_feed_forward_length'] = [ff, ff // 2, ff, ff]
        if arch == 'nemochonk': m.update({'expert_feed_forward_length': [0, ff], 'expert_weights_scale': 3.16, 'expert_weights_norm': True})
        if arch == 'beam': m.update({'expert_count': 8, 'expert_group_count': 4, 'expert_group_used_count': 2})
        if arch == 'grovemoe': m['expert_group_scale'] = 0.05
        if arch == 'minicpm5_moe': m.update({'expert_weights_scale': 3.66, 'expert_weights_norm': True})
        if arch == 'zaya1': m['expert_used_count'] = 1
        if arch == 'k2-horizon': m.update({'attention.value_expert_count': 2, 'attention.value_expert_used_count': 2})
    return m


# Every row: architecture, then variants.  A variant changes metadata (key=value), makes a
# mixture of experts ("moe"), drops tensors ("-pattern"), or asks for other weight types ("q4_k_m").
# "turned" says that the rows of the matrices were mixed (see src/turn.asm), "rows" gives every matrix
# a scale for each of its rows, "ones" a single one, "experts" one for every expert.
PLAIN = ['', '-bias', '-output.weight -rope']
# some graphs of llama.cpp forget a bias that their files never have
GELU = set('phi2 gpt2 starcoder starcoder2 codeshell falcon bloom mpt gemma4 gemma3n bert nomic-bert-moe jina-bert-v2 jina-bert-v3 gemma-embedding gemma-embedding2 t5 t5encoder'.split())  # llama.cpp uses a rough table (--rough-gelu)
ONLY_PLAIN = ['-bias', '-bias -output.weight -rope']
NO_QKV = ' -attn_q.bias -attn_k.bias -attn_v.bias'
TEXT_VL = ' rope.dimension_sections=[24,20,20,0] rope.freq_base=5000000.0'  # the last pairs do not turn in llama.cpp
TESTS = {
    'llama': PLAIN + ['moe expert_count=5 expert_used_count=3', 'attention.head_count=4 attention.head_count_kv=2 -rope',
                      'rope.scaling.type=linear rope.scaling.factor=4.0 -rope -bias',
                      'rope.scaling.type=yarn rope.scaling.factor=4.0 rope.scaling.original_context_length=64 -rope',
                      'rope.scaling.type=yarn rope.scaling.factor=4.0 rope.scaling.original_context_length=64 rope.scaling.yarn_ext_factor=0.5 -rope',
                      'rope.scaling.type=yarn rope.scaling.factor=4.0 rope.scaling.yarn_ext_factor=0.0 rope.scaling.yarn_attn_factor=1.25 -rope',
                      'turned', 'turned -output.weight -rope', 'turned partly', 'turned plain', 'rows', 'rows -output.weight -rope', 'ones -bias', 'rows moe expert_count=5 expert_used_count=3',
                      'experts moe expert_count=5 expert_used_count=3 -bias', 'ones moe expert_count=5 expert_used_count=3'],
    'internlm2': PLAIN, 'xverse': PLAIN, 'ernie4_5': ONLY_PLAIN, 'qwen': [''], 'mistral3': PLAIN + ['moe', 'attention.temperature_scale=0.1 rope.scaling.original_context_length=16'],
    'qwen2': PLAIN, 'qwen2vl': ['-output.bias', '-bias', '-output.weight -rope'], 'qwen3': PLAIN + ['attention.key_length=64 attention.value_length=64'],
    'qwen3vl': [v + TEXT_VL for v in PLAIN], 'qwen2moe': PLAIN + ['expert_count=5 expert_used_count=3'],
    'qwen3moe': PLAIN + ['expert_count=5 expert_used_count=3', 'turned expert_count=5 expert_used_count=3', 'turned partly expert_count=5 expert_used_count=3 -output.weight rows'], 'qwen3vlmoe': [TEXT_VL],
    'gemma': [''], 'gemma2': ['', 'attn_logit_softcapping=50.0 final_logit_softcapping=30.0'],
    'gemma3': ['', 'final_logit_softcapping=30.0', '-output.weight'],
    'phi2': PLAIN, 'phi3': PLAIN + ['rope.dimension_count=48 -bias', 'rope.scaling.original_context_length=64'], 'phimoe': PLAIN,
    'gpt2': PLAIN, 'starcoder': PLAIN, 'starcoder2': PLAIN, 'codeshell': PLAIN, 'orion': [''],
    'gptneox': ['', 'use_parallel_residual=true', 'rope.dimension_count=20', 'hidden_activation=silu', 'hidden_activation=gelu_fast'],
    'falcon': PLAIN + ['-attn_norm_2'], 'mpt': [v + ' -k_norm' for v in PLAIN], 'baichuan': ['block_count=32', 'block_count=40'], 'refact': ONLY_PLAIN,
    'bloom': PLAIN, 'stablelm': PLAIN + ['-ffn_norm', '-q_norm -k_norm rope.dimension_count=20'], 'plamo': [''],
    'plamo3': ['', '-output.weight'], 'minicpm': PLAIN + ['moe'],
    'minicpm3': [v + 'rope.dimension_count=32 attention.kv_lora_rank=64' for v in ('', '-rope ')],
    'granite': PLAIN + ['moe'], 'granitemoe': PLAIN, 'granite_swa': PLAIN + ['moe expert_count=5 expert_used_count=3', 'attention.rope_pattern=[0,1]'],
    'command-r': PLAIN, 'cohere2': PLAIN, 'cohere2moe': [''], 'dbrx': [''], 'olmo': [''], 'olmo2': [''], 'olmoe': [''],
    'openelm': [''], 'arctic': [''], 'deepseek': [''], 'glm4': PLAIN + ['rope.dimension_sections=[0,0,0,0]'], 'chatglm': PLAIN, 'glm4moe': PLAIN,
    'bitnet': PLAIN, 'jais': [''], 'jais2': [''], 'nemotron': PLAIN, 'exaone': PLAIN,
    'exaone4': ['', 'attention.sliding_window=0'], 'exaone-moe': [''],
    'bailingmoe': PLAIN, 'bailingmoe2': PLAIN, 'dots1': [''], 'arcee': PLAIN, 'afmoe': [''], 'ernie4_5-moe': ONLY_PLAIN,
    'hunyuan-dense': [''], 'hunyuan_vl': [''], 'hunyuan-moe': [''], 'hy_v3': ['-dense_too', '-expert_bias'], 'smollm3': PLAIN, 'gpt-oss': [''],
    'lfm2': ['', '-output.weight', 'attention.sliding_window=0', 'shortconv.l_cache=7'], 'lfm2moe': [''], 'lfm3': ['', '-output.weight -post_attention_norm -post_ffw_norm', 'shortconv.l_cache=7 attention.head_count=[4,0,4] attention.head_count_kv=[2,0,1]', 'attention.head_count=4 attention.head_count_kv=[2,0,2] attention.key_length=128 attention.value_length=128 attention.sliding_window=9'],
    'smallthinker': [''], 'seed_oss': PLAIN, 'apertus': ['-q_norm.bias -k_norm.bias', '-bias'],
    'minimax-m3': [v + NO_QKV for v in ('', 'attention.indexer.top_k=3 attention.indexer.types=[1,1]', 'attention.indexer.types=[1,1] attention.indexer.top_k=5 attention.indexer.local_blocks=2 attention.indexer.block_size=3 expert_count=5 expert_used_count=3 expert_weights_norm=true',
                                        'block_count=3 leading_dense_block_count=0 attention.head_count=4 attention.head_count_kv=2 attention.indexer.head_count=2 attention.indexer.key_length=64 rope.dimension_count=32 '
                                        'attention.indexer.top_k=4 attention.indexer.types=[1,0,1] expert_shared_count=2 expert_weights_scale=2.5',
                                        'attention.indexer.top_k=2 attention.indexer.local_blocks=2 attention.indexer.block_size=5 attention.indexer.types=[1,1]',
                                        'block_count=3 attention.head_count=4 attention.head_count_kv=2 attention.indexer.head_count=2 attention.indexer.key_length=64 rope.dimension_count=32 attention.indexer.top_k=7 '
                                        'attention.indexer.block_size=2 attention.indexer.local_blocks=3 attention.indexer.types=[1,1,1]')],
    'minimax-01': ['', 'block_count=5 full_attention_interval=3 attention.head_count=4 attention.head_count_kv=2 expert_count=5 expert_used_count=3 residual_scale=0.8',
                   'block_count=4 attention.recurrent_layers=[1,0,0,1] rope.dimension_count=32 expert_weights_scale=1.5 -output.weight'],
    'minimax-m2': [''], 'mimo2': [v + ' -attn_q.bias -attn_k.bias -attn_v.bias' for v in ('-dense_too', '-expert_bias')], 'step35': ['-dense_too', '-expert_bias -attn_gate expert_count=5 expert_used_count=3 swiglu_clamp_exp=[0.0,0.5] swiglu_clamp_shexp=[0.0,0.25]', '-dense_too attention.sliding_window=9 rope.freq_base_swa=5000.0 -q_norm -rope'], 'spark2_5': PLAIN, 'maincoder': [''], 'muse-glimmer': [''],
    'mellum': [''], 'pangu-embedded': ['-rope', '-output.weight -rope'], 'llama4': ['', 'expert_count=5 expert_used_count=3', 'attention.sliding_window=8192 rope.freq_base_swa=5000.0', 'attention.rope_pattern=[1,0,0,1]'],
    'deci': PLAIN + ['-rope -attn_output.bias block_count=4 attention.head_count=[2,2,0,2] attention.head_count_kv=[2,0,0,1] feed_forward_length=[384,256,384,192]'], 'grok': ['', '-ffn_gate.weight -ffn_up.weight -ffn_down.weight expert_count=5 expert_used_count=3', 'final_logit_softcapping=20.0 attn_logit_softcapping=2.0 attention.output_scale=0.25'],
    'deepseek2': ['', 'expert_count=5 expert_used_count=3', 'expert_count=8 expert_used_count=3 expert_group_count=4 expert_group_used_count=2', 'expert_count=12 expert_used_count=4 expert_group_count=3 expert_group_used_count=1 expert_weights_scale=2.5 expert_weights_norm=true', 'attention.head_count=3 expert_gating_func=1',
                  'rope.scaling.type=yarn rope.scaling.factor=4.0 rope.scaling.original_context_length=64 rope.scaling.yarn_log_multiplier=0.0707',
                  'attention.key_length_mla=0 attention.value_length_mla=0 attention.key_length=96 attention.value_length=48 attention.head_count=4 attention.head_count_kv=4'],
    # (a cell of 128 tokens needs a long text)
    'deepseek4': ['', 'long', 'long attention.indexer.top_k=9 attention.sliding_window=9 expert_count=5 expert_used_count=3', 'attention.indexer.top_k=3 attention.compress_ratios=[0,4,128,4] attention.indexer.head_count=12',
                  'long rope.scaling.type=yarn rope.scaling.factor=4.0 rope.scaling.original_context_length=64 attention.compress_ratios=[128,0,4,128] swiglu_clamp_exp=[0.0,0.2,0.3,0.1] swiglu_clamp_shexp=[0.1,0.2,0.0,0.3]',
                  'attention.output_group_count=2 attention.output_lora_rank=48 hyper_connection.sinkhorn_iterations=5 expert_weights_scale=2.5 expert_weights_norm=false', 'hash_layer_count=2 expert_count=5 expert_used_count=3'],
    'deepseek41': ['', 'attention.indexer.top_k=9 attention.indexer.head_count=32', 'attention.indexer.top_k=9 attention.indexer.candidate_top_k_blocks=4',
                   'long attention.indexer.top_k=16 attention.indexer.candidate_source_layer=2 attention.compress_ratios=[2,2,2,2,2,2] attention.kv_source_layers=[0,2,4] attention.indexer.source_layers=[0,1,2,4,5] attention.indexer.candidate_top_k_blocks=7 attention.indexer.candidate_block_size=3 attention.sliding_window=9',
                   'rope.scaling.type=yarn rope.scaling.factor=4.0 rope.scaling.original_context_length=64 attention.indexer.candidate_source_layer=-1 attention.indexer.top_k=5 swiglu_clamp_exp=0.2 expert_count=5 expert_used_count=3',
                   'expert_used_count=1 no:ple.layers attention.output_group_count=4 attention.compress_ratios=[1,1,1,0,2,2] attention.kv_source_layers=[0,4] attention.indexer.source_layers=[0,1,4]'],
    'mistral4': ['', 'attention.temperature_scale=0.1 attention.temperature_length=16',
                 'rope.scaling.type=yarn rope.scaling.factor=4.0 rope.scaling.original_context_length=64 rope.scaling.yarn_log_multiplier=0.0707'],
    'qwen35': [v + TEXT_VL for v in ('', 'joined', '-output.weight', 'full_attention_interval=3 block_count=3 ssm.time_step_rank=4 ssm.state_size=64',
                                         'turned', 'turned grouped joined -output.weight', 'turned grouped full_attention_interval=3 block_count=3 ssm.time_step_rank=8 ssm.group_count=2 ssm.state_size=32')],
    'qwen4exp': ['', 'turned grouped -output.weight', '-output.weight joined', 'attention.indexer.top_k=512', 'attention.indexer.top_k=64 joined', 'ple.layers=[0] ple.conv_kernel=2 ple.ngram_size=2 ple.heads_per_ngram=4',
                 'hyper_connection.count=2 hyper_connection.low_rank=16 expert_count=5 expert_used_count=3 ssm.time_step_rank=4 ssm.state_size=64'],
    'qwen35moe': [TEXT_VL, TEXT_VL + ' joined', TEXT_VL + ' turned grouped expert_count=5 expert_used_count=3', TEXT_VL + ' turned partly -output.weight joined experts'], 'qwen3next': ['-ssm_in', '-attn_qkv -attn_gate', '-ssm_in ssm.time_step_rank=8 ssm.state_size=32'],
    'gemma4': ['', 'final_logit_softcapping=30.0 scales', '-attn_v', 'moe expert_count=5 expert_used_count=3 scales',
               'block_count=10 attention.shared_kv_layers=5 attention.sliding_window_pattern=[true,true,true,true,false,true,true,true,true,false]',
               'embedding_length_per_layer_input=0 attention.key_length_swa=32 attention.value_length_swa=32 rope.dimension_count_swa=32'], 'gemma3n': [v + NO_QKV for v in ('', 'block_count=3', 'rope.freq_base=1000000.0 block_count=5', 'attention.sliding_window=9 attention.head_count=2 attention.head_count_kv=1 block_count=5',
                                    'attention.sliding_window=9 attention.head_count=2 attention.head_count_kv=1 block_count=23', 'block_count=11 -output.weight')],
    'deepseek32': ['', 'attention.indexer.top_k=16', 'attention.indexer.head_count=24 attention.indexer.key_length=64 attention.indexer.top_k=5 expert_count=5 expert_used_count=3',
                   'attention.indexer.top_k=16 attention.head_count=2 rope.scaling.type=yarn rope.scaling.factor=4.0 rope.scaling.original_context_length=64 rope.scaling.yarn_log_multiplier=0.1'],
    'mistral-large4': ['', 'attention.indexer.top_k=16', 'attention.indexer.top_k=9 block_count=6 attention.head_count=3 attention.head_count_kv=1 attention.rope_pattern=[0,1,1,0,1,0] '
                       'attention.indexer.types=[1,1,0,0,1,0] attention.kv_source_map=[0,1,1,0,1,0] attention.indexer.head_count=24 attention.key_length_mla=128 attention.value_length_mla=80 '
                       'attention.kv_lora_rank=256 attention.key_length=320 attention.value_length=256 expert_count=5 expert_used_count=3 expert_weights_scale=2.5 final_logit_softcapping=0.0',
                       'attention.indexer.top_k=12 rope.scaling.type=yarn rope.scaling.factor=8.0 rope.scaling.original_context_length=64 rope.scaling.yarn_log_multiplier=1.0'],
    'dots3note': ['', 'attention.indexer.top_k=16 rope.freq_base_swa=5000.0', 'block_count=4 attention.head_count=[2,1,3,1] attention.head_count_kv=1 attention.sliding_window_pattern=[0,1,0,1] '
                  'attention.indexer.types=[1,0,1,0] attention.indexer.top_k=9 attention.indexer.head_count=24 attention.indexer.key_length=64 attention.sliding_window=7 attention.kv_lora_rank_swa=256 '
                  'attention.key_length_swa=320 attention.value_length_swa=256 attention.key_length_mla_swa=96 attention.value_length_mla_swa=80 expert_count=5 expert_used_count=3 expert_weights_scale=2.5',
                  'attention.indexer.top_k=16 -output.weight rope.freq_base_swa=5000.0'],
    'glm-dsa': ['', 'attention.indexer.top_k=16', 'context_length=1048576 block_count=8 attention.indexer.head_count=32 attention.indexer.top_k=16',
                'attention.indexer.top_k=7 block_count=4 attention.indexer.types=[1,0,1,0]'],
    'inkling2': ['', 'attention.head_count_kv=2 expert_count=5 expert_used_count=3', 'attention.sliding_window_pattern=[false,true,true,true,true,false] attn_res.block_size=3 attention.relative_length=4',
                 'attention.relative_extent=300 attention.sliding_window=9 shortconv.l_cache=2', 'expert_count=5 expert_used_count=3 experts', 'block_count=1 attention.sliding_window_pattern=[false] attn_res.block_size=1', '-exp_probs_b'],
    'inkling2_loop': ['', 'loop.count=3 attention.head_count_kv=1 attn_res.block_size=1', 'loop.start=1 loop.end=5 loop.count=3 attn_res.block_size=1 attention.sliding_window_pattern=[true,true,false,true,false,true]',
                      'loop.end=6 loop.count=4 expert_count=5 expert_used_count=3 experts', 'loop.start=3 loop.end=6 attn_res.block_size=3 loop.gate_rank=32'],
    'mamba': ['ssm.state_size=16', 'ssm.state_size=16 ssm.dt_b_c_rms=true'], 'mamba2': ['', '-output.weight', 'ssm.time_step_rank=8 ssm.group_count=1'],
    'jamba': ['ssm.state_size=16', 'ssm.state_size=16 moe expert_count=5 expert_used_count=3'], 'falcon-h1': ['-rope -attn_output.bias', '-rope -attn_output.bias ssm.time_step_rank=8'],
    'granitehybrid': ['', 'moe expert_count=5 expert_used_count=3', 'rope.scaling.finetuned=false'], 'nemotron_h': [''],
    'minicpm5_moe': PLAIN + ['expert_count=5 expert_used_count=3', '-gate.weight'], 'flint': PLAIN + ['expert_count=5 expert_used_count=3', 'attention.sliding_window=9 attention.rope_pattern=[1,1]'],
    'aion': PLAIN + ['rope.scaling.type=none', 'attention.sliding_window=9 attention.sliding_window_pattern=[0,1,1,0]'],
    'laguna': ['', 'expert_count=5 expert_used_count=3 block_count=5 attention.head_count=[2,1,2,1,2] attention.head_count_kv=1'],
    'nanbeige': PLAIN + ['num_loops=2', 'num_loops=3 skip_loop_final_norm=true -output.weight', 'num_loops=2 block_count=3 attention.head_count_kv=1 -rope'],
    'k2-horizon': PLAIN + ['moe', 'moe expert_count=5 expert_used_count=3 attention.value_expert_count=4 attention.value_expert_used_count=2 expert_weights_norm=true expert_weights_scale=1.5',
                           '-attn_gate -q_norm -k_norm attention.group_norm_groups=4', 'moe attention.value_expert_count=0 attention.value_expert_used_count=0 attention.head_count=4 attention.head_count_kv=2 -attn_v_gate.bias'],
    'bailingmoe3': [v + NO_QKV for v in ('', 'expert_count=8 expert_used_count=3 expert_group_count=4 expert_group_used_count=2 expert_weights_norm=true expert_weights_scale=2.5',
                                         'block_count=4 attention.head_count=2 attention.head_count_kv=[0,0,1,0] kda.head_dim=48 kda.gate_lower_bound=-3.0 ssm.conv_kernel=3 swiglu_clamp_exp=0.5 swiglu_clamp_shexp=0.25')],
    'kimi-linear': [v + NO_QKV for v in ('', 'expert_count=5 expert_used_count=3 expert_weights_scale=2.446',
                                         'block_count=4 attention.head_count=2 attention.head_count_kv=[0,0,1,0] kda.head_dim=48 ssm.conv_kernel=2')],
    'kimi-k3': [v + NO_QKV for v in ('', 'expert_count=5 expert_used_count=3 expert_weights_scale=2.5 expert_weights_norm=true attn_res.block_size=1',
                                     'block_count=7 attn_res.block_size=3 attention.head_count=2 attention.head_count_kv=[0,0,1,0,0,1,0] kda.head_dim=48 ssm.conv_kernel=3 kda.gate_lower_bound=-3.0 activation.situ_linear_beta=0.0 '
                                     'expert_latent_length=64', 'attn_res.block_size=1 block_count=3 attention.head_count=3 attention.head_count_kv=[1,0,1] kda.head_dim=32 kda.gate_lower_bound=-inf expert_shared_count=0 -attn_gate',
                                     'attn_res.block_size=0 activation.situ_beta=0.5 activation.situ_linear_beta=0.7')],
    'kimi-k31': [v + NO_QKV for v in ('', 'attention.indexer.top_k=16', 'attention.indexer.top_k=5 attention.indexer.head_count=24 attention.indexer.key_length=48 expert_count=5 expert_used_count=3 attn_res.block_size=1',
                                      'block_count=7 attn_res.block_size=2 attention.head_count=2 attention.head_count_kv=[0,1,0,1,1,0,1] attention.indexer.types=[1,1,0,0,1,0,0] attention.indexer.top_k=9 kda.head_dim=32')],   # (equal tokens have equal keys in a first layer)
    'raon1': [v + NO_QKV for v in ('', 'expert_count=5 expert_used_count=3 hyper_connection.count=3 hyper_connection.magnitude=1.5',
                                   'block_count=4 attention.head_count=2 attention.head_count_kv=[0,0,1,0] kda.head_dim=64 kda.gate_lower_bound=-3.0 ssm.time_step_rank=24 '
                                   'expert_count=5 expert_used_count=3 expert_weights_scale=2.5 leading_dense_block_count=0',
                                   'hyper_connection.count=2 attention.head_count=3 kda.head_dim=16 expert_weights_norm=false', 'hyper_connection.count=8 ssm.time_step_rank=20',
                                   'kda.gate_lower_bound=-inf expert_shared_count=0')],
    'glm5-next': [v + NO_QKV for v in ('', 'attention.indexer.top_k=8 attention.indexer.head_count=12 attention.indexer.key_length=48 expert_count=5 expert_used_count=3 expert_weights_scale=2.5',
                                       'block_count=6 attention.head_count=4 attention.head_count_kv=[1,0,1,1,0,1] attention.indexer.types=[1,0,0,1,1,0] attention.indexer.top_k=9 attention.indexer.kpool=3 swiglu_clamp_exp=0.2 kda.head_dim=32',
                                       'attention.head_count=3 attention.head_count_kv=[0,1] attention.indexer.kpool=7 attention.indexer.top_k=21 kda.gate_lower_bound=-inf hyper_connection.sinkhorn_iterations=4 expert_weights_norm=false '
                                       'expert_gating_func=2 swiglu_clamp_exp=[0.0,0.3] swiglu_clamp_shexp=[0.2,0.1] kda.head_dim=48 ssm.conv_kernel=3')],
    'hy_v4': ['', 'attention.indexer.top_k=16', 'attention.indexer.top_k=0', 'block_count=5 attention.indexer.top_k=9 attention.indexer.types=[1,0,0,1,0] attention.indexer.head_count=24 attention.head_count=3 '
              'expert_count=5 expert_used_count=3 expert_weights_scale=2.5 expert_weights_norm=false swiglu_clamp_exp=0.5 hyper_connection.count=3 hyper_connection.magnitude=1.5 hyper_connection.epsilon=0.01',
              'attention.indexer.top_k=16 -exp_probs_b leading_dense_block_count=0 rope.scaling.type=yarn rope.scaling.factor=8.0 rope.scaling.original_context_length=64'],
    'hy_v4_flash': ['', 'attention.indexer.top_k=16 attention.indexer.head_count=24', 'attention.indexer.top_k=12 -ple attention.indexer.head_count=24',   # with few small queries many blocks have the score 0
                    'attention.indexer.top_k=20 attention.indexer.head_count=16 ple.layers=[0,3] ple.layer_multipliers=[3,5,7,11,13,17] ple.head_offsets=[0,7,18,31,0,5,12,23] ple.head_vocab_sizes=[7,11,13,17,5,7,11,13] '
                    'engram.token_map=[' + ','.join('-1' if i % 5 == 2 else str(i * 7 % 128) for i in range(128)) + ']',
                    'block_count=5 attention.sliding_window_pattern=[0,1,1,0,0] attention.indexer.types=[1,0,0,1,1] attention.head_count=[3,2,4,1,2] attention.sliding_window=7 attention.indexer.kpool=3 attention.indexer.top_k=9 attention.indexer.head_count=24 '
                    'attention.indexer.key_length=80 expert_count=5 expert_used_count=3 expert_weights_scale=2.5 swiglu_clamp_exp=0.5 hyper_connection.count=3 hyper_connection.magnitude=1.5 hyper_connection.epsilon=0.01 '
                    'rope.freq_base_swa=5000.0 -exp_probs_b expert_latent_length=0'],
    'cogvlm': ['', '-output.weight rope.freq_base=500.0 rope.scaling.type=yarn rope.scaling.factor=4.0 rope.scaling.original_context_length=64', 'attention.head_count=4 attention.head_count_kv=4 attention.layer_norm_rms_epsilon=0.1 -rope', 'attention.head_count=16 attention.head_count_kv=16'],
    'deepseek2-ocr': ['', 'expert_count=5 expert_used_count=3 expert_weights_scale=2.5 expert_weights_norm=true', '-output.weight -exp_probs_b leading_dense_block_count=0 attention.head_count=4 attention.head_count_kv=4', 'expert_gating_func=1 expert_count=5 expert_used_count=2 block_count=3 leading_dense_block_count=2'],
    'sensenova_u1': ['', '-output.weight attention.head_count=4 attention.head_count_kv=2 rope.freq_base=5000000.0', 'attention.key_length=96 attention.value_length=96 attention.layer_norm_rms_epsilon=0.1', 'attention.key_length=32 attention.value_length=32 attention.head_count=4 attention.head_count_kv=1 rope.scaling.type=linear rope.scaling.factor=4.0'],
    't5': ['', '-output.weight -ffn_gate', 'attention.head_count=4 attention.head_count_kv=4 attention.relative_buckets_count=32',
           'block_count=4 decoder_block_count=2 decoder_start_token_id=5', 'block_count=3 decoder_block_count=1 -enc.blk.1.attn_rel_b -dec.blk.1.attn_rel_b',
           'attention.key_length=64 attention.value_length=64 attention.head_count=3 attention.head_count_kv=3 attention.relative_buckets_count=20'],
    't5encoder': ['pool=none', 'pool=mean -ffn_gate', 'pool=last attention.head_count=4 attention.head_count_kv=4 attention.relative_buckets_count=16',
                  'pool=none block_count=3 -enc.blk.2.attn_rel_b'],
    'dream': ['-output.bias', '-output.bias -output.weight attention.head_count=4 attention.head_count_kv=2 rope.freq_base=1000000.0', '-output.bias rope.scaling.type=linear rope.scaling.factor=4.0'],
    'llada': ['-bias', '-bias -output.weight attention.head_count=4 attention.head_count_kv=2 rope.scaling.type=linear rope.scaling.factor=4.0', '-bias attention.key_length=64 attention.value_length=64'],
    'llada-moe': ['', 'expert_count=5 expert_used_count=3 attention.head_count=4 attention.head_count_kv=2'],
    'rnd1': ['', 'expert_count=5 expert_used_count=3 -output.weight', 'expert_count=4 expert_used_count=1 attention.key_length=64 attention.value_length=64'],
    'clover_moe': ['', 'expert_count=5 expert_used_count=3 attention.layer_norm_rms_epsilon=0.1', '-output.weight', 'expert_shared_count=0 attention.head_count=4 attention.head_count_kv=2 ssm.time_step_rank=4 ssm.inner_size=512 ssm.group_count=4 block_count=3 attention.recurrent_layers=[1,0,1]'],
    'metis16': ['', 'attention.head_count=4 attention.head_count_kv=[0,2,0,2] ssm.norm_epsilon=0.1 metis.continuation_logit_limit=0.25', 'metis.pass_count=1', 'block_count=8 metis.pass_count=2 attention.head_count_kv=[1,1,0,0,1,1,0,0]',
                'block_count=6 metis.pass_count=3 attention.head_count_kv=[0,1,0,1,0,1] hyper_connection.count=3 metis.memory_length=32 metis.route_length=48 expert_count=6 expert_used_count=3 ssm.group_count=1 attention.pass_lora_rank=16'],
    'xing4_0': ['', 'expert_count=5 expert_used_count=3 expert_weights_scale=2.5 expert_weights_norm=true attention.head_count=3 hyper_connection.sinkhorn_iterations=1',
                'rope.scaling.type=yarn rope.scaling.factor=4.0 rope.scaling.original_context_length=64 rope.scaling.yarn_log_multiplier=0.0707 expert_gating_func=1 -output.weight',
                'hyper_connection.sinkhorn_iterations=3 hyper_connection.epsilon=0.01 attention.layer_norm_rms_epsilon=0.001 leading_dense_block_count=0 -exp_probs_b'],
    'maion-coder': ['', 'interleave_moe_layer_step=1 expert_count=5 expert_used_count=3', 'attention.sliding_window=9'],
    'maple': ['', 'expert_count=5 expert_used_count=3 swiglu_clamp_exp=[0.0,0.25] rope.freq_base_swa=5000.0', 'attention.sliding_window=9'],
    'bienenelfe1': ['', 'expert_count=5 expert_used_count=3 expert_weights_norm=true', 'expert_count=5 expert_used_count=2 expert_gating_func=1 attention.sliding_window=9'],
    'kolibri1': ['', 'expert_count=5 expert_used_count=3 expert_weights_norm=true'],
    'ergo': ['', 'expert_count=5 expert_used_count=3 expert_weights_norm=false attention.sliding_window=9', 'leading_dense_block_count=0 attention.sliding_window_pattern=4 block_count=5 attention.head_count_kv=1'],
    'beam': ['', 'expert_count=5 expert_used_count=3 expert_group_count=1 expert_group_used_count=1 attention.temperature_scale=0.5 attention.temperature_length=16 final_logit_softcapping=20.0',
             'attention.sliding_window=9 attention.sliding_window_pattern=[1,0,0,1] rope.freq_base_swa=5000.0'],
    'ricursive': ['', '-attn_gate -attn_vres_lambda', 'attention.sliding_window=9 attention.head_count_kv=1 swiglu_clamp=0.5', '-attn_gate block_count=5 attention.sliding_window_pattern=5 rope.freq_base_swa=5000.0 swiglu_clamp=0.25'],
    'domynedge': ['', 'attention.sliding_window=9 attention.rope_pattern=[1,0] attention.head_count_kv=1'],
    'talkie': ['', 'logit_scale=0.5 attention.head_count=4 attention.head_count_kv=4 attention.key_length=32 attention.value_length=32'],
    'grovemoe': ['', 'expert_count=6 expert_used_count=3 experts_per_group=2 expert_group_scale=0.5', 'expert_count=6 expert_used_count=4 experts_per_group=3 expert_group_scale=0.05'],
    'quark': ['', 'attention.head_count=4 attention.head_count_kv=[4,2,1,2] shortconv.l_cache=5 attention.sliding_window=9', 'attention.sliding_window_pattern=[0,1,0,1] -rope', '-output.weight attention.sliding_window_pattern=4'],
    'limite': ['', 'attention.head_count_kv=1 -attn_gate final_logit_sigmoid_capping=[0.0,0.0,0.0]', 'attention.head_count_kv=4 -attn_xsa_alpha -attn_ve_gate attention.sliding_window=9',
               'mudd.tap_count=4 mudd.tap_indices=[-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,0,1,2,3]', 'mudd.tap_count=1 mudd.tap_indices=[-1,1,0,2]', '-attn_xsa_alpha mudd.tap_count=0'],
    'muse-spark': ['', 'expert_count=5 expert_used_count=3 expert_weights_scale=1.5 logit_scale=0.5 post_norm_epsilon=0.1', 'attention.sliding_window=9 attention.sliding_window_pattern=[1,1] attention.head_count_kv=1'],
    'nemochonk': ['', 'attention.indexer.top_k=16', 'attention.indexer.top_k=5 attention.indexer.head_count=24 attention.indexer.key_length=48 router_bias_space=score expert_count=5 expert_used_count=3',
                  'block_count=4 attention.head_count=4 attention.head_count_kv=[0,1,1,0] feed_forward_length=[0,384,0,256] expert_feed_forward_length=[0,0,192,0] attention.indexer.top_k=40 '
                  'ssm.decay_min=-0.5 ssm.time_step_rank=3 ssm.group_count=3 ssm.inner_size=192 expert_count=5 expert_used_count=3'],
    'nemotron_h_moe': ['moe expert_count=5 expert_used_count=3', 'moe expert_count=5 expert_used_count=3 moe_latent_size=64 expert_weights_norm=true expert_weights_scale=2.5'],
    'plamo2': ['', '-output.weight', 'ssm.time_step_rank=4', 'block_count=3 attention.head_count=[4,0,2] attention.head_count_kv=[2,0,1] attention.key_length=64 attention.value_length=64'],
    'rwkv7': ['', 'wkv.head_size=32 block_count=3'],
    'arwkv7': ['', '-time_mix_ln', 'block_count=3 wkv.head_size=32'],
    'rwkv6': ['', 'rescale_every_n_layers=2 block_count=4', '-time_mix_lerp_fused'],
    'rwkv6qwen2': ['-time_mix_first', '-time_mix_first attention.head_count=4 attention.head_count_kv=2 wkv.head_size=32', '-time_mix_first -time_mix_key.bias -time_mix_value.bias -time_mix_receptance.bias'],
    'plm': ['', 'rope.dimension_count=32 attention.kv_lora_rank=32'],
    'chameleon': ['', 'swin_norm=true', '-attn_q_norm.bias -attn_k_norm.bias -output.weight'],
    'graniteswitch': ['', '-output.weight', 'embedding_scale=12.0 attention.scale=0.02 residual_scale=0.22 logit_scale=8.0', 'adapters.lora_rank=5 adapters.router_gain=1.5'],
    'hrm_text': ['', '-output.weight', 'hrm.layers_per_stack=2 hrm.h_cycles=2 hrm.l_cycles=1 block_count=8 embedding_scale=1.5'],
    'zaya1': ['', '-output.weight', 'expert_count=4 block_count=3', 'expert_count=1 block_count=6',
              'attention.head_count=6 attention.key_length=48 attention.value_length=48 rope.dimension_count=48', 'rope.dimension_count=64 expert_feed_forward_length=48'],
}
TESTS.update({
    'bert': ['pool=none', 'pool=mean', 'pool=cls -token_types', 'pool=last', 'pool=rank cls labels:1 labelbias:1 -dense_2', 'pool=rank labels:3 -dense_2',
             'pool=none' + NO_QKV + ' -attn_output.bias -ffn_up.bias -ffn_down.bias', 'pool=mean dense2:64 attention.head_count=4'],
    'nomic-bert': [w + ' -ffn_up.bias -ffn_down.bias' for w in ('pool=none', 'pool=mean -token_types', 'pool=none rope.scaling.type=linear rope.scaling.factor=4.0')],
    'nomic-bert-moe': ['moe pool=none', 'moe expert_count=5 expert_used_count=3 block_count=4 pool=mean'],
    'jina-bert-v2': ['pool=none', 'pool=none -attn_norm_2', 'pool=mean -ffn_gate', 'pool=none glu -ffn_up.bias', 'pool=none attention.head_count=6 embedding_length=192 -q_norm -k_norm',
                     'pool=rank cls:1'],
    'jina-bert-v3': ['pool=none', 'pool=mean -token_types'],
    'neo-bert': ['pool=none', 'pool=rank cls labels:2', 'pool=cls attention.head_count=4 attention.head_count_kv=2'],
    'modern-bert': ['pool=none block_count=5 attention.sliding_window_pattern=3', 'pool=none attention.sliding_window=0', 'pool=mean hidden_activation=swiglu -blk.0.attn_norm',
                    'pool=none hidden_activation=gelu_pytorch_tanh attention.sliding_window=7 rope.freq_base_swa=500.0', 'pool=rank clsbare clsnorm labels:1 labelbias:1',
                    'pool=rank clsbare labels:3 classifier.pooling_type=2 classifier.activation=silu'],
    'eurobert': ['pool=none', 'pool=mean attention.head_count=4 attention.head_count_kv=1'],
    'llama-embed': ['pool=none', 'pool=mean moe expert_count=5 expert_used_count=3', 'pool=last -output.weight -rope'],
    'gemma-embedding': ['pool=none block_count=7 attention.sliding_window_pattern=3', 'pool=mean dense2:128 dense3:128 attention.sliding_window=20', 'pool=mean -output.weight'],
    'gemma-embedding2': ['pool=none block_count=7 attention.sliding_window_pattern=3 attention.sliding_window=20', 'pool=mean'],
    'qwen2': TESTS['qwen2'] + ['pool=none attention.causal=false', 'pool=mean attention.causal=false'],
})
for arch, variants in {         # vectors for whole texts: how they are made, and the matrices that come after that
    'llama': ['pool=none', 'pool=mean', 'pool=cls', 'pool=last -output.weight'],
    'qwen3': ['pool=none', 'pool=mean', 'pool=cls', 'pool=last', 'pool=rank labels:2 -dense_2', 'pool=rank labels:3 -output.weight -dense_2',
              'pool=last dense2:64 dense2bias:64', 'pool=mean dense2:320', 'pool=none dense2:48', 'pool=last -dense_2'],
    'qwen3vl': [w + TEXT_VL for w in ('pool=last', 'pool=rank labels:2')], 'gemma3': ['pool=mean'],
    'lfm2': ['pool=cls dense2:33 dense2bias:33', 'pool=mean', 'pool=none attention.causal=false', 'pool=none attention.causal=false shortconv.l_cache=7 attention.sliding_window=0'], 'mamba2': ['pool=mean', 'pool=cls'], 'gpt2': ['pool=last', 'pool=mean'],
    'qwen35': [w + TEXT_VL for w in ('pool=last', 'pool=mean -cls.output', 'pool=none labels:40')], 'gemma4': ['pool=mean'],
}.items(): TESTS[arch] = TESTS[arch] + variants
FILES = {'q4_0': 2, 'q4_1': 3, 'q8_0': 7, 'q5_0': 8, 'q5_1': 9, 'q2_k': 10, 'q3_k_m': 12, 'q4_k_m': 15, 'q5_k_m': 17,
         'q6_k': 18, 'iq4_nl': 25, 'iq4_xs': 30, 'iq3_s': 26, 'iq2_xs': 20, 'iq1_s': 24, 'tq1_0': 36, 'tq2_0': 37}
# sizes that are no multiple of what a processor takes at once, as small models have them (312 = 12 heads of 26)
for arch, words in {'llama': 'moe', 'qwen2': '', 'olmo2': '', 'mpt': '-k_norm', 'gpt2': '', 'bitnet': '', 'grovemoe': '', 'spark2_5': '', 'laguna': '', 'muse-spark': '',
                    'chatglm': '', 'gemma2': '', 'dbrx': '', 'graniteswitch': '', 'chameleon': '', 'bert': 'pool=mean', 'jina-bert-v2': 'pool=mean',
                    'nomic-bert': 'pool=mean -ffn_up.bias -ffn_down.bias'}.items():
    TESTS[arch] = TESTS[arch] + [f'{words} {sizes} feed_forward_length=500'.strip() for sizes in (
        'embedding_length=300 attention.head_count=6 attention.head_count_kv=6 rope.dimension_count=50',
        'embedding_length=312 attention.head_count=12 attention.head_count_kv=12 rope.dimension_count=26')]


def value(s):
    if s in ('true', 'false'): return s == 'true'
    if s.startswith('['):
        items = [value(x) for x in s[1:-1].split(',')]
        return (I32, items) if type(items[0]) is int and min(items) < 0 else items
    try: return int(s)
    except ValueError: pass
    try: return float(s)
    except ValueError: return s


def joined(tensors):
    """newer files have the rows of two matrices with the same input in one tensor"""
    pairs = {'attn_qkv': ('attn_gate', 'attn_qkv_gate'), 'ssm_beta': ('ssm_alpha', 'ssm_beta_alpha'),
             'hc_attn_down': ('hc_attn_inject', 'hc_attn_down_inject'), 'hc_ffn_down': ('hc_ffn_inject', 'hc_ffn_down_inject')}
    known, gone, out = {t[0]: t for t in tensors}, set(), []
    for name, dims, kind, data in tensors:
        layer, _, part = name.removesuffix('.weight').rpartition('.')
        other = known.get(f'{layer}.{pairs[part][0]}.weight') if part in pairs else None
        if other:
            gone.add(other[0])
            name, dims, data = f'{layer}.{pairs[part][1]}.weight', (dims[0], dims[1] + other[1][1]), data + other[3]
        out.append((name, dims, kind, data))
    return [t for t in out if t[0] not in gone]


def glued(tensors):
    """gate and up of a feed forward network in one matrix"""
    known = {t[0]: t for t in tensors}
    return [(n, (d[0], 2 * d[1]), k, known[n.replace('ffn_up', 'ffn_gate')][3] + data) if n.endswith('ffn_up.weight') else (n, d, k, data)
            for n, d, k, data in tensors if not n.endswith('ffn_gate.weight')]


def headed(m, arch, tensors, words):
    """what models for vectors have behind the last layer: matrices of random numbers"""
    rng, embd = random.Random(3), next(t[1][0] for t in tensors if t[0] == 'token_embd.weight')
    new = {w.split(':')[0] for w in words}
    out = [t for t in tensors if not (new & {'cls', 'clsbare', 'labels'} and t[0].startswith('cls.') or 'dense2' in new and t[0].startswith('dense_'))]
    def add(name, *dims):
        n = dims[0] * (dims[1] if len(dims) > 1 else 1)
        out.append((name, dims, 0, struct.pack(f'<{n}f', *(rng.gauss(0, 1 / dims[0] ** 0.5) for _ in range(n)))))
    for w in words:
        name, _, n = w.partition(':')
        if name == 'cls': add('cls.weight', embd, int(n or embd)); add('cls.bias', int(n or embd))
        if name == 'clsbare': add('cls.weight', embd, embd)
        if name == 'clsnorm': add('cls.norm.weight', embd)
        if name == 'labels': add('cls.output.weight', embd, int(n)); m[arch + '.embedding_length_out'] = int(n) if arch == 'qwen35' else embd; m[arch + '.classifier.output_labels'] = [f'label{i}' for i in range(int(n))]
        if name == 'labelbias': add('cls.output.bias', int(n))
        if name == 'dense2': add('dense_2.weight', embd, int(n)); m[arch + '.embedding_length_out'] = m[arch + '.dense_2_feat_out'] = int(n)
        if name == 'dense2bias': add('dense_2.bias', int(n))
        if name == 'dense3': add('dense_3.weight', int(n), embd); m[arch + '.dense_3_feat_in'] = int(n); m[arch + '.embedding_length_out'] = embd
    return m, out


# what an adapter does not change: tables, and what is no multiplication with a vector
NOT_ADAPTED = r'norm|position_embd|token_types|rope|rel_b|tid2eid|conv|_ape|per_layer_token_embd|altup_proj|_clip'
FOLDED = re.compile(r'^(output|blk\.\d+\.(attn_(q|k|v|qkv|gate|qkv_gate|output)|ffn_(gate|up|down|gate_up)(_exps|_shexp)?|ssm_out|shortconv\.(in|out)_proj))\.weight$')


def turned(m, tensors, words):
    """matrices whose rows were mixed: that is written in the metadata, the weights are random anyway"""
    rng, key = random.Random(1), 'prism.hadamard.'
    names = [t[0] for t in tensors if FOLDED.match(t[0]) and not ('partly' in words and re.search(r'attn_k\.|ffn_up\.|ffn_gate_shexp|ffn_down_exps', t[0]))]
    widths = sorted({t[1][0] for t in tensors if t[0] in names + ['token_embd.weight']})
    tied = not any(t[0] == 'output.weight' for t in tensors)
    new = {'version': 2 if tied else 1, 'block_size': 64 if 'partly' in words else 32, 'transform': 'normalized-sylvester-walsh-hadamard',
           'axis': 'input-last-dimension', 'sign_mode': 'identity' if 'plain' in words else 'explicit', 'weight_names': names,
           'inverse_weight_names': ['token_embd.weight']}
    if 'plain' not in words: new.update(sign_widths=(I32, widths), sign_values=(I32, [rng.choice((1, -1)) for _ in range(sum(widths))]))
    if tied: new['tied_output'] = True
    if 'grouped' in words: new['gdn_v_grouped'] = True
    return {**m, **{key + k: v for k, v in new.items()}}


def scaled(tensors, words):
    rng, out = random.Random(2), []
    for t in tensors:
        out.append(t)
        name, dims = t[0], t[1]
        if not FOLDED.match(name): continue
        size = [1] if 'ones' in words else [dims[2] if len(dims) > 2 else 1] if 'experts' in words else dims[1:]
        n = size[0] * (size[1] if len(size) > 1 else 1)
        out.append((name.removesuffix('weight') + 'scale', size, 0, struct.pack(f'<{n}f', *(rng.uniform(0.5, 1.5) for _ in range(n)))))
    return out


def adapter(path, arch, words):
    """An adapter for every matrix of the model: path.lora, and the model with all of them added to its weights: path.full"""
    import numpy as np
    rng, rank, alpha = np.random.default_rng(5), 3, 4.0
    meta, tensors = read_gguf(path)
    pairs, full = [], []
    for name, dims, kind, data in tensors:
        if kind == 0 and min(dims[:2]) > 1 and name.endswith('.weight') and not re.search(NOT_ADAPTED, name) and not ('turned' in words and re.search(r'^token_embd|_exps', name)):
            w = np.frombuffer(data, np.float32).reshape(-1, dims[1], dims[0])
            a = rng.standard_normal((len(w), rank, dims[0])).astype(np.float32) * 0.3
            b = rng.standard_normal((len(w), dims[1], rank)).astype(np.float32) * float(np.std(w)) * 0.5
            data = (w + alpha / rank * (b @ a)).astype(np.float32).tobytes()
            if name == 'token_embd.weight': a, b = b, a.transpose(0, 2, 1)
            more = dims[2:]
            pairs += [(name + '.lora_a', [a.shape[2], a.shape[1], *more], 0, a.tobytes()), (name + '.lora_b', [b.shape[2], b.shape[1], *more], 0, b.tobytes())]
        full.append((name, dims, kind, data))
    write_gguf(path + '.lora', {'general.type': 'adapter', 'general.architecture': arch, 'adapter.type': 'lora', 'adapter.lora.alpha': alpha}, pairs)
    write_gguf(path + '.full', meta, full)


def make(args, arch, variant, path):
    words = variant.split()
    moe = arch in MOE or 'moe' in words
    m = {('' if k.startswith('xielu') else arch + '.') + k: v for k, v in meta(arch, moe).items()}
    drops, kind = [], None
    for w in words:
        if w.startswith('-'): drops.append(w[1:])
        elif w.startswith('pool='): pass
        elif w.startswith('no:'): del m[f'{arch}.{w[3:]}']
        elif '=' in w:
            k, v = w.split('=', 1); was, new = m.get(arch + '.' + k), value(v)
            m[arch + '.' + k] = (was[0], new) if isinstance(was, tuple) and isinstance(new, list) else new    # (the type stays)
        elif w in FILES: kind = w
    for k, v in m.items():
        if k.endswith('candidate_source_layer'): m[k] = struct.pack('<Ii', I32, v)
    n = m.get(arch + '.vocab_size_unpadded', m[arch + '.vocab_size'])
    m = {'general.architecture': arch, **m, 'tokenizer.ggml.model': 'test',
         'tokenizer.ggml.tokens': [f'tok_{i}' for i in range(n)], 'tokenizer.ggml.scores': [0.0] * n}
    if arch in BOTH: m['tokenizer.ggml.token_type_count'] = 2
    if arch in DIFFUSE: m['tokenizer.ggml.mask_token_id'] = 127
    if arch != 'plamo2': m = {k: v for k, v in m.items() if v != 0 or not k.endswith('group_count')}
    write_gguf(path + '.meta', m, [])
    run([args.tiny, path + '.meta', path, '7'])
    os.remove(path + '.meta')
    if True:        # scales belong to one kind of quantised models only
        if 'scales' not in words and arch != 'bitnet': drops.append(r'scale$')
        drops.append(r'input_scale$')
        names = {'dense_too': r'^blk\.0\.(ffn_\w*(exps|shexp|gate_inp)|exp_probs_b)|^blk\.1\.ffn_(gate|up|down)\.',
                 'expert_bias': r'exp_probs_b|\.ffn_(gate|up|down)\.', 'output.weight': r'^output\.', 'output.bias': r'^output\.bias', r'scale$': r'\.scale$', r'input_scale$': r'\.input_scale$', 'bias': r'\.bias$', 'rope': r'^rope_', 'q_norm': r'_q_norm', 'k_norm': r'_k_norm'}
        m, tensors = read_gguf(path)
        rng, experts = random.Random(4), max((t[1][1] for t in tensors if 'ffn_gate_inp.weight' in t[0]), default=0)      # a table: which experts a token asks
        tensors = [(n, d, 26, struct.pack(f'<{d[0] * d[1]}i', *(x for _ in range(d[1]) for x in rng.sample(range(experts), d[0])))) if 'tid2eid' in n else (n, d, k, data)
                   for n, d, k, data in tensors]
        # (T5 does not divide its scores by anything: with random weights all attention would be on one token, and the
        # last bit of a score would decide what comes out.  Trained ones have small queries.)
        if arch in SEQ: tensors = [(n, d, k, array('f', (x / 16 for x in array('f', data))).tobytes() if 'attn_q' in n else data) for n, d, k, data in tensors]
        if 'joined' in words: tensors = joined(tensors)
        if 'glu' in words: tensors = glued(tensors)
        pattern = re.compile('|'.join(names.get(d, re.escape(d)) for d in drops))
        tensors = [t for t in tensors if not pattern.search(t[0])]
        if 'turned' in words: m = turned(m, tensors, words)
        if {'rows', 'ones', 'experts'} & {*words}: tensors = scaled(tensors, words)
        m, tensors = headed(m, arch, tensors, words)
        write_gguf(path, m, tensors)
    if 'lora' in words: adapter(path, arch, words)
    if kind:
        run([args.quantize, '--allow-requantize', path, path + '.q', kind, '2'])
        os.replace(path + '.q', path)


def run(command, **more):
    p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300, **more)
    if p.returncode:
        raise RuntimeError(p.stdout.decode(errors='replace').strip()[-400:] or f'code {p.returncode}')
    return p.stdout


def floats(path):
    a = array('f')
    with open(path, 'rb') as f: a.frombytes(f.read())
    return a


def one(args, arch, variant, number):
    label = f'{arch} {variant}'.strip()
    path = os.path.join(args.work, f'{arch}-{number}.gguf')
    fast = arch in FAST and 'top_k' in variant
    tool = args.ref_fast if fast else args.ref_t5 if arch == 't5' else args.ref
    if args.cache:      # models and scores of llama.cpp from an earlier run
        key = '|'.join([arch, variant, str(args.count)] + [str(os.path.getmtime(t)) for t in (args.tiny, tool)])
        path = os.path.join(args.cache, f'{arch}-{hashlib.md5(key.encode()).hexdigest()[:12]}.gguf')
    ref, own, skip = path + '.ref', path + f'.own{os.getpid()}', path + '.skip'
    # the table is for numbers of 16 bits: one in some hundred falls to the other side of a step, in llama.cpp with
    # another batch size as well, and 22 layers make much of it
    rough = arch in GELU or '=gelu' in variant
    pool = re.search(r'\bpool=(\w+)', variant)      # vectors instead of scores
    lora = 'lora' in variant.split()                # with an adapter; llama.cpp gets a model with the changes in its weights
    count = 2 * args.count if 'long' in variant.split() else args.count
    ids = args.ids + ('2' if 'long' in variant.split() else '')
    limit = args.limit * (200 if arch == 'gemma3n' and not re.search(r'block_count=\d\b', variant) else 20 if fast and re.search(r'types=\S*0', variant) else 10 if rough else 1)
    try:
        if args.cache and os.path.exists(skip): return label, 'skip', open(skip, encoding='utf-8').read()
        if not (args.cache and os.path.exists(ref)):
            try:
                make(args, arch, variant, path)
                direct = lora and {'turned', 'rows', 'ones', 'experts', *FILES} & {*variant.split()}     # there the changes are beside a scale or a turned vector
                full = path + '.full' if lora and not direct else path
                if pool: run([args.ref_embed, full, args.ids, ref + '.new', pool[1], '1', 'f32'])
                # (it holds the picture tokens of Chameleon back in the first scores of a batch only)
                elif arch == 't5': run([tool, full, ids, ref + '.new', '32'])
                else: run([tool, full, ids, ref + '.new', '1' if arch == 'chameleon' else str(count) if arch in DIFFUSE else '32', '1', 'f32'] + ['0', path + '.lora'] * bool(direct))
                os.replace(ref + '.new', ref)
            except RuntimeError as e:
                note = 'llama.cpp cannot make or load it: ' + ' '.join(str(e).split())[:160]
                if args.cache: open(skip, 'w', encoding='utf-8').write(note)
                return label, 'skip', note
        more = args.more + ['--lora', path + '.lora'] * lora
        if args.together:   # several texts in one batch, and each of them alone
            if pool: return label, 'skip', 'no scores'
            if arch in SEQ | DIFFUSE: return label, 'skip', 'it reads a text whole: one at a time'
            try: said = run([args.exe, '-m', path, '--ids', args.ids, '--seats-test', '5', '--kv', args.kv, '-b', str(args.batch),
                             '-t', str(args.threads), '-c', '256'] + ['--rough-gelu'] * rough + more)
            except RuntimeError as e: return label, 'FAIL', str(e)
            d, top = map(float, re.search(r'largest difference (\S+) of (\S+)', said.decode()).groups())
            return label, 'ok' if d < limit * top else 'FAIL', f'largest difference {d:.2e} of {top:.2f}'
        try: run([args.exe] + (['embed', '--pooling', pool[1]] if pool else []) + ['-m', path, '--ids', ids, '--dump', own, '--kv', args.kv, '-b', str(args.batch),
                  '-t', str(args.threads), '-c', '256'] + ['--rough-gelu'] * rough + more)
        except RuntimeError as e: return label, 'FAIL', str(e)
        a, b = floats(ref), floats(own)
        if len(a) != len(b): return label, 'FAIL', f'{len(b)} scores instead of {len(a)}'
        top = max(map(abs, a)) or 1.0
        worst = max(range(len(a)), key=lambda i: abs(a[i] - b[i]) if b[i] == b[i] else 1e30)
        d = abs(a[worst] - b[worst])
        n = max(1, len(a) // count)
        note = f'largest difference {d:.2e} of {top:.2f}, ' + (f'number {worst} of {len(a)}' if len(a) < 1000 else f'token {worst // n}')
        return label, 'ok' if d < limit * top else 'FAIL', note
    finally:
        if not args.keep:
            if os.path.exists(own): os.remove(own)
            for end in ('.meta', '.q', '.full') if args.cache and os.path.exists(ref) else ('', '.ref', '.meta', '.q', '.full', '.lora'):
                if os.path.exists(path + end): os.remove(path + end)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('names', nargs='*')
    p.add_argument('--tools', required=True)
    p.add_argument('--quantize', default='llama-quantize')
    p.add_argument('--exe', default='bin/freedom.exe')
    p.add_argument('--work', default='.')
    p.add_argument('--variant', action='append', help='instead of the ones in the table')
    p.add_argument('--also', default='', help='more words for every variant')
    p.add_argument('--batch', type=int, default=40)
    p.add_argument('--count', type=int, default=100)
    p.add_argument('--limit', type=float, default=1e-4)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--keep', action='store_true')
    p.add_argument('--cache', help='folder for the models and the scores of llama.cpp')
    p.add_argument('--kv', default='f32')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--more', type=str.split, default=[])
    p.add_argument('--together', action='store_true', help='does it matter whether other texts are in the same batch?')
    args = p.parse_args()
    end = '.exe' if os.name == 'nt' else ''
    args.tiny, args.ref, args.ref_fast, args.ref_embed, args.ref_t5 = (os.path.join(args.tools, n + end) for n in ('tiny', 'ref_logits', 'ref_fast', 'ref_embed', 'ref_t5'))
    args.exe = os.path.abspath(args.exe)
    args.ids = os.path.join(args.work, f'ids{os.getpid()}.txt')
    x, ids = 12345, []
    for _ in range(2 * args.count):
        x = (x * 1103515245 + 12345) % 2**31
        ids.append(x // 65536 % 128)
    with open(args.ids, 'w') as f: f.write(' '.join(map(str, ids[:args.count])))
    with open(args.ids + '2', 'w') as f: f.write(' '.join(map(str, ids)))
    work = [(a, f'{v} {args.also}'.strip(), i) for a in args.names or TESTS for i, v in enumerate(args.variant or TESTS.get(a, ['']))]
    bad = 0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for label, state, note in pool.map(lambda w: one(args, *w), work):
            bad += state == 'FAIL'
            print(f'{state:4}  {label}: {note}', flush=True)
    print(f'{len(work)} models, {bad} wrong')
    sys.exit(bad > 0)


if __name__ == '__main__':
    main()
