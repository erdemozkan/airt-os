#!/usr/bin/env python3
"""Make lower-bit test models from the Q8_0 test model with llama.cpp.

    python3 make_models.py [Q8_0.gguf] [OUT_DIR]

Requantizes SmolLM2-135M-Instruct-Q8_0.gguf (os-image/fetch-model.sh) into
every format airt-engine reads, with llama-cpp-python's quantizer, so the
tests need no downloads. Requantizing from 8 bits loses a little more than
quantizing from f16, which does not matter for parity tests: the references
are recorded from these same files.

SmolLM2-135M's width (576) is not a multiple of 256, so in the K-quant files
llama.cpp stores most matrices in its fallback formats (Q5_0, Q5_1, Q8_0)
and only the 1536-wide ones (ffn_down) in Q4_K, Q5_K and Q6_K.
"""
import ctypes, os, sys
from collections import Counter

import llama_cpp

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.normpath(os.path.join(here, "..", "..", "..", ".."))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "dist/cache/models/SmolLM2-135M-Instruct-Q8_0.gguf")
out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(src)

# llama.cpp's LLAMA_FTYPE_MOSTLY_* values.
FORMATS = {"Q4_0": 2, "Q4_1": 3, "Q5_0": 8, "Q5_1": 9, "Q4_K_M": 15, "Q5_K_M": 17, "Q6_K": 18}
GGML = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}


def tensor_types(path):
    """Counts of the tensor formats in a GGUF file (a small reader, enough for this)."""
    import struct
    f = open(path, "rb")
    def u32(): return struct.unpack("<I", f.read(4))[0]
    def u64(): return struct.unpack("<Q", f.read(8))[0]
    def string(): return f.read(u64())
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def skip(t):
        if t == 8: string()
        elif t == 9:
            et, n = u32(), u64()
            for _ in range(n): skip(et)
        else: f.read(sizes[t])
    assert f.read(4) == b"GGUF"
    u32(); n_tensors, n_kv = u64(), u64()
    for _ in range(n_kv):
        string(); skip(u32())
    counts = Counter()
    for _ in range(n_tensors):
        string(); dims = u32()
        for _ in range(dims): u64()
        counts[GGML.get(u32(), "?")] += 1
        u64()
    return counts


base = os.path.basename(src).replace("-Q8_0.gguf", "")
for name, ftype in FORMATS.items():
    out = os.path.join(out_dir, f"{base}-{name}.requant.gguf")
    if not os.path.exists(out):
        params = llama_cpp.llama_model_quantize_default_params()
        params.ftype = ftype
        params.allow_requantize = True
        params.nthread = 4
        rc = llama_cpp.llama_model_quantize(src.encode(), out.encode(), ctypes.byref(params))
        if rc != 0:
            sys.exit(f"quantizing to {name} failed ({rc})")
    counts = tensor_types(out)
    print(f"{os.path.basename(out)}: {os.path.getsize(out) >> 20} MiB, " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())))
