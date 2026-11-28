#!/usr/bin/env python3
"""Record llama.cpp's scores of the gate text, as a reference for airt-engine.

    python3 make_reference.py MODEL.gguf OUT.scores [--batched] [--k=32] [--positions=N]

Runs the built-in gate text (src/gate_text.txt) through llama.cpp
(llama-cpp-python, CPU only) and writes, for every position, the k most likely
next tokens with their log-probabilities, in airt-engine's score format
(quality::read_scores). By default llama.cpp evaluates one token at a time,
which is its generation path: for Q8_0 weights it quantizes each matrix input
to 8 bits, as airt-engine's integer kernels do. --batched evaluates the text
in one batch instead (on macOS a float BLAS path).

Then:  cargo run --release -p airt-engine --example quality -- MODEL.gguf --reference=OUT.scores
"""
import hashlib, math, os, sys

import numpy as np
from llama_cpp import Llama

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if len(args) != 2:
    sys.exit(__doc__)
model_path, out_path = args
batched = "--batched" in sys.argv
k = next((int(a[4:]) for a in sys.argv if a.startswith("--k=")), 32)
positions = next((int(a[12:]) for a in sys.argv if a.startswith("--positions=")), None)

text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "gate_text.txt"), encoding="utf-8").read()
llm = Llama(model_path=model_path, n_ctx=2048, verbose=False, n_threads=4, n_gpu_layers=0, logits_all=True,
            n_batch=512 if batched else 1, n_ubatch=512 if batched else 1)
tokens = llm.tokenize(text.encode(), add_bos=False, special=True)
llm.reset()
if batched:
    llm.eval(tokens)
else:
    for t in tokens:
        llm.eval([t])
scores = np.array(llm.scores[: len(tokens)], dtype=np.float64)

with open(model_path, "rb") as f:
    digest = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        digest.update(chunk)

import llama_cpp
lines = [
    f"# llama.cpp scores of src/gate_text.txt ({'one batch' if batched else 'one token at a time'}), llama-cpp-python {llama_cpp.__version__}",
    f"# model: {os.path.basename(model_path)} sha256 {digest.hexdigest()}",
    "tokens " + " ".join(map(str, tokens)),
]
for pos in range(min(len(tokens) - 1, positions or len(tokens))):
    lg = scores[pos]
    lse = lg.max() + math.log(np.exp(lg - lg.max()).sum())
    ids = sorted(np.argpartition(-lg, k)[:k].tolist(), key=lambda i: (-lg[i], i))
    logp = [lg[i] - lse for i in ids]
    rest = math.log(max(1e-30, 1 - sum(math.exp(l) for l in logp)))
    target = tokens[pos + 1]
    lines.append(f"row {target} {lg[target] - lse!r} {rest!r} " + " ".join(f"{i}:{l!r}" for i, l in zip(ids, logp)))
open(out_path, "w").write("\n".join(lines) + "\n")
print(f"wrote {len(tokens) - 1} positions to {out_path}")
