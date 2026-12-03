# Attention against position and elapsed time on this machine (the M3 counterpart of
# dist/share/truth-mac5/truth5.sh part 2): examples/infer --profile --warm --window=32 on the
# "dragon" chat, in four kinds of run, each only when the machine is quiet (quiet.py):
#   L  448 tokens after the chat prompt (position and elapsed time grow together)
#   T  the same, every token at the position after the prompt (--fixed-pos: elapsed time only)
#   P  448 tokens all at the end of a prompt of about 490 tokens (--fixed-pos: long context)
#   S  32 tokens after the short and after the long prompt (position, no elapsed time)
# all in the engine's default (layer-major) cache, plus one L run per model and thread count with
# --kv-layout=token (the position-major order before 2026-12-02), for reference.
# Llama on 2 and 4 threads, 2 rounds; SmolLM2 and Qwen3 on 4 threads, 1 round (about 15 minutes on
# the M3 when quiet). Every run's full output goes to OUT.txt in the format win.py-style parsers read
# ("== KIND MODEL threads=T round R", then infer's output).
#
#   cargo build --release --no-default-features -p airt-engine --example infer
#   python3 crates/airt-engine/calibration/longrun.py MODELS_DIR OUT.txt [--kernel dotprod] [--quick]
#           [--plan MODEL:T,T;MODEL:T] [--rounds N] [--kinds L,T,...] [--wait SECONDS]
# --plan / --rounds: these models and thread counts instead of the default plan, N rounds, interleaved (every
# model and thread count once per round). --kinds: only these kinds (L, L-token, T, P, S-short, S-long).
# --wait: how long the quiet gate waits before skipping a run (default 300). A run already in OUT.txt (its
# header without SKIPPED) is not run again, so the same command resumes.
# --quick: 64/8 tokens, one round, no rest; --dry: also no quiet gate (to try the script, not to measure).
import os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
INFER = os.path.join(ROOT, "target", "release", "examples", "infer")
USER = "Write a long, detailed story about a dragon who learns to bake bread."
SENT = "The baker kept the oven warm all night, and the dragon watched the dough rise slowly in the dark. "
LONG = USER + " Here is how it starts: " + SENT * 21
SYSTEM = "You are assistant number 300. Answer at length."


def chat_text(model, user):
    if model.startswith("Llama"):
        return ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
                f"Today Date: 26 Jul 2024\n\n{SYSTEM}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user}"
                "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    think = "<think>\n\n</think>\n\n" if model.startswith("Qwen") else ""
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{think}"


def main(args):
    if len(args) < 2:
        print(__doc__ or "usage: longrun.py MODELS_DIR OUT.txt [--kernel dotprod] [--quick]")
        sys.exit(2)
    models_dir, out = args[0], args[1]
    kernel = args[args.index("--kernel") + 1] if "--kernel" in args else "dotprod"
    quick = "--quick" in args or "--dry" in args
    dry = "--dry" in args
    long_n, short_n, rest = (64, 8, 0) if quick else (448, 32, 10)
    opt = lambda name, default: args[args.index(name) + 1] if name in args else default
    if "--plan" in args:
        pairs = [(m, int(t)) for part in opt("--plan", "").split(";") for m, ts in [part.split(":")] for t in ts.split(",")]
        plan = [(m, t, r) for r in range(1, int(opt("--rounds", "1")) + 1) for m, t in pairs]
    else:
        plan = [("Llama-3.2-1B-Instruct-Q4_K_M", t, r) for r in ((1,) if quick else (1, 2)) for t in (2, 4)]
        plan += [(m, 4, 1) for m in ("SmolLM2-135M-Instruct-Q8_0", "Qwen3-0.6B-Q8_0")]
    kinds = [("L", "layer", USER, long_n, []), ("L", "token", USER, long_n, ["--kv-layout=token"]),
             ("T", "layer", USER, long_n, ["--fixed-pos"]), ("P", "layer", LONG, long_n, ["--fixed-pos"]),
             ("S-short", "layer", USER, short_n, []), ("S-long", "layer", LONG, short_n, [])]
    if "--kinds" in args:
        want = opt("--kinds", "").split(",")
        kinds = [k for k in kinds if (k[0] if k[1] == "layer" else f"{k[0]}-{k[1]}") in want]
    wait = int(opt("--wait", "300"))
    done = set(l.strip() for l in open(out)) if os.path.exists(out) else set()
    with open(out, "a") as f:
        for model, threads, rnd in plan:
            for kind, layout, user, n, extra in kinds:
                if f"== {kind} {model} threads={threads} {layout} round {rnd}" in done:
                    continue
                time.sleep(rest)
                s = quiet.state() if dry else quiet.wait_quiet(max_wait_s=wait, every_s=5, log=lambda x: print(x, flush=True))
                if s is None:
                    print(f"not quiet: {kind} {layout} {model} threads={threads} round {rnd} skipped", flush=True)
                    f.write(f"== {kind} {model} threads={threads} {layout} round {rnd} SKIPPED (not quiet)\n")
                    continue
                cmd = [INFER, os.path.join(models_dir, model + ".gguf"), chat_text(model, user), str(n),
                       f"--threads={threads}", "--profile", "--warm", "--window=32", *extra]
                p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, AIRT_KERNEL=kernel))
                after = quiet.state()
                f.write(f"== {kind} {model} threads={threads} {layout} round {rnd}\n# before: {quiet.describe(s)}; after: {quiet.describe(after)}\n")
                f.write(p.stderr + "\n")
                f.flush()
                line = next((l for l in p.stderr.splitlines() if l.startswith("prompt: ") and "generated" in l), p.stderr[-200:])
                print(f"{kind} {layout} {model[:7]} t{threads} r{rnd}: {line}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
