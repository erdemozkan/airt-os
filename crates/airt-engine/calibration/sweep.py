# Measure the engine for the device model: `examples/infer --profile` at several prompt lengths,
# thread counts and models, repetitions interleaved, each run only when the machine is quiet
# (quiet.py). Raw output goes to OUT.jsonl; --lines turns it into measurements.txt lines.
#
#   cargo build --release --no-default-features -p airt-engine --example infer
#   python3 crates/airt-engine/calibration/sweep.py MODELS_DIR OUT.jsonl [--reps 5] [--threads 1,2,4]
#           [--kernel dotprod] [--device m3] [--generate 32]
#   python3 crates/airt-engine/calibration/sweep.py --lines OUT.jsonl [--device m3]
#   python3 crates/airt-engine/calibration/sweep.py --lines-text sweep.txt --device i7-7567u
#           (the same lines from the text a run of dist/share/truth-mac/truth.sh writes: one
#            "== sweep rep R k=K MODEL KERNEL threads=T" header, then infer's output, per run)
#   python3 crates/airt-engine/calibration/sweep.py --prompt-lines-text infer.txt --device i7-7567u [--kernel avx2]
#           (prompt-only lines from the "== infer-prompt t=T k=K round R MODEL threads=T" runs of
#            dist/share/truth-mac2/truth2.sh, made with --warm: "prompt DEVICE MODEL KERNEL THREADS TOKENS TOK_S"
#            and the prompt's pphase lines, the best of the rounds)
#
# The prompt is one sentence repeated (no chat markers): 16, 46, 106, 226, 406 and 601 tokens with
# the models here. Each run reads the prompt in batches of 16 and generates --generate tokens.
# The lines keep, for each (model, threads, prompt length), the best of the repetitions: a run line
# (prompt and generation tokens/s), generation `phase` lines for attention and the rotary positions,
# and prompt `pphase` lines for every phase but the embedding and the logits.
import json, os, re, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet

SENTENCE = "The quick brown fox jumps over the lazy dog near the old river bank. "
REPEATS = [1, 3, 7, 15, 27, 40]
MODELS = ["SmolLM2-135M-Instruct-Q8_0", "Qwen3-0.6B-Q8_0", "Llama-3.2-1B-Instruct-Q4_K_M"]
GEN_PHASES = ["attention", "qk-norm, rope, cache write"]
PROMPT_PHASES = ["qkv projections", "qk-norm, rope, cache write", "attention", "attention output", "ffn gate + up", "ffn down", "norms, residuals, swiglu"]


def opt(args, name, default):
    return args[args.index(name) + 1] if name in args else default


def measure(args):
    models_dir, out_path = args[0], args[1]
    reps = int(opt(args, "--reps", "5"))
    threads = [int(t) for t in opt(args, "--threads", "1,2,4").split(",")]
    kernel = opt(args, "--kernel", "dotprod")
    gen = opt(args, "--generate", "32")
    out = open(out_path, "a")
    for rep in range(reps):
        for k in REPEATS:
            for m in MODELS:
                for t in threads:
                    s = quiet.wait_quiet(max_wait_s=1800, every_s=5, log=lambda x: print(x, flush=True))
                    if s is None:
                        print("the machine did not get quiet; stopping", flush=True)
                        return
                    p = subprocess.run(["target/release/examples/infer", f"{models_dir}/{m}.gguf", SENTENCE * k, gen, f"--threads={t}", "--profile"],
                                       env=dict(os.environ, AIRT_KERNEL=kernel), capture_output=True, text=True)
                    after = quiet.state()
                    rec = {"rep": rep, "k": k, "model": m, "threads": t, "kernel": kernel, "time": time.strftime("%H:%M:%S"),
                           "before": quiet.describe(s), "after": quiet.describe(after), "after_loud": after[2], "stderr": p.stderr}
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    m_ = re.search(r"prompt: (\d+) tokens.*\(([\d.]+) tok/s\); generated: (\d+) tokens.*\(([\d.]+) tok/s\)", p.stderr)
                    print(f"rep {rep} {m} {t}t: {m_.groups() if m_ else p.stderr[-200:]}  [{quiet.describe(s)}]", flush=True)


def phase_ms(section, name):
    return float(re.search(r"^\s+" + re.escape(name) + r"\s+([\d.]+)", section, re.M).group(1))


def records(args):
    """The runs of a sweep: (model, kernel, threads, infer's output), from OUT.jsonl or a truth.sh sweep.txt."""
    if args[0] == "--lines-text":
        for block in ("\n" + open(args[1]).read()).split("\n== sweep rep ")[1:]:
            head, _, body = block.partition("\n")
            f = head.split()  # R k=K MODEL KERNEL threads=T
            if "prompt: " in body and "; generated" in body:
                yield f[2], f[3], int(f[4].split("=")[1]), body
        return
    for l in open(args[1]):
        d = json.loads(l)
        if not d.get("after_loud"):  # else another program got busy during the run
            yield d["model"], d["kernel"], d["threads"], d["stderr"]


def lines(args):
    device = opt(args, "--device", "m3")
    key = lambda n: n.replace(" ", "_").replace(",", "")
    best = {}
    for model, kernel, threads, s in records(args):
        pt, ps, g, gs = re.search(r"prompt: (\d+) tokens in [\d.]+ s \(([\d.]+) tok/s\); generated: (\d+) tokens in [\d.]+ s \(([\d.]+) tok/s\)", s).groups()
        gen_sect = s.split("\ngeneration:")[1]
        prompt_sect = s.split("\ngeneration:")[0].rsplit("\nprompt:", 1)[1]
        b = best.setdefault((model, kernel, threads, int(pt), int(g)), {"p": 0.0, "g": 0.0, "ph": {}, "pp": {}})
        b["p"], b["g"] = max(b["p"], float(ps)), max(b["g"], float(gs))
        for n in GEN_PHASES:
            b["ph"][n] = min(b["ph"].get(n, 1e9), phase_ms(gen_sect, n))
        for n in PROMPT_PHASES:
            b["pp"][n] = min(b["pp"].get(n, 1e9), phase_ms(prompt_sect, n))
    order = sorted(best, key=lambda x: (MODELS.index(x[0]), x[2], x[3]))
    for (m, k, t, pt, g) in order:
        b = best[(m, k, t, pt, g)]
        print(f"{device} {m} {k} {t} {pt} {b['p']:.1f} {g} {b['g']:.1f}")
    for (m, k, t, pt, g) in order:
        for n in GEN_PHASES:
            print(f"phase {device} {m} {k} {t} {pt} {g} {key(n)} {best[(m, k, t, pt, g)]['ph'][n]:.3f}")
    for (m, k, t, pt, g) in order:
        for n in PROMPT_PHASES:
            print(f"pphase {device} {m} {k} {t} {pt} {key(n)} {best[(m, k, t, pt, g)]['pp'][n]:.3f}")


def prompt_lines(args):
    device, kernel = opt(args, "--device", "m3"), opt(args, "--kernel", "avx2")
    key = lambda n: n.replace(" ", "_").replace(",", "")
    best = {}
    for block in ("\n" + open(args[1]).read()).split("\n== infer-prompt ")[1:]:
        head, _, body = block.partition("\n")
        f = head.split()  # t=T k=K round R MODEL threads=T
        m = re.search(r"prompt: (\d+) tokens in [\d.]+ s \(([\d.]+) tok/s\)", body)
        if not m:
            continue
        sect = body.split("\ngeneration:")[0].rsplit("\nprompt:", 1)[1]
        b = best.setdefault((f[4], int(f[0][2:]), int(m.group(1))), {"p": 0.0, "pp": {}})
        b["p"] = max(b["p"], float(m.group(2)))
        for n in PROMPT_PHASES:
            b["pp"][n] = min(b["pp"].get(n, 1e9), phase_ms(sect, n))
    order = sorted(best, key=lambda x: (MODELS.index(x[0]), x[1], x[2]))
    for (mo, t, n) in order:
        print(f"prompt {device} {mo} {kernel} {t} {n} {best[(mo, t, n)]['p']:.1f}")
    for (mo, t, n) in order:
        for ph in PROMPT_PHASES:
            print(f"pphase {device} {mo} {kernel} {t} {n} {key(ph)} {best[(mo, t, n)]['pp'][ph]:.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print(__doc__ or "see the comment at the top of this file")
        sys.exit(2)
    if a[0] == "--prompt-lines-text":
        prompt_lines(a)
    elif a[0] in ("--lines", "--lines-text"):
        lines(a)
    else:
        measure(a)
