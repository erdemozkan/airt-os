# Measure the engine for the device model: `examples/infer --profile` at several prompt lengths,
# thread counts and models, repetitions interleaved, each run only when the machine is quiet
# (quiet.py). Raw output goes to OUT.jsonl; --lines turns it into measurements.txt lines.
#
# Result record (record.py, README.md): every measuring run writes OUT.jsonl.records/sweep-RUN.json
# with the machine, commit, binary, power, gates and measurements, and says OFFICIAL or
# "UNOFFICIAL: reasons" at the end. Unofficial here, besides the shared rules: --reps under 3,
# --generate under 16, --dry, a model file missing, the gate timing out (the run stops early), or a
# (prompt length, model, threads) point with fewer than 3 clean runs (parsed, no loud program after).
# --lines refuses rows of unofficial runs, and rows with no record (older data, truth.sh text);
# --allow-unofficial prints them anyway, each such line after a "# UNOFFICIAL ..." comment line.
#
#   cargo build --release --no-default-features -p airt-engine --example infer
#   python3 crates/airt-engine/calibration/sweep.py MODELS_DIR OUT.jsonl [--reps 5] [--threads 1,2,4]
#           [--kernel dotprod] [--device m3] [--generate 32] [--dry]
#   python3 crates/airt-engine/calibration/sweep.py --lines OUT.jsonl [--device m3] [--allow-unofficial]
#   python3 crates/airt-engine/calibration/sweep.py --lines-text sweep.txt --device i7-7567u [--allow-unofficial]
#           (the same lines from the text a run of dist/share/truth-mac/truth.sh writes: one
#            "== sweep rep R k=K MODEL KERNEL threads=T" header, then infer's output, per run)
#   python3 crates/airt-engine/calibration/sweep.py --prompt-lines-text infer.txt --device i7-7567u [--kernel avx2] [--allow-unofficial]
#           (prompt-only lines from the "== infer-prompt t=T k=K round R MODEL threads=T" runs of
#            dist/share/truth-mac2/truth2.sh, made with --warm: "prompt DEVICE MODEL KERNEL THREADS TOKENS TOK_S"
#            and the prompt's pphase lines, the best of the rounds)
#
# The prompt is one sentence repeated (no chat markers): 16, 46, 106, 226, 406 and 601 tokens with
# the models here. Each run reads the prompt in batches of 16 and generates --generate tokens.
# The lines keep, for each (model, threads, prompt length), the best of the repetitions: a run line
# (prompt and generation tokens/s), generation `phase` lines for attention and the rotary positions,
# and prompt `pphase` lines for every phase but the embedding and the logits.
# --dry: no quiet gate, only the shortest prompt and the first model (to try the script and its record;
# always unofficial).
import json, os, re, subprocess, sys, time

sys.dont_write_bytecode = True  # no __pycache__ in the tree (it would count as uncommitted engine code)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet, record

SENTENCE = "The quick brown fox jumps over the lazy dog near the old river bank. "
REPEATS = [1, 3, 7, 15, 27, 40]
MODELS = ["SmolLM2-135M-Instruct-Q8_0", "Qwen3-0.6B-Q8_0", "Llama-3.2-1B-Instruct-Q4_K_M"]
GEN_PHASES = ["attention", "qk-norm, rope, cache write"]
PROMPT_PHASES = ["qkv projections", "qk-norm, rope, cache write", "attention", "attention output", "ffn gate + up", "ffn down", "norms, residuals, swiglu"]


def opt(args, name, default):
    return args[args.index(name) + 1] if name in args else default


MIN_REPS, MIN_GENERATE = 3, 16
INFER = "target/release/examples/infer"
RUN_RE = r"prompt: (\d+) tokens in [\d.]+ s \(([\d.]+) tok/s\); generated: (\d+) tokens in [\d.]+ s \(([\d.]+) tok/s\)"


def measure(args):
    models_dir, out_path = args[0], args[1]
    reps = int(opt(args, "--reps", "5"))
    threads = [int(t) for t in opt(args, "--threads", "1,2,4").split(",")]
    kernel = opt(args, "--kernel", "dotprod")
    gen = opt(args, "--generate", "32")
    dry = "--dry" in args
    repeats, models = (REPEATS[:1], MODELS[:1]) if dry else (REPEATS, MODELS)
    with record.Record("sweep", sys.argv[1:], out_path, binary_path=INFER, drops_loud=True) as rec:
        rec.require(not dry, "--dry: no quiet gate, a part of the plan")
        rec.require(reps >= MIN_REPS, f"--reps {reps}: fewer than {MIN_REPS}")
        rec.require(int(gen) >= MIN_GENERATE, f"--generate {gen}: fewer than {MIN_GENERATE} tokens")
        for m in models:
            rec.require(os.path.isfile(f"{models_dir}/{m}.gguf"), f"model missing: {models_dir}/{m}.gguf")
        clean = {(k, m, t): 0 for k in repeats for m in models for t in threads}
        out = open(out_path, "a")
        stopped = False
        for rep in range(reps):
            for k in repeats:
                for m in models:
                    for t in threads:
                        s = quiet.state() if dry else quiet.wait_quiet(max_wait_s=1800, every_s=5, log=lambda x: print(x, flush=True))
                        if s is None:
                            print("the machine did not get quiet; stopping", flush=True)
                            rec.unofficial("stopped early: the machine did not get quiet within 1800 s")
                            stopped = True
                            break
                        rec.gate_before(s)
                        p = subprocess.run([INFER, f"{models_dir}/{m}.gguf", SENTENCE * k, gen, f"--threads={t}", "--profile"],
                                           env=dict(os.environ, AIRT_KERNEL=kernel), capture_output=True, text=True)
                        after = quiet.state()
                        row = {"rep": rep, "k": k, "model": m, "threads": t, "kernel": kernel, "time": time.strftime("%H:%M:%S"),
                               "run_id": rec.id, "before": quiet.describe(s), "after": quiet.describe(after), "after_loud": after[2],
                               "stderr": p.stderr}
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                        m_ = re.search(RUN_RE, p.stderr)
                        vals = dict(zip(("prompt_tokens", "prompt_tok_s", "generated", "gen_tok_s"),
                                        (int(m_.group(1)), float(m_.group(2)), int(m_.group(3)), float(m_.group(4))))) if m_ else {}
                        why = f"no 'prompt: ... generated: ...' line in infer's output (exit code {p.returncode})"
                        rec.measure({"rep": rep, "k": k, "model": m, "threads": t, "kernel": kernel, "exit_code": p.returncode, **vals},
                                    after=after, missing=None if m_ else {n: why for n in ("prompt_tokens", "prompt_tok_s", "generated", "gen_tok_s")})
                        if m_ and not after[2]:
                            clean[(k, m, t)] += 1
                        print(f"rep {rep} {m} {t}t: {m_.groups() if m_ else p.stderr[-200:]}  [{quiet.describe(s)}]", flush=True)
                    if stopped:
                        break
                if stopped:
                    break
            if stopped:
                break
        short = [f"k={k} {m} {t}t: {n}" for (k, m, t), n in clean.items() if n < MIN_REPS]
        rec.require(not short, f"fewer than {MIN_REPS} clean runs at {len(short)} of {len(clean)} points (e.g. {short[0] if short else ''})")


def phase_ms(section, name):
    """A phase's milliseconds in a section of infer's profile, or None when the line is not there."""
    m = re.search(r"^\s+" + re.escape(name) + r"\s+([\d.]+)", section, re.M)
    return float(m.group(1)) if m else None


def records(args):
    """The runs of a sweep: (model, kernel, threads, infer's output, run id or None), from OUT.jsonl or a truth.sh sweep.txt."""
    if args[0] == "--lines-text":
        for block in ("\n" + open(args[1]).read()).split("\n== sweep rep ")[1:]:
            head, _, body = block.partition("\n")
            f = head.split()  # R k=K MODEL KERNEL threads=T
            if "prompt: " in body and "; generated" in body:
                yield f[2], f[3], int(f[4].split("=")[1]), body, None
        return
    for l in open(args[1]):
        d = json.loads(l)
        if not d.get("after_loud"):  # else another program got busy during the run
            yield d["model"], d["kernel"], d["threads"], d["stderr"], d.get("run_id")


def keep_best(b, field, v, better):
    """b[field] = the better of b[field] and v; None (not measured) never wins and is never stored as 0."""
    if v is not None and (b.get(field) is None or better(v, b[field])):
        b[field] = v


def emit(best, order, run_ids, source, allow, writers):
    """Print measurements.txt lines (each of `writers`, in turn, yields a key's lines of one kind), refusing
    unofficial runs unless `allow` (then each line from one gets a marker comment line above it)."""
    if not best:
        print("no usable runs in the input (rows with a loud program after them are left out)", file=sys.stderr)
        sys.exit(1)
    records_ = record.load_records(source) if source else {}
    may, _, bad = record.check_lines(run_ids, records_, allow)
    if not may:
        print("refusing to print measurements.txt lines: results from unofficial runs (use --allow-unofficial to print them marked):", file=sys.stderr)
        for r, why in bad.items():
            print(f"  {'run ' + r if r else 'no record'}: {'; '.join(why)}", file=sys.stderr)
        sys.exit(1)
    for r, why in bad.items():  # the reasons once; each line below gets a short marker
        print(f"# UNOFFICIAL {'run ' + r if r else 'no record'}: {'; '.join(why)}")
    for write in writers:
        for key in order:
            _, marker, _ = record.check_lines(best[key]["runs"], records_, True)
            for line in write(key, best[key]):
                if marker and not line.startswith("#"):
                    print(marker)
                print(line)


def lines(args):
    device = opt(args, "--device", "m3")
    key = lambda n: n.replace(" ", "_").replace(",", "")
    best, run_ids = {}, []
    for model, kernel, threads, s, rid in records(args):
        m = re.search(RUN_RE, s)
        if not m:
            continue
        pt, ps, g, gs = m.groups()
        gen_sect = s.split("\ngeneration:")[1]
        prompt_sect = s.split("\ngeneration:")[0].rsplit("\nprompt:", 1)[1]
        b = best.setdefault((model, kernel, threads, int(pt), int(g)), {"ph": {}, "pp": {}, "runs": set()})
        b["runs"].add(rid)
        run_ids.append(rid)
        keep_best(b, "p", float(ps), lambda a, c: a > c)
        keep_best(b, "g", float(gs), lambda a, c: a > c)
        for n in GEN_PHASES:
            keep_best(b["ph"], n, phase_ms(gen_sect, n), lambda a, c: a < c)
        for n in PROMPT_PHASES:
            keep_best(b["pp"], n, phase_ms(prompt_sect, n), lambda a, c: a < c)
    order = sorted(best, key=lambda x: (MODELS.index(x[0]), x[2], x[3]))

    def runs(k_, b):
        m, k, t, pt, g = k_
        yield f"{device} {m} {k} {t} {pt} {b['p']:.1f} {g} {b['g']:.1f}"

    def gen_phases(k_, b):
        m, k, t, pt, g = k_
        for n in GEN_PHASES:
            yield (f"phase {device} {m} {k} {t} {pt} {g} {key(n)} {b['ph'][n]:.3f}" if n in b["ph"]
                   else f"# missing: phase {device} {m} {k} {t} {pt} {g} {key(n)} (not in infer's output)")

    def prompt_phases(k_, b):
        m, k, t, pt, g = k_
        for n in PROMPT_PHASES:
            yield (f"pphase {device} {m} {k} {t} {pt} {key(n)} {b['pp'][n]:.3f}" if n in b["pp"]
                   else f"# missing: pphase {device} {m} {k} {t} {pt} {key(n)} (not in infer's output)")
    emit(best, order, run_ids, args[1] if args[0] == "--lines" else None, "--allow-unofficial" in args, [runs, gen_phases, prompt_phases])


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
        b = best.setdefault((f[4], int(f[0][2:]), int(m.group(1))), {"pp": {}, "runs": {None}})
        keep_best(b, "p", float(m.group(2)), lambda a, c: a > c)
        for n in PROMPT_PHASES:
            keep_best(b["pp"], n, phase_ms(sect, n), lambda a, c: a < c)
    order = sorted(best, key=lambda x: (MODELS.index(x[0]), x[1], x[2]))

    def runs(k_, b):
        mo, t, n = k_
        yield f"prompt {device} {mo} {kernel} {t} {n} {b['p']:.1f}"

    def phases(k_, b):
        mo, t, n = k_
        for ph in PROMPT_PHASES:
            yield (f"pphase {device} {mo} {kernel} {t} {n} {key(ph)} {b['pp'][ph]:.3f}" if ph in b["pp"]
                   else f"# missing: pphase {device} {mo} {kernel} {t} {n} {key(ph)} (not in infer's output)")
    # The text comes from scripts that write no result record: refused unless --allow-unofficial.
    emit(best, order, [None] if best else [], None, "--allow-unofficial" in args, [runs, phases])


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
