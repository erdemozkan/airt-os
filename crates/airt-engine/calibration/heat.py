# Sustained-load check: after the quiet gate and a rest, the same 448-token generation N times back to back
# (no gate, no rest between them), with phase times per 32-token window, so a slowdown with elapsed time
# under continuous load shows apart from position (a T run, --fixed-pos) and apart from the model.
#
#   cargo build --release --no-default-features -p airt-engine --example infer
#   python3 crates/airt-engine/calibration/heat.py MODELS_DIR OUT.txt [--plan MODEL:T;MODEL:T] [--repeats 5]
#           [--rest 60] [--kernel dotprod] [--kind L|T] [--dry]
#
# Per plan entry: wait for quiet.py, rest --rest seconds (idle), then --repeats runs back to back. Output in
# longrun.py's format ("== KIND MODEL threads=T layer round R", then infer's output; R counts the repeats), plus
# "# heat: seconds since the block started" before each run. --dry: no quiet gate and 16 tokens a run (to try
# the script and its record, not to measure).
#
# Result record (record.py, README.md): every invocation writes OUT.txt.records/heat-RUN.json (the run id is
# also on each "# heat:" line) and says OFFICIAL or "UNOFFICIAL: reasons" at the end. Unofficial here, besides
# the shared rules: --repeats under 3, --rest under 30 s, --dry, a model file missing, the gate timing out, a
# repeat whose output has no "prompt: ... generated" line, or another program loud (or AC off) right after any
# repeat. The load average after a block is recorded but not judged: the block itself raises it.
import os, subprocess, sys, time

sys.dont_write_bytecode = True  # no __pycache__ in the tree (it would count as uncommitted engine code)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet, record
from longrun import INFER, USER, chat_text, run_numbers

MIN_REPEATS, MIN_REST = 3, 30


def main(args):
    if len(args) < 2:
        print("usage: heat.py MODELS_DIR OUT.txt [--plan MODEL:T;MODEL:T] [--repeats 5] [--rest 60] [--kind L|T] [--dry]")
        sys.exit(2)
    opt = lambda name, default: args[args.index(name) + 1] if name in args else default
    models_dir, out = args[0], args[1]
    plan = [(m, int(t)) for part in opt("--plan", "Llama-3.2-1B-Instruct-Q4_K_M:4;Qwen3-0.6B-Q8_0:4").split(";") for m, t in [part.split(":")]]
    repeats, rest, kernel, kind = int(opt("--repeats", "5")), float(opt("--rest", "60")), opt("--kernel", "dotprod"), opt("--kind", "L")
    dry = "--dry" in args
    tokens = "16" if dry else "448"
    extra = ["--fixed-pos"] if kind == "T" else []
    with record.Record("heat", args, out, binary_path=INFER) as rec, open(out, "a") as f:
        rec.require(not dry, "--dry: no quiet gate, 16 tokens a run")
        rec.require(repeats >= MIN_REPEATS, f"--repeats {repeats}: fewer than {MIN_REPEATS}")
        rec.require(rest >= MIN_REST, f"--rest {rest:g}: less than {MIN_REST} s")
        for model, _ in plan:
            rec.require(os.path.isfile(os.path.join(models_dir, model + ".gguf")), f"model missing: {os.path.join(models_dir, model + '.gguf')}")
        empty = 0
        for model, threads in plan:
            s = quiet.state() if dry else quiet.wait_quiet(max_wait_s=36000, every_s=5, log=lambda x: print(x, flush=True))
            if s is None:
                print("never quiet; stopping", flush=True)
                rec.unofficial("stopped early: the machine did not get quiet within 36000 s")
                return
            rec.gate_before(s)
            time.sleep(rest)
            t0 = time.time()
            for r in range(1, repeats + 1):
                cmd = [INFER, os.path.join(models_dir, model + ".gguf"), chat_text(model, USER), tokens, f"--threads={threads}",
                       "--profile", "--warm", "--window=32", *extra]
                start = time.time() - t0
                p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, AIRT_KERNEL=kernel))
                after = quiet.state()
                f.write(f"== {kind} {model} threads={threads} layer round {r}\n# heat: {start:.1f} s into the block; before: {quiet.describe(s)}; after: {quiet.describe(after)}; run: {rec.id}\n{p.stderr}\n")
                f.flush()
                vals, missing = run_numbers(p)
                empty += bool(missing)
                rec.measure({"kind": kind, "model": model, "threads": threads, "repeat": r, "seconds_into_block": round(start, 1),
                             "tokens": int(tokens), **vals}, after=after, missing=missing)
                line = next((l for l in p.stderr.splitlines() if l.startswith("prompt: ") and "generated" in l), p.stderr[-200:])
                print(f"{kind} {model[:7]} t{threads} repeat {r} at {start:.1f} s: {line}", flush=True)
        rec.require(not empty, f"{empty} repeats without a 'prompt: ... generated' line")


if __name__ == "__main__":
    main(sys.argv[1:])
