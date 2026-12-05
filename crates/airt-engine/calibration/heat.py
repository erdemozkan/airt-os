# Sustained-load check: after the quiet gate and a rest, the same 448-token generation N times back to back
# (no gate, no rest between them), with phase times per 32-token window, so a slowdown with elapsed time
# under continuous load shows apart from position (a T run, --fixed-pos) and apart from the model.
#
#   cargo build --release --no-default-features -p airt-engine --example infer
#   python3 crates/airt-engine/calibration/heat.py MODELS_DIR OUT.txt [--plan MODEL:T;MODEL:T] [--repeats 5]
#           [--rest 60] [--kernel dotprod] [--kind L|T]
#
# Per plan entry: wait for quiet.py, rest --rest seconds (idle), then --repeats runs back to back. Output in
# longrun.py's format ("== KIND MODEL threads=T layer round R", then infer's output; R counts the repeats), plus
# "# heat: seconds since the block started" before each run.
import os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet
from longrun import INFER, USER, chat_text


def main(args):
    if len(args) < 2:
        print("usage: heat.py MODELS_DIR OUT.txt [--plan MODEL:T;MODEL:T] [--repeats 5] [--rest 60] [--kind L|T]")
        sys.exit(2)
    opt = lambda name, default: args[args.index(name) + 1] if name in args else default
    models_dir, out = args[0], args[1]
    plan = [(m, int(t)) for part in opt("--plan", "Llama-3.2-1B-Instruct-Q4_K_M:4;Qwen3-0.6B-Q8_0:4").split(";") for m, t in [part.split(":")]]
    repeats, rest, kernel, kind = int(opt("--repeats", "5")), float(opt("--rest", "60")), opt("--kernel", "dotprod"), opt("--kind", "L")
    extra = ["--fixed-pos"] if kind == "T" else []
    with open(out, "a") as f:
        for model, threads in plan:
            s = quiet.wait_quiet(max_wait_s=36000, every_s=5, log=lambda x: print(x, flush=True))
            if s is None:
                print("never quiet; stopping", flush=True)
                return
            time.sleep(rest)
            t0 = time.time()
            for r in range(1, repeats + 1):
                cmd = [INFER, os.path.join(models_dir, model + ".gguf"), chat_text(model, USER), "448", f"--threads={threads}",
                       "--profile", "--warm", "--window=32", *extra]
                start = time.time() - t0
                p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, AIRT_KERNEL=kernel))
                f.write(f"== {kind} {model} threads={threads} layer round {r}\n# heat: {start:.1f} s into the block; before: {quiet.describe(s)}; after: {quiet.describe(quiet.state())}\n{p.stderr}\n")
                f.flush()
                line = next((l for l in p.stderr.splitlines() if l.startswith("prompt: ") and "generated" in l), p.stderr[-200:])
                print(f"{kind} {model[:7]} t{threads} repeat {r} at {start:.1f} s: {line}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
