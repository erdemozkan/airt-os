# The truth check: real chats with native airtd simulating the machine it runs on (AIRT_DEVICE),
# against airtd's own `sim` for the same passes. Each round sends one chat to each model's daemon
# (all three kept running, models interleaved), only when the machine is quiet (quiet.py).
#
#   cargo build --release --no-default-features -p airtd
#   python3 crates/airt-engine/calibration/truth.py MODELS_DIR OUT.jsonl [--rounds 10] [--max 96]
#           [--device m3] [--threads 4] [--kernel dotprod] [--prompts] [--models smol,qwen,llama] [--wait SECONDS]
#           [--rest SECONDS] [--airtd PATH]
#   python3 crates/airt-engine/calibration/truth.py --table OUT.jsonl
#
# Chat mode: the "dragon" chat with a system prompt naming the round (so no two rounds share cache
# blocks, except Llama's fixed first block), --max tokens, greedy. --prompts: raw prompts of 16, 46,
# 106 and 226 tokens (the sweep's sentence, after a round number), one token generated.
# Generation speed is airtd's tokens_per_second; the prompt's time is the client's time to the
# first streamed token (airtd's prefill_ms is whole milliseconds), which also holds tokenizing and
# picking the first token (well under a millisecond here).
import json, os, socket, statistics as st, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet

MODELS = {"smol": "SmolLM2-135M-Instruct-Q8_0.gguf", "qwen": "Qwen3-0.6B-Q8_0.gguf", "llama": "Llama-3.2-1B-Instruct-Q4_K_M.gguf"}
USER = "Write a long, detailed story about a dragon who learns to bake bread."
SENTENCE = "The quick brown fox jumps over the lazy dog near the old river bank. "


def opt(args, name, default):
    return args[args.index(name) + 1] if name in args else default


def chat(sock, req):
    """Send one request; (the final frame, seconds to the first streamed token or to the final frame)."""
    s = socket.socket(socket.AF_UNIX)
    s.connect(sock)
    f = s.makefile("rwb")
    t0 = time.perf_counter()
    f.write(json.dumps(req).encode() + b"\n")
    f.flush()
    first = None
    while True:
        d = json.loads(f.readline())
        if first is None:
            first = time.perf_counter() - t0
        if d["status"] != "token":
            s.close()
            return d, first


def measure(args):
    models_dir, out_path = args[0], args[1]
    rounds, max_tokens = int(opt(args, "--rounds", "10")), int(opt(args, "--max", "96"))
    prompts = "--prompts" in args
    run_dir = os.path.abspath(out_path) + ".run"
    os.makedirs(run_dir, exist_ok=True)
    env = dict(os.environ, AIRT_DEVICE=opt(args, "--device", "m3"), AIRT_THREADS=opt(args, "--threads", "4"),
               AIRT_DEVICE_THREADS=opt(args, "--threads", "4"), AIRT_KERNEL=opt(args, "--kernel", "dotprod"))
    procs, socks = [], {}
    only = opt(args, "--models", ",".join(MODELS)).split(",")
    for m, f in MODELS.items():
        if m not in only:
            continue
        sock = f"/tmp/airt-truth-{os.getpid()}-{m}.sock"  # short: socket paths are limited to 104 bytes
        e = dict(env, AIRT_SOCKET=sock, AIRT_SWAP=f"{run_dir}/{m}.swap", AIRT_AUDIT_LOG=f"{run_dir}/audit.jsonl", AIRT_MODEL=f"{models_dir}/{f}")
        procs.append(subprocess.Popen([opt(args, "--airtd", "target/release/airtd")], env=e, stdout=subprocess.DEVNULL, stderr=open(f"{run_dir}/{m}.log", "a")))
        socks[m] = sock
    try:
        for sock in socks.values():
            while not os.path.exists(sock):
                time.sleep(0.1)
        out = open(out_path, "a")
        rest = float(opt(args, "--rest", "60"))
        for r in range(rounds + 1):  # round 0 warms up
            if r > 0:
                # The M3 Air slows down under seconds of sustained 4-core load and needs a rest to recover
                # (calibration/heat.py, COST-MODEL.md): idle before every round, then the quiet gate.
                time.sleep(rest)
            s = quiet.wait_quiet(max_wait_s=int(opt(args, "--wait", "1800")), every_s=5, log=lambda x: print(x, flush=True))
            if s is None:
                print("the machine did not get quiet; stopping", flush=True)
                return
            for m in socks:
                reqs = ([{"op": "chat", "raw": True, "prompt": f"{r:03d} " + SENTENCE * k, "max_tokens": 1} for k in [1, 3, 7, 15]] if prompts
                        else [{"op": "chat", "system": f"You are assistant number {r}. Answer at length.", "prompt": USER, "max_tokens": max_tokens}])
                for req in reqs:
                    d, first = chat(socks[m], req)
                    out.write(json.dumps({"round": r, "model": m, "mode": "prompts" if prompts else "chat", "first_s": first, "done": d,
                                          "before": quiet.describe(s), "after_loud": quiet.state()[2]}) + "\n")
                    out.flush()
            print(f"round {r} done [{quiet.describe(s)}]", flush=True)
    finally:
        for p in procs:
            p.terminate()
        for sock in socks.values():
            if os.path.exists(sock):
                os.remove(sock)


def table(args):
    """Per model (and prompt length): simulated against measured, as speeds, each run against its own sim."""
    rows = [json.loads(l) for l in open(args[1])]
    rows = [r for r in rows if r["round"] > 0 and not r.get("after_loud")]
    groups = {}
    for r in rows:
        d = r["done"]
        size = round(d["prompt_tokens"], -1) if r["mode"] == "prompts" else 0
        groups.setdefault((r["model"], r["mode"], size), []).append(r)
    pct = lambda x: f"{100 * (x - 1):+.1f}%"
    for (m, mode, size), rs in sorted(groups.items(), key=lambda x: (list(MODELS).index(x[0][0]), x[0][2])):
        out = []
        if mode == "chat":
            g = [r["done"]["tokens_per_second"] for r in rs]
            # simulated speed over measured speed, run by run
            ratio = [r["done"]["generated_tokens"] * 1e3 / r["done"]["sim"]["generate_ms"] / r["done"]["tokens_per_second"] for r in rs]
            sg = st.median(r["done"]["generated_tokens"] * 1e3 / r["done"]["sim"]["generate_ms"] for r in rs)
            out.append(f"generation sim {sg:.1f} tok/s, measured best {max(g):.1f} median {st.median(g):.1f} (range {min(g):.1f}-{max(g):.1f}); "
                       f"sim vs best {pct(min(ratio))}, vs median {pct(st.median(ratio))}; tokens {sorted(set(r['done']['generated_tokens'] for r in rs))}, "
                       f"stops {sorted(set(r['done']['stop'] for r in rs))}")
        n = [r["done"]["prompt_tokens"] - r["done"]["reused_tokens"] for r in rs]
        p = [k / r["first_s"] for k, r in zip(n, rs)]
        ratio = [r["first_s"] / (r["done"]["sim"]["prefill_ms"] / 1e3) for r in rs]
        out.append(f"prompt ({min(n)}-{max(n)} computed) sim {st.median(k * 1e3 / r['done']['sim']['prefill_ms'] for k, r in zip(n, rs)):.1f} tok/s, "
                   f"measured best {max(p):.1f} median {st.median(p):.1f}; sim vs best {pct(min(ratio))}, vs median {pct(st.median(ratio))}")
        print(f"{m:<6} {len(rs):>2} runs: " + "; ".join(out))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        print("see the comment at the top of this file")
        sys.exit(2)
    table(a) if a[0] == "--table" else measure(a)
