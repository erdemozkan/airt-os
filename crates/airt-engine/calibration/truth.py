# The truth check: real chats with native airtd simulating the machine it runs on (AIRT_DEVICE),
# against airtd's own `sim` for the same passes. Each round sends one chat to each model's daemon
# (all three kept running, models interleaved), only when the machine is quiet (quiet.py).
#
#   cargo build --release --no-default-features -p airtd
#   python3 crates/airt-engine/calibration/truth.py MODELS_DIR OUT.jsonl [--rounds 10] [--max 96]
#           [--device m3] [--threads 4] [--kernel dotprod] [--prompts] [--models smol,qwen,llama] [--wait SECONDS]
#           [--rest SECONDS] [--airtd PATH] [--dry]
#   python3 crates/airt-engine/calibration/truth.py --table OUT.jsonl
#
# Result record (record.py, README.md): every measuring run writes OUT.jsonl.records/truth-RUN.json and
# says OFFICIAL or "UNOFFICIAL: reasons" at the end; --table marks the rows of unofficial runs. Unofficial
# here, besides the shared rules (with the code of airtd and the crates it uses counted as engine code):
# --rounds under 5, --rest under 30 s, --max under 32 in chat mode, --dry (no quiet gate), a model file
# missing, a daemon that exits before it listens, the gate timing out, a final frame without airtd's
# numbers or its `sim`, or a model (and prompt length) with fewer than 5 clean rounds (round 0, the
# warm-up, and rounds with a loud program after them do not count).
#
# Chat mode: the "dragon" chat with a system prompt naming the round (so no two rounds share cache
# blocks, except Llama's fixed first block), --max tokens, greedy. --prompts: raw prompts of 16, 46,
# 106 and 226 tokens (the sweep's sentence, after a round number), one token generated.
# Generation speed is airtd's tokens_per_second; the prompt's time is the client's time to the
# first streamed token (airtd's prefill_ms is whole milliseconds), which also holds tokenizing and
# picking the first token (well under a millisecond here).
import json, os, socket, statistics as st, subprocess, sys, time

sys.dont_write_bytecode = True  # no __pycache__ in the tree (it would count as uncommitted engine code)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet, record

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


MIN_ROUNDS, MIN_REST, MIN_MAX = 5, 30, 32


def measure(args):
    models_dir, out_path = args[0], args[1]
    rounds, max_tokens = int(opt(args, "--rounds", "10")), int(opt(args, "--max", "96"))
    prompts = "--prompts" in args
    dry = "--dry" in args
    rest = float(opt(args, "--rest", "60"))
    run_dir = os.path.abspath(out_path) + ".run"
    os.makedirs(run_dir, exist_ok=True)
    env = dict(os.environ, AIRT_DEVICE=opt(args, "--device", "m3"), AIRT_THREADS=opt(args, "--threads", "4"),
               AIRT_DEVICE_THREADS=opt(args, "--threads", "4"), AIRT_KERNEL=opt(args, "--kernel", "dotprod"))
    procs, socks = {}, {}
    only = opt(args, "--models", ",".join(MODELS)).split(",")
    airtd = opt(args, "--airtd", "target/release/airtd")
    with record.Record("truth", sys.argv[1:], out_path, binary_path=airtd, code_paths=record.AIRTD_PATHS, drops_loud=True) as rec:
        rec.require(not dry, "--dry: no quiet gate")
        rec.require(rounds >= MIN_ROUNDS, f"--rounds {rounds}: fewer than {MIN_ROUNDS}")
        rec.require(rest >= MIN_REST, f"--rest {rest:g}: less than {MIN_REST} s")
        rec.require(prompts or max_tokens >= MIN_MAX, f"--max {max_tokens}: fewer than {MIN_MAX} tokens")
        for m, f in MODELS.items():
            if m not in only:
                continue
            if not rec.require(os.path.isfile(f"{models_dir}/{f}"), f"model missing: {models_dir}/{f}"):
                continue
            sock = f"/tmp/airt-truth-{os.getpid()}-{m}.sock"  # short: socket paths are limited to 104 bytes
            e = dict(env, AIRT_SOCKET=sock, AIRT_SWAP=f"{run_dir}/{m}.swap", AIRT_AUDIT_LOG=f"{run_dir}/audit.jsonl", AIRT_MODEL=f"{models_dir}/{f}")
            procs[m] = subprocess.Popen([airtd], env=e, stdout=subprocess.DEVNULL, stderr=open(f"{run_dir}/{m}.log", "a"))
            socks[m] = sock
        clean = {}
        try:
            for m, sock in list(socks.items()):
                while not os.path.exists(sock):
                    if procs[m].poll() is not None:
                        rec.unofficial(f"airtd for {m} exited (code {procs[m].returncode}) before it listened; see {run_dir}/{m}.log")
                        del socks[m]
                        break
                    time.sleep(0.1)
            out = open(out_path, "a")
            for r in range(rounds + 1):  # round 0 warms up
                if r > 0:
                    # The M3 Air slows down under seconds of sustained 4-core load and needs a rest to recover
                    # (calibration/heat.py, COST-MODEL.md): idle before every round, then the quiet gate.
                    time.sleep(rest)
                s = quiet.state() if dry else quiet.wait_quiet(max_wait_s=int(opt(args, "--wait", "1800")), every_s=5, log=lambda x: print(x, flush=True))
                if s is None:
                    print("the machine did not get quiet; stopping", flush=True)
                    rec.unofficial(f"stopped early: the machine did not get quiet within {opt(args, '--wait', '1800')} s (round {r})")
                    return
                rec.gate_before(s)
                for m in socks:
                    reqs = ([{"op": "chat", "raw": True, "prompt": f"{r:03d} " + SENTENCE * k, "max_tokens": 1} for k in [1, 3, 7, 15]] if prompts
                            else [{"op": "chat", "system": f"You are assistant number {r}. Answer at length.", "prompt": USER, "max_tokens": max_tokens}])
                    for i, req in enumerate(reqs):
                        d, first = chat(socks[m], req)
                        after = quiet.state()
                        out.write(json.dumps({"round": r, "model": m, "mode": "prompts" if prompts else "chat", "first_s": first, "done": d,
                                              "run_id": rec.id, "before": quiet.describe(s), "after_loud": after[2]}) + "\n")
                        out.flush()
                        sim = d.get("sim") if isinstance(d.get("sim"), dict) else {}
                        vals = {"round": r, "model": m, "mode": "prompts" if prompts else "chat", "request": i, "status": d.get("status"),
                                "first_s": first, "prompt_tokens": d.get("prompt_tokens"), "reused_tokens": d.get("reused_tokens"),
                                "generated_tokens": d.get("generated_tokens"), "tokens_per_second": d.get("tokens_per_second"),
                                "sim_prefill_ms": sim.get("prefill_ms"), "sim_generate_ms": sim.get("generate_ms")}
                        missing = {k: f"not in airtd's final frame (status {d.get('status')!r})" for k, v in vals.items() if v is None}
                        rec.measure(vals, after=after, missing=missing)
                        if missing:
                            rec.unofficial(f"airtd's final frames lack numbers (e.g. {m} round {r}: {', '.join(missing)})")
                        elif r > 0 and not after[2]:
                            size = round(d["prompt_tokens"], -1) if prompts else 0
                            clean[(m, size)] = clean.get((m, size), 0) + 1
                print(f"round {r} done [{quiet.describe(s)}]", flush=True)
        finally:
            for p in procs.values():
                p.terminate()
            for sock in socks.values():
                if os.path.exists(sock):
                    os.remove(sock)
            for m in socks:
                sizes = sorted({k[1] for k in clean if k[0] == m})
                rec.require(sizes, f"{m}: no clean rounds")
                for size in sizes:
                    n = clean.get((m, size), 0)
                    rec.require(n >= MIN_ROUNDS, f"{m}{f' at about {size} tokens' if prompts else ''}: {n} clean rounds, fewer than {MIN_ROUNDS}")


def table(args):
    """Per model (and prompt length): simulated against measured, as speeds, each run against its own sim."""
    rows = [json.loads(l) for l in open(args[1])]
    rows = [r for r in rows if r["round"] > 0 and not r.get("after_loud")]
    # A final frame without the numbers (an error) is left out and counted, not read as zero.
    need = ("prompt_tokens", "reused_tokens", "generated_tokens", "tokens_per_second", "stop")
    bad = [r for r in rows if any(r["done"].get(k) is None for k in need) or not isinstance(r["done"].get("sim"), dict)]
    rows = [r for r in rows if r not in bad]
    if bad:
        print(f"left out: {len(bad)} runs whose final frame lacks airtd's numbers")
    records_ = record.load_records(args[1])
    for rid in sorted({r.get("run_id") for r in rows}, key=str):
        why = record.unofficial_reasons(rid, records_)
        if why:
            print(f"UNOFFICIAL rows ({'run ' + rid if rid else 'no run id'}): {'; '.join(why)}")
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
