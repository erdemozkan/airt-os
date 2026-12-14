# The VM comparison behind os-image/bench-vm.sh (see there for the options): the same image and
# disks booted under QEMU (HVF) and under libkrun (Alpine's kernel and libkrunfw's), and, on request,
# the image with our own kernel under both (qemu-airt, krun-airt), N rounds in alternating order. Per boot: launch -> "airtd ready", the model's load time (airtd's own line),
# chat generation speed through the gateway from the Mac (streamed, temperature 0, fixed prompt
# and max tokens; first to last token), and the VM process's peak RSS. Every round is gated on
# crates/airt-engine/calibration/quiet.py; a round whose gate fails still runs but is marked
# unofficial. With record.py there, the run also gets its record (official or not, and why).
#
# Standard library only.
import argparse, json, os, re, secrets, shutil, signal, statistics, subprocess, sys, threading, time
import urllib.request

sys.dont_write_bytecode = True  # no __pycache__ next to quiet.py / record.py
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAL = os.path.join(ROOT, "crates", "airt-engine", "calibration")
sys.path.insert(0, CAL)
import quiet  # noqa: E402

try:
    import record  # noqa: E402
except ImportError:
    record = None

PROMPT = "Count from 1 to 300, separated by commas."
VMS = ("qemu", "krun-alpine", "krun-krunfw", "qemu-airt", "krun-airt")
DEFAULT_VMS = ("qemu", "krun-alpine", "krun-krunfw")
E2 = "/opt/homebrew/opt/e2fsprogs/sbin"


def log(msg):
    print(f"[bench-vm] {msg}", flush=True)


def clone(src, dst):
    """A copy of a disk, as an APFS clone when possible (instant, no space)."""
    if os.path.exists(dst):
        os.remove(dst)
    if subprocess.run(["cp", "-c", src, dst], capture_output=True).returncode != 0:
        shutil.copyfile(src, dst)


def rss_kib(pid):
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else None


class Peak(threading.Thread):
    """Polls a process's RSS every 50 ms until stopped; keeps the peak."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.peak, self.stop_ = pid, None, threading.Event()

    def run(self):
        while not self.stop_.is_set():
            r = rss_kib(self.pid)
            if r is None:
                break
            self.peak = r if self.peak is None else max(self.peak, r)
            time.sleep(0.05)


def helper_pid(port):
    """The libkrun network helper (a display-less QEMU forwarding 127.0.0.1:port)."""
    out = subprocess.run(["pgrep", "-f", f"hostfwd=tcp:127.0.0.1:{port}-"], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def chat(port, key, max_tokens, timeout=300):
    """One streamed chat: (completion tokens, generation tok/s first->last token, time to first token s, total s)."""
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": max_tokens,
                       "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    tokens = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            if d.get("usage"):
                tokens = d["usage"].get("completion_tokens")
            for c in d.get("choices") or []:
                if (c.get("delta") or {}).get("content"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    chunks += 1
    total = time.perf_counter() - t0
    n = tokens if tokens is not None else chunks
    rate = (n - 1) / (last - first) if first and last and last > first and n > 1 else None
    return n, rate, (first - t0) if first else None, total


def wait_for(pred, timeout, every=0.01):
    t_end = time.time() + timeout
    while time.time() < t_end:
        v = pred()
        if v:
            return v
        time.sleep(every)
    return None


def boot_once(a, vm, model, models_disk, data_tmpl, key, port, work):
    tag = f"{vm}-{model}"
    logf = os.path.join(work, f"{tag}.console.log")
    pidf = os.path.join(work, f"{tag}.pid")
    data = os.path.join(work, f"{tag}.data.img")
    for p in (logf, pidf):
        if os.path.exists(p):
            os.remove(p)
    clone(data_tmpl, data)
    common = ["--models", models_disk, "--data", data, "--port", str(port), "--mem", str(a.mem), "--cpus", str(a.cpus),
              "--log", logf, "--pidfile", pidf]
    # The *-airt VMs boot the image with our own kernel (the default build), the others the Alpine-kernel
    # image (AIRT_KERNEL=alpine, *-alpinek.img).
    image = a.airt_image if vm.endswith("-airt") else a.image
    if vm.startswith("qemu"):
        cmd = [os.path.join(ROOT, "os-image", "run-qemu.sh"), "--direct", "--append", "quiet", "--net"] + common + [image]
    else:
        cmd = [os.path.join(ROOT, "os-image", "run-libkrun.sh"), "--kernel", vm.split("-", 1)[1]] + common
        if vm == "krun-airt" and a.airt_kernel:
            cmd += ["--airt-kernel", a.airt_kernel]
        cmd += [image]
    m = {"vm": vm, "model": model, "port": port}
    miss = {}
    t_launch = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=open(os.path.join(work, f"{tag}.run.log"), "w"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    vm_pid = None
    try:
        def pid_ready():
            try:
                with open(pidf) as f:
                    t = f.read().strip()
                return int(t) if t.isdigit() else None
            except OSError:
                return None
        vm_pid = wait_for(lambda: pid_ready() if proc.poll() is None else -1, 60)
        if not vm_pid or vm_pid < 0:
            raise RuntimeError(f"{vm} did not start (see {work}/{tag}.run.log)")
        t_vm = time.time()
        peak = Peak(vm_pid)
        peak.start()

        def console():
            try:
                with open(logf, errors="replace") as f:
                    return f.read()
            except OSError:
                return ""
        ready = wait_for(lambda: "[init] airtd ready" in console() or proc.poll() is not None, a.boot_timeout)
        t_ready = time.time()
        text = console()
        if not ready or "[init] airtd ready" not in text:
            raise RuntimeError(f"{vm}: no 'airtd ready' in {a.boot_timeout} s (see {logf})")
        m["launch_to_ready_s"] = round(t_ready - t_launch, 3)
        m["vm_start_to_ready_s"] = round(t_ready - t_vm, 3)
        lm = re.search(r"airtd: model .* loaded from \S+ \(([\d.]+) MiB, (\d+) ms", text)
        m["model_mib"] = float(lm.group(1)) if lm else None
        m["model_load_ms"] = int(lm.group(2)) if lm else None
        if not lm:
            miss["model_load_ms"] = "no 'airtd: model ... loaded' line on the console"

        ok = wait_for(lambda: _health(port), 60, every=0.1)
        if not ok:
            raise RuntimeError(f"{vm}: the gateway did not answer on 127.0.0.1:{port}")
        m["launch_to_gateway_s"] = round(time.time() - t_launch, 3)
        chats = []
        for i in range(a.chats + 1):  # the first one warms up and is not counted
            n, rate, ttft, total = chat(port, key, a.max_tokens)
            if i:
                chats.append({"tokens": n, "tok_s": None if rate is None else round(rate, 2),
                              "ttft_s": None if ttft is None else round(ttft, 3), "total_s": round(total, 3)})
        m["chats"] = chats
        rates = [c["tok_s"] for c in chats if c["tok_s"]]
        m["gen_tok_s"] = round(statistics.median(rates), 2) if rates else None
        if not rates:
            miss["gen_tok_s"] = "no chat produced two or more tokens"
        if vm.startswith("krun"):
            hp = helper_pid(port)
            m["net_helper_rss_mib"] = round(rss_kib(hp) / 1024, 1) if hp and rss_kib(hp) else None
        peak.stop_.set()
        peak.join(1)
        m["peak_rss_mib"] = round(peak.peak / 1024, 1) if peak.peak else None
    finally:
        if vm_pid and vm_pid > 0:
            try:
                os.kill(vm_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        if os.path.exists(data):
            os.remove(data)
    return m, miss


def _health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def main():
    p = argparse.ArgumentParser(prog="bench-vm.sh")
    p.add_argument("--image", default=os.path.join(ROOT, "dist", "airt-os-arm64-alpinek.img"))
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--vms", default=",".join(DEFAULT_VMS))
    p.add_argument("--airt-image", default=os.path.join(ROOT, "dist", "airt-os-arm64.img"))
    p.add_argument("--airt-kernel", default=os.environ.get("AIRT_KERNEL_IMAGE") or None)
    p.add_argument("--model", action="append", default=None, metavar="NAME=GGUF")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--chats", type=int, default=2)
    p.add_argument("--mem", type=int, default=2048)
    p.add_argument("--cpus", type=int, default=4)
    p.add_argument("--port", type=int, default=18190)
    p.add_argument("--work", default=os.path.join(ROOT, "dist", "bench-vm"))
    p.add_argument("--out", default=None)
    p.add_argument("--boot-timeout", type=int, default=300)
    p.add_argument("--wait-quiet", type=int, default=0, metavar="S")
    a = p.parse_args()
    vms = [v for v in a.vms.split(",") if v]
    for v in vms:
        if v not in VMS:
            p.error(f"--vms: {v} is not one of {', '.join(VMS)}")
    if any(not v.endswith("-airt") for v in vms) and not os.path.isfile(a.image):
        p.error(f"no image at {a.image} (AIRT_MODELS=none AIRT_KERNEL=alpine ./os-image/build-image.sh arm64)")
    if any(v.endswith("-airt") for v in vms):
        if not os.path.isfile(a.airt_image):
            p.error(f"no airt image at {a.airt_image} (AIRT_MODELS=none ./os-image/build-image.sh arm64)")
        if a.airt_kernel and not os.path.isfile(a.airt_kernel):
            p.error(f"no kernel at {a.airt_kernel} (--airt-kernel)")
    models = a.model or [f"smollm2={ROOT}/dist/cache/models/SmolLM2-135M-Instruct-Q8_0.gguf",
                         f"qwen3-0.6b={ROOT}/dist/cache/models/Qwen3-0.6B-Q8_0.gguf"]
    models = [tuple(s.split("=", 1)) for s in models]
    os.makedirs(a.work, exist_ok=True)
    out = a.out or os.path.join(a.work, time.strftime("bench-vm-%Y%m%dT%H%M%S.jsonl"))

    # Disks: one models disk per model (airtd loads the first *.gguf), one data disk template with
    # the gateway on and a fresh key; each boot gets its own clone of the template.
    disks = {}
    for name, gguf in models:
        if not os.path.isfile(gguf):
            p.error(f"no model at {gguf}")
        d = os.path.join(a.work, f"models-{name}.img")
        if not os.path.exists(d) or os.path.getmtime(d) < os.path.getmtime(gguf):
            if os.path.exists(d):
                os.remove(d)
            log(f"making {d}")
            subprocess.run([os.path.join(ROOT, "os-image", "make-models-disk.sh"), d, gguf], check=True, stdout=subprocess.DEVNULL)
        disks[name] = d
    key = "sk-bench-" + secrets.token_hex(16)
    keys = os.path.join(a.work, "gateway-keys")
    settings = os.path.join(a.work, "settings")
    data_tmpl = os.path.join(a.work, "data-template.img")
    fd = os.open(keys, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.write(fd, (key + "\n").encode())
    os.close(fd)
    with open(settings, "w") as f:
        f.write("NET=dhcp\nGATEWAY=on\n")
    if os.path.exists(data_tmpl):
        os.remove(data_tmpl)
    subprocess.run([os.path.join(ROOT, "os-image", "make-data-disk.sh"), data_tmpl, "128", settings, keys], check=True,
                   stdout=subprocess.DEVNULL)

    if "krun-airt" in vms and not a.airt_kernel:
        log("krun-airt: no --airt-kernel (or AIRT_KERNEL_IMAGE): run-libkrun.sh boots dist/kernel/arm64/Image-airt when "
            "the image's vmlinuz is from that build, else the image's own vmlinuz (EFI zboot)")
    rec = record.Record("bench-vm", sys.argv[1:], out) if record else None
    if rec:
        rec.require(a.rounds >= 3, f"too few rounds: {a.rounds} of the 3 needed")
    results = []
    port = a.port
    try:
        with open(out, "a") as raw:
            for r in range(1, a.rounds + 1):
                s = quiet.wait_quiet(a.wait_quiet, 30, log) if a.wait_quiet else quiet.state()
                s = s or quiet.state()
                official = quiet.is_quiet(s)
                log(f"round {r}/{a.rounds}: gate {'quiet' if official else 'NOT quiet (round unofficial)'}: {quiet.describe(s)}")
                if rec:
                    rec.gate_before(s)
                k = (r - 1) % len(vms)
                order = vms[k:] + vms[:k]  # alternate which VM goes first
                for vm in order:
                    for name, _ in models:
                        port += 1
                        before = quiet.state()
                        try:
                            m, miss = boot_once(a, vm, name, disks[name], data_tmpl, key, port, a.work)
                        except Exception as e:  # one failed boot does not end the run
                            m, miss = {"vm": vm, "model": name, "error": str(e)}, {}
                            log(f"  {vm} {name}: FAILED: {e}")
                        after = quiet.state()
                        m["round"] = r
                        m["round_official"] = official and quiet.is_quiet(before) and after[2] is None and "error" not in m
                        m["gate_before"] = quiet.describe(before)
                        m["gate_after"] = quiet.describe(after)
                        if rec:
                            rec.measure(m, after=after, missing=miss)
                        raw.write(json.dumps(m) + "\n")
                        raw.flush()
                        results.append(m)
                        if "error" not in m:
                            log(f"  {vm:12} {name:11} ready {m['launch_to_ready_s']:.2f} s (VM process {m['vm_start_to_ready_s']:.2f} s), "
                                f"load {m['model_load_ms']} ms, {m['gen_tok_s']} tok/s, peak RSS {m['peak_rss_mib']} MiB"
                                + (f" (+ net helper {m.get('net_helper_rss_mib')} MiB)" if vm.startswith("krun") else "")
                                + ("" if m["round_official"] else "  [unofficial]"))
    finally:
        if rec:
            if not all(m.get("round_official") for m in results):
                rec.unofficial("a round's quiet gate failed or a boot failed")
            rec.finish()

    # Summary: medians over the rounds, official rounds only when there are any.
    print()
    print(f"{'vm':12} {'model':11} {'rounds':>6} {'ready s':>8} {'load ms':>8} {'tok/s':>8} {'peak MiB':>9}  note")
    for vm in vms:
        for name, _ in models:
            rows = [m for m in results if m["vm"] == vm and m["model"] == name and "error" not in m]
            off = [m for m in rows if m["round_official"]]
            use = off or rows
            note = "" if off else ("UNOFFICIAL (no quiet round)" if rows else "no successful boot")

            def med(k):
                v = [m[k] for m in use if m.get(k) is not None]
                return f"{statistics.median(v):.2f}" if v else "-"
            print(f"{vm:12} {name:11} {len(use):>6} {med('launch_to_ready_s'):>8} {med('model_load_ms'):>8} "
                  f"{med('gen_tok_s'):>8} {med('peak_rss_mib'):>9}  {note}")
    print(f"\nraw results: {out}")


if __name__ == "__main__":
    main()
