# Result records: every measuring run of sweep.py, truth.py, longrun.py and heat.py writes one JSON file
# that says what was measured and under what conditions, and whether the run is official. See README.md
# here for the rules; in short:
#
#   - a record holds the tool and its arguments, the machine, the git commit (with -dirty), the binary's
#     build (path, mtime, size, sha256), the power and thermal state, the quiet gate before and after,
#     start and end times, and the measurements;
#   - a run is UNOFFICIAL when any rule is broken (the gate not quiet, AC power lost, too few repeats,
#     a data source missing, engine code changed since the commit, ...); the reasons are listed;
#   - a value that could not be measured is null, with the reason under "missing"; never 0;
#   - only official runs reach measurements.txt (sweep.py --lines refuses the rest unless
#     --allow-unofficial, and then marks each such line with a comment line above it).
#
#   python3 -I crates/airt-engine/calibration/record.py --self-test    # the checks below
#   python3 -I crates/airt-engine/calibration/record.py --show FILE    # a record's verdict
#
# Standard library only.
import glob, hashlib, json, os, platform, re, subprocess, sys, time

sys.dont_write_bytecode = True  # no __pycache__ in the tree (it would count as uncommitted engine code)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quiet

SCHEMA = "airt-calibration-record/1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
# What the engine's numbers depend on: a change here that is not committed makes a run unofficial (the
# numbers would not belong to any commit). measurements.txt and the docs do not change any number.
ENGINE_PATHS = ["crates/airt-engine", "Cargo.toml", ".cargo"]
AIRTD_PATHS = ENGINE_PATHS + ["crates/airtd", "crates/airt-compute", "crates/airt-kv", "crates/airt-protocol", "crates/airt-sandbox"]
NOT_CODE = [":(exclude)crates/airt-engine/calibration/measurements.txt", ":(exclude,glob)**/*.md", ":(exclude,glob)**/__pycache__/**"]


def _run(cmd, cwd=None, timeout=10):
    """A command's stdout, or None when it cannot run or fails."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def now_iso(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() if t is None else t))


class Missing:
    """Values that could not be read: the value is None and the reason is kept by name."""

    def __init__(self):
        self.reasons = {}

    def value(self, name, v, reason):
        if v is None:
            self.reasons[name] = reason
        return v


# ---- what the run ran on -------------------------------------------------------------------------

def _sysctl(name):
    out = _run(["sysctl", "-n", name])
    return out.strip() if out and out.strip() else None


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def machine(miss):
    m = {"arch": platform.machine() or None, "kernel": platform.release() or None}
    m["model"] = miss.value("machine.model", _sysctl("hw.model"), "sysctl hw.model unreadable")
    m["chip"] = miss.value("machine.chip", _sysctl("machdep.cpu.brand_string"), "sysctl machdep.cpu.brand_string unreadable")
    m["logical_cpus"] = miss.value("machine.logical_cpus", _int(_sysctl("hw.ncpu")) or os.cpu_count(), "core count unreadable")
    m["physical_cpus"] = miss.value("machine.physical_cpus", _int(_sysctl("hw.physicalcpu")), "sysctl hw.physicalcpu unreadable")
    # Apple Silicon: perflevel0 = performance cores, perflevel1 = efficiency cores. One kind of core
    # (an Intel Mac) has no perflevel1: that is "absent", not zero efficiency cores.
    m["performance_cpus"] = miss.value("machine.performance_cpus", _int(_sysctl("hw.perflevel0.physicalcpu")), "no hw.perflevel0 (one kind of core)")
    m["efficiency_cpus"] = miss.value("machine.efficiency_cpus", _int(_sysctl("hw.perflevel1.physicalcpu")), "no hw.perflevel1 (one kind of core)")
    m["ram_bytes"] = miss.value("machine.ram_bytes", _int(_sysctl("hw.memsize")), "sysctl hw.memsize unreadable")
    sw = _run(["sw_vers"])
    if sw:
        kv = dict(l.split(":", 1) for l in sw.splitlines() if ":" in l)
        m["os"] = " ".join(kv.get(k, "").strip() for k in ("ProductName", "ProductVersion", "BuildVersion")).strip() or None
    else:
        m["os"] = None
    miss.value("machine.os", m["os"], "sw_vers unreadable")
    return m


def git_state(paths, root=ROOT):
    """The commit (with -dirty when anything in the tree is uncommitted) and the uncommitted files under `paths`
    (code the numbers depend on). Commit None when git cannot say."""
    head = _run(["git", "rev-parse", "HEAD"], cwd=root)
    status = _run(["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=root)
    if head is None or status is None:
        return {"commit": None, "dirty": None, "dirty_files": None, "code_dirty_files": None}
    code = _run(["git", "status", "--porcelain=v1", "--untracked-files=all", "--", *paths, *NOT_CODE], cwd=root)
    files = [l[3:] for l in status.splitlines() if l.strip()]
    code_files = None if code is None else [l[3:] for l in code.splitlines() if l.strip()]
    return {"commit": head.strip() + ("-dirty" if files else ""), "dirty": bool(files), "dirty_files": files[:50],
            "dirty_files_total": len(files), "code_paths": paths, "code_dirty_files": code_files}


def _newest_source(paths, root=ROOT):
    newest = None
    for p in paths:
        full = os.path.join(root, p)
        walk = [(os.path.dirname(full), [], [os.path.basename(full)])] if os.path.isfile(full) else os.walk(full)
        for d, dirs, names in walk:
            dirs[:] = [x for x in dirs if x not in ("target", "calibration")]
            for n in names:
                if n.endswith(".rs") or n == "Cargo.toml" or n.endswith(".toml") and ".cargo" in d:
                    try:
                        t = os.path.getmtime(os.path.join(d, n))
                    except OSError:
                        continue
                    if newest is None or t > newest[0]:
                        newest = (t, os.path.relpath(os.path.join(d, n), root))
    return newest


def binary(path, paths, miss, root=ROOT):
    """The build that was measured: path, size, mtime and sha256, and whether its source changed after it."""
    full = os.path.abspath(path)
    if not os.path.isfile(full):
        miss.value("binary", None, f"{full} does not exist")
        return {"path": full, "exists": False}
    h = hashlib.sha256()
    with open(full, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    st = os.stat(full)
    # The crates' own sources only: the root Cargo.toml changes whenever a crate joins the workspace,
    # which does not change this binary (it still counts as engine code for the dirty check).
    newest = _newest_source([p for p in paths if p.startswith("crates/")], root)
    return {"path": full, "exists": True, "size": st.st_size, "mtime": now_iso(st.st_mtime), "sha256": h.hexdigest(),
            "newest_source": None if newest is None else {"file": newest[1], "mtime": now_iso(newest[0])},
            "older_than_source": None if newest is None else st.st_mtime < newest[0]}


def power(miss):
    batt = _run(["pmset", "-g", "batt"])
    p = {"source": None, "battery_percent": None, "low_power_mode": None}
    if batt is None:
        miss.value("power.source", None, "pmset -g batt unreadable")
    else:
        p["source"] = "battery" if "Battery Power" in batt else "AC" if "AC Power" in batt else None
        miss.value("power.source", p["source"], "pmset -g batt names neither AC nor battery")
        m = re.search(r"(\d+)%", batt)
        p["battery_percent"] = int(m.group(1)) if m else miss.value("power.battery_percent", None, "no battery")
    g = _run(["pmset", "-g"])
    m = re.search(r"^\s*(?:lowpowermode|powermode)\s+(\d+)", g or "", re.M)
    p["low_power_mode"] = (m.group(1) != "0") if m else miss.value("power.low_power_mode", None, "pmset -g has no lowpowermode line")
    return p


def thermal(miss):
    out = _run(["pmset", "-g", "therm"])
    if out is None:
        miss.value("thermal", None, "pmset -g therm unreadable")
        return None
    t = {"pmset_therm": [l.strip() for l in out.splitlines() if l.strip()]}
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    t["cpu_speed_limit_percent"] = int(m.group(1)) if m else miss.value("thermal.cpu_speed_limit_percent", None, "not reported (no limit recorded)")
    m = re.search(r"[Tt]hermal [Ww]arning [Ll]evel\s*=\s*(\d+)", out)
    t["thermal_warning_level"] = int(m.group(1)) if m else miss.value("thermal.thermal_warning_level", None, "none recorded")
    return t


def gate(s=None):
    """The quiet gate's state as JSON (quiet.state() now when `s` is None)."""
    s = quiet.state() if s is None else s
    load, top, loud = s
    return {"time": now_iso(), "load_1m": round(load, 2), "top": [{"name": n, "cpu_percent": c} for c, n in top],
            "loud": None if loud is None else {"name": loud[1], "cpu_percent": loud[0]},
            "quiet": quiet.is_quiet(s), "text": quiet.describe(s)}


def _battery_seen_between(t0, t1):
    try:
        with open(quiet.BATTERY_SEEN) as f:
            t = float(f.read().strip())
    except (OSError, ValueError):
        return False
    return t0 <= t <= t1


# ---- the record ----------------------------------------------------------------------------------

def run_id():
    return time.strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"


def record_dir(raw_output):
    """Records go next to the raw output: OUT.records/."""
    return os.path.abspath(raw_output) + ".records"


class Record:
    """One run of a tool. Use as `with Record(...) as rec:`; the record is written when the block ends,
    also when it ends with an error or Ctrl-C (then the run is unofficial)."""

    def __init__(self, tool, argv, raw_output, binary_path=None, code_paths=ENGINE_PATHS, drops_loud=False, root=ROOT):
        self.t0 = time.time()
        self.id = run_id()
        self.miss = Missing()
        self.reasons = []
        self.drops_loud = drops_loud  # the tool leaves out measurements with a loud gate after them itself
        self.d = {"schema": SCHEMA, "run_id": self.id, "tool": tool, "argv": list(argv), "cwd": os.getcwd(),
                  "raw_output": os.path.abspath(raw_output), "start": now_iso(self.t0), "end": None,
                  "machine": machine(self.miss), "git": git_state(code_paths, root),
                  "binary": None if binary_path is None else binary(binary_path, code_paths, self.miss, root),
                  "power_start": power(self.miss), "thermal_start": thermal(self.miss),
                  "gate_at_start": gate(), "gate_before": None, "gate_after": None,
                  "limits": {"max_load": quiet.MAX_LOAD, "max_cpu_percent": quiet.MAX_CPU, "settle_s": quiet.SETTLE_S},
                  "measurements": []}
        self.path = os.path.join(record_dir(raw_output), f"{tool}-{self.id}.json")

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is not None:
            self.unofficial(f"stopped early: {kind.__name__}{': ' + str(value) if str(value) else ''}")
        self.finish()
        return False

    def unofficial(self, reason):
        if reason not in self.reasons:
            self.reasons.append(reason)

    def require(self, ok, reason):
        if not ok:
            self.unofficial(reason)
        return ok

    def gate_before(self, s):
        """The gate a measurement started under; the first one is the run's "gate before"."""
        if self.d["gate_before"] is None and s is not None:
            self.d["gate_before"] = gate(s)

    def measure(self, m, after=None, missing=None):
        """One measurement: a dict of values (None for what could not be measured, its reason in `missing`),
        and the gate right after it (`quiet.state()`)."""
        m = dict(m)
        if missing:
            m["missing"] = {k: v for k, v in missing.items()}
            for k in missing:
                m.setdefault(k, None)
        if after is not None:
            g = gate(after)
            m["gate_after"] = {"loud": g["loud"], "load_1m": g["load_1m"]}
        self.d["measurements"].append(m)
        return m

    def verdict(self):
        """The reasons the run is unofficial (empty: official), from the rules every tool shares plus the
        tool's own (`require`/`unofficial`)."""
        d, r = self.d, list(self.reasons)
        g = d["git"]
        if g["commit"] is None:
            r.append("git commit unknown")
        elif g["code_dirty_files"]:
            r.append(f"engine code not committed ({len(g['code_dirty_files'])} files, e.g. {g['code_dirty_files'][0]})")
        b = d["binary"]
        if b is not None:
            if not b["exists"]:
                r.append(f"binary missing: {b['path']}")
            elif b["older_than_source"]:
                r.append(f"binary older than its source ({b['newest_source']['file']}): rebuild")
        if d["power_start"]["source"] is None:
            r.append("power state unknown")
        for k in ("power_start", "power_end"):
            if (d.get(k) or {}).get("low_power_mode"):
                r.append(f"low-power mode on ({k})")
        if (d.get("power_end") or {}).get("source") == "battery" or d["power_start"]["source"] == "battery":
            r.append("on battery")
        if d.get("ac_lost_during_run"):
            r.append("AC power lost during the run")
        for k in ("thermal_start", "thermal_end"):
            lim = (d.get(k) or {}).get("cpu_speed_limit_percent")
            if lim is not None and lim < 100:
                r.append(f"CPU speed limited to {lim}% ({k})")
        if d["gate_before"] is None:
            r.append("the quiet gate never passed before a measurement")
        elif not d["gate_before"]["quiet"]:
            r.append(f"not quiet before: {d['gate_before']['text']}")
        # After the run, only other programs and power count: our own runs raise the load average.
        if d["gate_after"] is not None and d["gate_after"]["loud"] is not None:
            r.append(f"not quiet after: {d['gate_after']['text']}")
        if not d["measurements"]:
            r.append("no measurements")
        loud = [m for m in d["measurements"] if (m.get("gate_after") or {}).get("loud")]
        if loud and not self.drops_loud:
            r.append(f"{len(loud)} of {len(d['measurements'])} measurements had another program loud (or AC off) right after")
        return list(dict.fromkeys(r))

    def finish(self):
        if self.d["end"] is not None:
            return self.path
        t1 = time.time()
        d = self.d
        d["gate_after"] = gate()
        d["power_end"] = power(self.miss)
        d["thermal_end"] = thermal(self.miss)
        d["ac_lost_during_run"] = _battery_seen_between(self.t0, t1)
        d["end"], d["seconds"] = now_iso(t1), round(t1 - self.t0, 1)
        reasons = self.verdict()
        d["official"], d["unofficial_reasons"] = not reasons, reasons
        d["missing"] = self.miss.reasons
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(d, f, indent=1)
            f.write("\n")
        os.replace(tmp, self.path)
        print(summary(d, self.path), flush=True)
        return self.path


def summary(d, path=None):
    head = f"record {d['run_id']}" + (f": {path}" if path else "")
    if d.get("official"):
        return f"{head}\nOFFICIAL ({len(d['measurements'])} measurements, commit {d['git']['commit']})"
    return f"{head}\nUNOFFICIAL: " + "; ".join(d.get("unofficial_reasons") or ["no verdict in the record"])


# ---- reading records back (sweep.py --lines) -----------------------------------------------------

def load_records(raw_output):
    """run_id -> record, for the records next to `raw_output`."""
    out = {}
    for p in sorted(glob.glob(os.path.join(record_dir(raw_output), "*.json"))):
        try:
            with open(p) as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        if d.get("schema") == SCHEMA and d.get("run_id"):
            out[d["run_id"]] = d
    return out


def unofficial_reasons(run_id_, records):
    """Why a run's results may not go into measurements.txt as they are (empty: they may)."""
    if run_id_ is None:
        return ["no result record (measured before records, or outside these tools)"]
    d = records.get(run_id_)
    if d is None:
        return [f"record of run {run_id_} not found"]
    if d.get("official") is True:
        return []
    return d.get("unofficial_reasons") or ["record has no verdict"]


def check_lines(run_ids, records, allow_unofficial):
    """For lines built from these runs: (may print, the marker comment line or None, the reasons by run).
    Unofficial runs are refused unless `allow_unofficial`; allowed ones are marked."""
    bad = {r: unofficial_reasons(r, records) for r in sorted(set(run_ids), key=str)}
    bad = {r: why for r, why in bad.items() if why}
    if not bad:
        return True, None, {}
    marker = "# UNOFFICIAL (--allow-unofficial): " + ", ".join(f"run {r}" if r else "no record" for r in bad)
    return allow_unofficial, marker, bad


# ---- self-test -----------------------------------------------------------------------------------

def self_test():
    import tempfile
    ok = True

    def check(name, cond):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + name)
        ok &= bool(cond)

    with tempfile.TemporaryDirectory() as tmp:
        git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp, capture_output=True, check=True)
        git("init", "-q")
        os.makedirs(os.path.join(tmp, "crates/airt-engine/src"))
        os.makedirs(os.path.join(tmp, "crates/airt-engine/calibration"))
        os.makedirs(os.path.join(tmp, "crates/other"))
        for p in ("crates/airt-engine/src/lib.rs", "crates/airt-engine/calibration/measurements.txt", "crates/other/x.rs", "Cargo.toml"):
            open(os.path.join(tmp, p), "w").write("a\n")
        git("add", "-A")
        git("commit", "-q", "-m", "x")
        g = git_state(ENGINE_PATHS, tmp)
        check("clean tree: commit without -dirty, no engine files", not g["commit"].endswith("-dirty") and g["code_dirty_files"] == [])
        open(os.path.join(tmp, "crates/other/x.rs"), "w").write("b\n")
        open(os.path.join(tmp, "crates/airt-engine/calibration/measurements.txt"), "w").write("b\n")
        open(os.path.join(tmp, "crates/airt-engine/NOTES.md"), "w").write("b\n")
        g = git_state(ENGINE_PATHS, tmp)
        check("other crate, measurements.txt, docs changed: -dirty, engine still clean", g["commit"].endswith("-dirty") and g["code_dirty_files"] == [])
        open(os.path.join(tmp, "crates/airt-engine/src/lib.rs"), "w").write("b\n")
        open(os.path.join(tmp, "crates/airt-engine/src/new.rs"), "w").write("b\n")
        g = git_state(ENGINE_PATHS, tmp)
        check("engine source changed and a new untracked file: both listed",
              sorted(g["code_dirty_files"]) == ["crates/airt-engine/src/lib.rs", "crates/airt-engine/src/new.rs"])

        # A run in the dirty repo: unofficial, with reasons; missing values null, never zero.
        raw = os.path.join(tmp, "out.jsonl")
        quiet_state = (0.5, [(3.0, "x")], None)
        loud_state = (0.5, [(80.0, "cc")], (80.0, "cc"))
        out = []
        import builtins
        builtins.print, saved = (lambda *a, **k: out.append(" ".join(map(str, a)))), builtins.print
        try:
            with Record("selftest", ["--x"], raw, binary_path=os.path.join(tmp, "no-such-binary"), root=tmp) as rec:
                rec.gate_before(quiet_state)
                rec.require(1 >= 3, "too few repeats: 1 of the 3 needed")
                rec.measure({"model": "m", "prompt_tok_s": 10.0, "gen_tok_s": None}, after=loud_state,
                            missing={"gen_tok_s": "no 'generated' line in the output"})
        finally:
            builtins.print = saved
        d = json.load(open(rec.path))
        r = " | ".join(d["unofficial_reasons"])
        check("record written next to the raw output", rec.path.startswith(raw + ".records" + os.sep))
        check("unofficial, with the reasons", d["official"] is False and "engine code not committed" in r and "binary missing" in r
              and "too few repeats" in r and "measurements had another program loud" in r)
        check("printed line says UNOFFICIAL", any(l.startswith("UNOFFICIAL: ") for o in out for l in o.splitlines()))
        m = d["measurements"][0]
        check("missing value is null with a reason, not 0", m["gen_tok_s"] is None and m["missing"]["gen_tok_s"] and m["prompt_tok_s"] == 10.0)
        check("missing binary is null with a reason", "binary" in d["missing"] and d["binary"]["exists"] is False)
        for k in ("machine", "power_start", "thermal_start"):
            vals = d[k].values() if isinstance(d[k], dict) else []
            check(f"{k}: no value defaulted to 0", all(v != 0 or isinstance(v, bool) for v in vals if not isinstance(v, (list, dict))))

        # A run that dies: still written, unofficial.
        try:
            builtins.print = lambda *a, **k: None
            with Record("selftest", [], raw, root=tmp) as rec2:
                raise KeyboardInterrupt
        except KeyboardInterrupt:
            pass
        finally:
            builtins.print = saved
        d2 = json.load(open(rec2.path))
        check("interrupted run: written, unofficial, says why", d2["official"] is False and any("KeyboardInterrupt" in x for x in d2["unofficial_reasons"]))

        # Refusal: unofficial runs do not reach measurements.txt unless allowed, then marked.
        records = load_records(raw)
        good = dict(d, run_id="good", official=True, unofficial_reasons=[])
        records["good"] = good
        may, marker, bad = check_lines(["good"], records, False)
        check("official run: allowed, no marker", may and marker is None)
        may, marker, bad = check_lines(["good", d["run_id"]], records, False)
        check("unofficial run: refused without --allow-unofficial", not may and d["run_id"] in bad)
        may, marker, bad = check_lines([d["run_id"]], records, True)
        check("unofficial run with --allow-unofficial: allowed, marker is a comment line",
              may and marker.startswith("# UNOFFICIAL") and "\n" not in marker)
        may, marker, bad = check_lines([None], records, False)
        check("lines with no record (older data): refused", not may and "no result record" in bad[None][0])
    print("self-test " + ("passed" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--self-test"]:
        sys.exit(0 if self_test() else 1)
    if a[:1] == ["--show"] and len(a) == 2:
        d = json.load(open(a[1]))
        print(summary(d, a[1]))
        sys.exit(0)
    print("usage: record.py --self-test | --show RECORD.json")
    sys.exit(2)
