# The quiet gate for measurements: the machine on AC power (and for SETTLE_S since it last was
# not), the 1-minute load average at most MAX_LOAD and no other process above MAX_CPU percent
# of a core. Used by sweep.py, truth.py, longrun.py and heat.py before every run. On battery a
# MacBook runs several times slower; state() reports it in the same place as a loud process
# ("on battery"), so a run that loses AC midway is marked after the run as a loud one is.
#
#   python3 crates/airt-engine/calibration/quiet.py        # print the state now; exit 0 if quiet
#
# Not counted as "other": this process and its children (the runs being measured), `ps` itself,
# and the processes named in the environment variable AIRT_QUIET_IGNORE or in the file
# dist/quiet-ignore.txt (for example the tool that drives the measurement); they are still listed.
# The tools put the gate's state before and after each run into their result record (record.py).
import os, subprocess, sys, time

MAX_LOAD = 2.5
MAX_CPU = 25.0
# Names from AIRT_QUIET_IGNORE (comma-separated) and dist/quiet-ignore.txt at the repo root (one per
# line or comma-separated; a missing file is fine).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
try:
    with open(os.path.join(_ROOT, "dist", "quiet-ignore.txt")) as _f:
        _listed = _f.read()
except OSError:
    _listed = ""
_names = (os.environ.get("AIRT_QUIET_IGNORE", "") + "," + _listed).replace("\n", ",").split(",")
MINE = tuple(n.strip() for n in _names if n.strip())
# After AC power returns, wait this long before passing (the machine settles); the last time
# the gate saw it off AC is kept in a file, so the wait holds across processes.
SETTLE_S = 300
BATTERY_SEEN = os.path.join(os.environ.get("TMPDIR", "/tmp"), "airt-quiet-battery-seen")


def power():
    """(on AC power: True, False or None when pmset cannot say; seconds since the gate last saw it off AC
    or None). One pmset call. Unknown power does not stop the gate (a machine without pmset), but it is
    not reported as AC: record.py makes such a run unofficial."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    if "Battery Power" not in out and "AC Power" not in out:
        return None, None
    on_ac = "Battery Power" not in out
    now = time.time()
    if not on_ac:
        try:
            with open(BATTERY_SEEN, "w") as f:
                f.write(str(now))
        except OSError:
            pass
        return False, 0.0
    try:
        with open(BATTERY_SEEN) as f:
            return True, now - float(f.read().strip())
    except (OSError, ValueError):
        return True, None


def state():
    """(1-minute load, top three processes as (cpu %, name), the first other process over MAX_CPU or None)."""
    load = os.getloadavg()[0]
    out = subprocess.run(["ps", "-Ao", "pid=,ppid=,pcpu=,comm="], capture_output=True, text=True).stdout
    procs = []
    for line in out.splitlines():
        f = line.split(None, 3)
        if len(f) == 4:
            procs.append((int(f[0]), int(f[1]), float(f[2]), f[3]))
    parent = {p[0]: p[1] for p in procs}
    me = os.getpid()

    def ours(pid):
        while pid > 1:
            if pid == me:
                return True
            pid = parent.get(pid, 1)
        return False

    procs.sort(key=lambda p: -p[2])
    top = [(p[2], os.path.basename(p[3])) for p in procs[:3]]
    loud = next((p for p in procs if p[2] > MAX_CPU and not ours(p[0]) and os.path.basename(p[3]) not in ("ps",) + MINE), None)
    on_ac, since = power()
    # A reason that is not a process has no CPU share: None, not 0.
    if on_ac is False:
        return load, top, (None, "on battery")
    if since is not None and since < SETTLE_S:
        return load, top, (None, f"settling after AC returned ({since:.0f} of {SETTLE_S} s)")
    return load, top, (loud[2], os.path.basename(loud[3])) if loud else None


def describe(s):
    load, top, loud = s
    why = "" if not loud else (f"; LOUD: {loud[1]}" if not loud[0] else f"; LOUD: {loud[1]} {loud[0]:.0f}%")
    return f"load {load:.2f}; top: " + ", ".join(f"{name} {cpu:.0f}%" for cpu, name in top) + why


def is_quiet(s):
    return s[0] <= MAX_LOAD and s[2] is None


def wait_quiet(max_wait_s=3600, every_s=60, log=print):
    """Wait until the gate passes (checking every `every_s` seconds); the state, or None after `max_wait_s`."""
    t0 = time.time()
    while True:
        s = state()
        if is_quiet(s):
            return s
        if time.time() - t0 > max_wait_s:
            log(f"not quiet after {max_wait_s} s: {describe(s)}")
            return None
        log(f"waiting: {describe(s)}")
        time.sleep(every_s)


if __name__ == "__main__":
    s = state()
    print(("quiet: " if is_quiet(s) else "not quiet: ") + describe(s))
    sys.exit(0 if is_quiet(s) else 1)
