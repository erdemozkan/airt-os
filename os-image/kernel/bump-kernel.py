#!/usr/bin/env python3
# The logic of bump-kernel.sh (run it through that script, with python3 -I).
# It reads only the files it is given; the shell script does any download.
#
#   check VERSION RELEASES_JSON TODAY            exit 0 current, 10 newer, 1 error
#   bump  VERSION RELEASES_JSON SHA256SUMS_ASC TODAY
#   pin   PINNED VERSION RUN_ID ARM64_DIR X86_64_DIR TODAY
#   release PINNED TAG TARBALL_DIR TODAY         pin the release of the pinned build
#   age   VERSION PINNED TODAY                   always exit 0 (a note only)
#   unpack TARBALL ARCH DEST                     unpack a release tarball safely
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import zlib

KEYS = ("KERNEL_VERSION", "KERNEL_RELEASED", "KERNEL_TARBALL", "KERNEL_URL", "KERNEL_SHA256")
CDN = "https://cdn.kernel.org/pub/linux/kernel/v6.x/"
AGE_DAYS = 30


def die(msg):
    sys.stdout.flush()
    print("bump-kernel: error: " + msg, file=sys.stderr)
    sys.exit(1)


def day(s, what):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s or ""):
        die("%s is not a YYYY-MM-DD date: %r" % (what, s))
    try:
        return datetime.date.fromisoformat(s)
    except ValueError:
        die("%s is not a real date: %r" % (what, s))


def ver(s, what):
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", s or "")
    if not m:
        die("%s is not a version like 6.12.121: %r" % (what, s))
    return tuple(int(x) for x in m.groups())


def read_version(path):
    vals = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            m = re.fullmatch(r"([A-Z0-9_]+)=(\S*)", line)
            if not m:
                die("%s: a line that is not KEY=VALUE: %r" % (path, line))
            if m.group(1) in vals:
                die("%s: %s twice" % (path, m.group(1)))
            vals[m.group(1)] = m.group(2)
    for k in KEYS:
        if k not in vals:
            die("%s: no %s" % (path, k))
    ver(vals["KERNEL_VERSION"], path + " KERNEL_VERSION")
    day(vals["KERNEL_RELEASED"], path + " KERNEL_RELEASED")
    return vals


def read_pinned(path):
    vals = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[0] not in vals:
                vals[parts[0]] = parts[1]
    return vals


def newest(releases_path, series):
    """The longterm entry of the series (a (major, minor) tuple) in releases.json."""
    try:
        with open(releases_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        die("cannot read %s as JSON: %s" % (releases_path, e))
    rels = data.get("releases") if isinstance(data, dict) else None
    if not isinstance(rels, list):
        die("%s has no 'releases' list (is it kernel.org's releases.json?)" % releases_path)
    prefix = "%d.%d." % series
    found = [r for r in rels if isinstance(r, dict) and r.get("moniker") == "longterm"
             and isinstance(r.get("version"), str) and r["version"].startswith(prefix)]
    if not found:
        die("%s lists no longterm %d.%d release (has the branch ended? see "
            "https://www.kernel.org/category/releases.html)" % ((releases_path,) + series))
    if len(found) > 1:
        die("%s lists %d longterm %d.%d releases; expected one" % ((releases_path, len(found)) + series))
    r = found[0]
    v = ver(r["version"], "the longterm version in " + releases_path)
    if v[:2] != series:
        die("%s: %s is not on the %d.%d branch" % ((releases_path, r["version"]) + series))
    released = r.get("released")
    iso = released.get("isodate") if isinstance(released, dict) else None
    d = day(iso, "the release date of %s in %s" % (r["version"], releases_path))
    return r["version"], v, d, r


def status(vals, releases_path, today):
    cur = ver(vals["KERNEL_VERSION"], "KERNEL_VERSION")
    cur_date = day(vals["KERNEL_RELEASED"], "KERNEL_RELEASED")
    new_s, new, new_date, entry = newest(releases_path, cur[:2])
    print("pinned:  %s (released %s, %d days ago)"
          % (vals["KERNEL_VERSION"], cur_date, (today - cur_date).days))
    print("newest:  %s (released %s, longterm %d.%d)" % ((new_s, new_date) + cur[:2]))
    if entry.get("iseol") is True:
        print("note: kernel.org marks the %d.%d branch end of life" % cur[:2])
    if new == cur:
        print("current: the pinned kernel is the newest %d.%d" % cur[:2])
        return 0, new_s, new_date, entry
    if new < cur:
        die("VERSION (%s) is newer than kernel.org's newest %d.%d (%s); check VERSION"
            % ((vals["KERNEL_VERSION"],) + cur[:2] + (new_s,)))
    print("behind:  %d releases, %d days (newest release date minus the pinned one)"
          % (new[2] - cur[2], (new_date - cur_date).days))
    return 10, new_s, new_date, entry


def sum_line(asc_path, name):
    """The SHA-256 of `name` in a clearsigned sha256sums.asc, strictly."""
    with open(asc_path, encoding="utf-8", errors="strict") as f:
        lines = f.read().split("\n")
    lines = [l[:-1] if l.endswith("\r") else l for l in lines]
    begin = [i for i, l in enumerate(lines) if l == "-----BEGIN PGP SIGNED MESSAGE-----"]
    sig = [i for i, l in enumerate(lines) if l == "-----BEGIN PGP SIGNATURE-----"]
    if len(begin) != 1 or len(sig) != 1 or sig[0] < begin[0]:
        die("%s is not one clearsigned message (BEGIN PGP SIGNED MESSAGE ... BEGIN PGP SIGNATURE)" % asc_path)
    i = begin[0] + 1
    while i < sig[0] and lines[i] != "":  # armor headers ("Hash: SHA256")
        i += 1
    body = lines[i + 1:sig[0]]
    ok = re.compile(r"([0-9a-f]{64})(?:  | \*)" + re.escape(name))
    hits, bad = [], []
    for l in body:
        # Any line that ends with the exact name as its last field counts.
        if l == name or re.search(r"[\s*]" + re.escape(name) + r"$", l):
            m = ok.fullmatch(l)
            (hits if m else bad).append(m.group(1) if m else l)
    if bad:
        die("%s: a malformed line for %s: %r" % (asc_path, name, bad[0]))
    if len(hits) != 1:
        die("%s: %d lines for %s; expected exactly one" % (asc_path, len(hits), name))
    return hits[0]


def write_atomic(path, text):
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, os.stat(path).st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def replace_once(text, pattern, repl, what, path):
    new, n = re.subn(pattern, repl, text, flags=re.M)
    if n != 1:
        die("%s: expected one %s line, found %d" % (path, what, n))
    return new


def cmd_check(version_path, releases_path, today):
    rc, *_ = status(read_version(version_path), releases_path, today)
    return rc


def cmd_bump(version_path, releases_path, asc_path, today):
    vals = read_version(version_path)
    rc, new_s, new_date, entry = status(vals, releases_path, today)
    if rc == 0:
        print("nothing to do: %s is unchanged" % version_path)
        return 0
    tarball = "linux-%s.tar.xz" % new_s
    url = CDN + tarball
    if entry.get("source") not in (None, url):
        print("note: releases.json gives the source as %s; VERSION uses %s" % (entry.get("source"), url))
    sha = sum_line(asc_path, tarball)
    with open(version_path, encoding="utf-8") as f:
        text = f.read()
    new_vals = {"KERNEL_VERSION": new_s, "KERNEL_RELEASED": new_date.isoformat(),
                "KERNEL_TARBALL": tarball, "KERNEL_URL": url, "KERNEL_SHA256": sha}
    for k in KEYS:
        text = replace_once(text, r"^%s=\S*$" % k, "%s=%s" % (k, new_vals[k]), k, version_path)
    text = re.sub(r"^(# Sources \(read )\d{4}-\d{2}-\d{2}(\):)$", r"\g<1>%s\g<2>" % today.isoformat(), text, flags=re.M)
    text = re.sub(r"^(#\s+\(the line for )linux-[0-9.]+\.tar\.xz(\))$", r"\g<1>%s\g<2>" % tarball, text, flags=re.M)
    write_atomic(version_path, text)
    if read_version(version_path) != {**vals, **new_vals}:
        die("%s did not read back as written" % version_path)
    print("updated %s: %s -> %s" % (version_path, vals["KERNEL_VERSION"], new_s))
    print("  KERNEL_RELEASED=%s" % new_vals["KERNEL_RELEASED"])
    print("  KERNEL_SHA256=%s" % sha)
    return 0


def check_build(d, arch, want_release):
    """Every file in d's SHA256SUMS matches; returns the SHA-256 of SHA256SUMS."""
    sums = os.path.join(d, "SHA256SUMS")
    if not os.path.isfile(sums):
        die("no SHA256SUMS in %s" % d)
    with open(sums, "rb") as f:
        raw = f.read()
    text = raw.decode("ascii", errors="replace")
    if not text.endswith("\n"):
        die("%s does not end with a newline" % sums)
    listed = {}
    for l in text[:-1].split("\n"):
        m = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9._+-]+)", l)
        if not m or m.group(2) in (".", "..") or m.group(2) in listed:
            die("%s: a line that is not '<sha256>  <file name>' (or a name twice): %r" % (sums, l))
        listed[m.group(2)] = m.group(1)
    need = ["vmlinuz-airt", "modules-airt-%s.tar.gz" % arch] + (["Image-airt"] if arch == "arm64" else [])
    for n in need:
        if n not in listed:
            die("%s does not list %s (is it a build for %s?)" % (sums, n, arch))
    for n, h in sorted(listed.items()):
        p = os.path.join(d, n)
        if not os.path.isfile(p):
            die("%s lists %s, which is not in %s" % (sums, n, d))
        got = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                got.update(chunk)
        if got.hexdigest() != h:
            die("%s does not match its SHA256SUMS line" % p)
    rels = set()
    with tarfile.open(os.path.join(d, need[1]), "r:gz") as t:
        for name in t.getnames():
            m = re.match(r"(?:\./)?lib/modules/([^/]+)/", name)
            if m:
                rels.add(m.group(1))
    if rels != {want_release}:
        die("%s holds release %s; VERSION says %s" % (os.path.join(d, need[1]), ", ".join(sorted(rels)) or "none", want_release))
    return hashlib.sha256(raw).hexdigest()


def set_key(text, key, value, path):
    """Rewrites PINNED's `key` line, or adds one at the end."""
    if re.search(r"^%s[ \t]" % re.escape(key), text, flags=re.M):
        return replace_once(text, r"^%s[ \t]+\S+.*$" % re.escape(key), "%s %s" % (key, value), key, path)
    return text + ("" if text.endswith("\n") or not text else "\n") + "%s %s\n" % (key, value)


ARCHES = ("arm64", "x86_64")


def cmd_pin(pinned_path, version_path, run, arm_dir, x86_dir, today):
    if not re.fullmatch(r"[1-9][0-9]{0,19}", run):
        die("the run id must be a number: %r" % run)
    release = read_version(version_path)["KERNEL_VERSION"] + "-airt"
    hashes = {"arm64": check_build(arm_dir, "arm64", release),
              "x86_64": check_build(x86_dir, "x86_64", release)}
    print("ok: %s and %s match their SHA256SUMS, release %s" % (arm_dir, x86_dir, release))
    with open(pinned_path, encoding="utf-8") as f:
        text = f.read()
    old = read_pinned(pinned_path)
    text = replace_once(text, r"^run[ \t]+\S+.*$", "run " + run, "run", pinned_path)
    text = replace_once(text, r"^release[ \t]+\S+.*$", "release " + release, "release", pinned_path)
    for a in ARCHES:
        text = replace_once(text, r"^sha256sums-%s[ \t]+\S+.*$" % a, "sha256sums-%s %s" % (a, hashes[a]),
                            "sha256sums-" + a, pinned_path)
    # A new build has no release yet: the old tag and tarballs are another build.
    same = all(old.get("sha256sums-" + a) == hashes[a] for a in ARCHES) and old.get("release") == release
    if not same:
        text = set_key(text, "tag", "none", pinned_path)
        for a in ARCHES:
            text = set_key(text, "tarball-sha256-" + a, "none", pinned_path)
    write_atomic(pinned_path, text)
    now = read_pinned(pinned_path)
    if (now.get("run"), now.get("release"), now.get("sha256sums-arm64"), now.get("sha256sums-x86_64")) != \
            (run, release, hashes["arm64"], hashes["x86_64"]):
        die("%s did not read back as written" % pinned_path)
    print("updated %s: run %s, release %s" % (pinned_path, run, release))
    print("  sha256sums-arm64  %s" % hashes["arm64"])
    print("  sha256sums-x86_64 %s" % hashes["x86_64"])
    if not same:
        print("tag and tarball-sha256-* are now 'none': fetch-kernel.sh cannot fetch this build until")
        print("its release is made and pinned (bump-kernel.sh --pin-release kernel-%s --tarballs DIR;" % release)
        print("see os-image/kernel/README.md). os-image/kernel/README.md and docs/kernel.md name the")
        print("pinned run (%s) and release: update them too." % old.get("run"))
    return 0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack(tarball, arch, dest):
    """Unpacks a release tarball's airt-kernel-<arch>/ into dest (made here).

    Only plain files directly in airt-kernel-<arch>/ (and that directory) are
    allowed: no absolute paths, no "..", no links or devices, no subdirectories,
    no name twice, and exactly the files its own SHA256SUMS lists (and itself).
    Everything is checked before anything is written."""
    top = "airt-kernel-" + arch
    plain = re.compile(r"[A-Za-z0-9._+-]+")
    try:
        with tarfile.open(tarball, "r:gz") as t:
            files = {}
            for m in t.getmembers():
                if m.name == top:
                    if not m.isdir():
                        die("%s: %s is not a directory" % (tarball, top))
                    continue
                if not m.name.startswith(top + "/"):
                    die("%s: a member outside %s/: %r" % (tarball, top, m.name))
                base = m.name[len(top) + 1:]
                if not plain.fullmatch(base) or base in (".", ".."):
                    die("%s: a member that is not a plain file name in %s/: %r" % (tarball, top, m.name))
                if not m.isreg():
                    die("%s: %r is not a regular file (a link, directory or device)" % (tarball, m.name))
                if base in files:
                    die("%s: %r is in it twice" % (tarball, m.name))
                files[base] = m
            if "SHA256SUMS" not in files:
                die("%s: no %s/SHA256SUMS" % (tarball, top))
            raw = t.extractfile(files["SHA256SUMS"]).read()
            listed = set()
            for l in raw.decode("ascii", errors="replace").split("\n"):
                m = re.fullmatch(r"[0-9a-f]{64}  ([A-Za-z0-9._+-]+)", l)
                if m:
                    listed.add(m.group(1))
            extra = sorted(set(files) - listed - {"SHA256SUMS"})
            if extra:
                die("%s: files its SHA256SUMS does not list: %s" % (tarball, ", ".join(extra)))
            os.mkdir(dest, 0o755)
            for base, m in sorted(files.items()):
                mode = 0o755 if m.mode & 0o111 else 0o644
                fd = os.open(os.path.join(dest, base),
                             os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), mode)
                with os.fdopen(fd, "wb") as out:
                    shutil.copyfileobj(t.extractfile(m), out, 1 << 20)
    except (OSError, EOFError, tarfile.TarError, zlib.error) as e:
        die("cannot unpack %s: %s" % (tarball, e))
    return dest


def cmd_unpack(tarball, arch, dest):
    if arch not in ARCHES:
        die("unknown architecture %r" % arch)
    unpack(tarball, arch, dest)
    return 0


def cmd_release(pinned_path, tag, tar_dir, today):
    old = read_pinned(pinned_path)
    release = old.get("release") or ""
    if not re.fullmatch(r"\d+\.\d+\.\d+-airt", release):
        die("%s: release is not like 6.12.121-airt: %r" % (pinned_path, release))
    if tag != "kernel-" + release:
        die("the tag must be kernel-%s (the pinned release), not %r" % (release, tag))
    hashes = {}
    for a in ARCHES:
        want = old.get("sha256sums-" + a) or ""
        if not re.fullmatch(r"[0-9a-f]{64}", want):
            die("%s: no sha256sums-%s" % (pinned_path, a))
        tb = os.path.join(tar_dir, "airt-kernel-%s-%s.tar.gz" % (release, a))
        if not os.path.isfile(tb):
            die("no %s" % tb)
        hashes[a] = sha256_file(tb)
        tmp = tempfile.mkdtemp(prefix="bump-kernel-release.")
        try:
            d = unpack(tb, a, os.path.join(tmp, "airt-kernel-" + a))
            got = check_build(d, a, release)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if got != want:
            die("%s holds a build whose SHA256SUMS is %s; %s pins %s" % (tb, got, pinned_path, want))
        print("ok: %s is the pinned %s build" % (tb, a))
    with open(pinned_path, encoding="utf-8") as f:
        text = f.read()
    text = set_key(text, "tag", tag, pinned_path)
    for a in ARCHES:
        text = set_key(text, "tarball-sha256-" + a, hashes[a], pinned_path)
    write_atomic(pinned_path, text)
    now = read_pinned(pinned_path)
    if (now.get("tag"), now.get("tarball-sha256-arm64"), now.get("tarball-sha256-x86_64")) != \
            (tag, hashes["arm64"], hashes["x86_64"]):
        die("%s did not read back as written" % pinned_path)
    print("updated %s: tag %s" % (pinned_path, tag))
    for a in ARCHES:
        print("  tarball-sha256-%-6s %s" % (a, hashes[a]))
    return 0


def cmd_age(version_path, pinned_path, today):
    try:
        vals = read_version(version_path)
    except SystemExit:
        print("note: could not read %s for the kernel's age" % version_path, file=sys.stderr)
        return 0
    rel = read_pinned(pinned_path).get("release") if os.path.isfile(pinned_path) else None
    if rel != vals["KERNEL_VERSION"] + "-airt":
        print("warning: %s (release %s) and %s (%s) disagree; pin a build of VERSION"
              " (bump-kernel.sh --pin RUN_ID)" % (pinned_path, rel or "none", version_path,
                                                   vals["KERNEL_VERSION"]), file=sys.stderr)
    days = (today - day(vals["KERNEL_RELEASED"], "KERNEL_RELEASED")).days
    if days > AGE_DAYS:
        print("note: the pinned kernel %s was released %d days ago; run os-image/kernel/bump-kernel.sh --check"
              % (vals["KERNEL_VERSION"], days), file=sys.stderr)
    return 0


def main(argv):
    if not argv:
        die("no command")
    cmd, args = argv[0], argv[1:]
    if cmd == "unpack" and len(args) == 3:
        return cmd_unpack(*args)
    today = day(args[-1], "today") if args else None
    if cmd == "check" and len(args) == 3:
        return cmd_check(args[0], args[1], today)
    if cmd == "bump" and len(args) == 4:
        return cmd_bump(args[0], args[1], args[2], today)
    if cmd == "pin" and len(args) == 6:
        return cmd_pin(*args[:5], today)
    if cmd == "release" and len(args) == 4:
        return cmd_release(*args[:3], today)
    if cmd == "age" and len(args) == 3:
        return cmd_age(args[0], args[1], today)
    die("bad command line: %r" % argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
