"""Take the modules an AIRT-OS image needs out of an AIRT kernel's modules tarball.

    python3 -I os-image/kernel/pick-modules.py TARBALL RELEASE OUT_ROOT NAME...

TARBALL is modules-airt-<arch>.tar.gz (lib/modules/RELEASE/...). Each NAME is a
module name ("-" and "_" are the same). A name that is built into the kernel
(modules.builtin) is skipped, a name the kernel has neither built in nor as a
module is skipped, and every other one is copied to
OUT_ROOT/lib/modules/RELEASE/ with everything it depends on. The dependencies
come from each module's own .modinfo section (its "depends=" line, which the
kernel build writes), so a tarball whose modules.dep is empty (a depmod that
cannot read .ko.gz files) still works. Written there: the modules,
modules.dep for exactly those (in depmod's order: busybox modprobe loads a
line's dependencies from the last to the first), and the tarball's
modules.builtin, modules.alias and modules.softdep (busybox modprobe treats a
built-in module as already loaded).

Prints one line per requested name: "module NAME (+N deps)", "builtin NAME"
or "absent NAME". Standard library only.
"""
import gzip
import io
import lzma
import os
import struct
import sys
import tarfile


def norm(name):
    return name.replace("-", "_")


def mod_name(path):
    base = os.path.basename(path)
    return norm(base.split(".ko", 1)[0])


def decompress(data):
    if data[:2] == b"\x1f\x8b":
        return gzip.decompress(data)
    if data[:6] == b"\xfd7zXZ\x00":
        return lzma.decompress(data)
    return data


def modinfo_depends(elf):
    """The module names in an ELF module's .modinfo 'depends=' entry."""
    if elf[:4] != b"\x7fELF":
        raise ValueError("not an ELF file")
    is64 = elf[4] == 2
    end = "<" if elf[5] == 1 else ">"
    if is64:
        shoff, = struct.unpack_from(end + "Q", elf, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", elf, 0x3A)
    else:
        shoff, = struct.unpack_from(end + "I", elf, 0x20)
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", elf, 0x2E)

    def section(i):
        off = shoff + i * shentsize
        if is64:
            name, _type, _flags, _addr, offset, size = struct.unpack_from(end + "IIQQQQ", elf, off)
        else:
            name, _type, _flags, _addr, offset, size = struct.unpack_from(end + "IIIIII", elf, off)
        return name, offset, size

    _, str_off, str_size = section(shstrndx)
    names = elf[str_off:str_off + str_size]
    for i in range(shnum):
        n, off, size = section(i)
        sname = names[n:names.index(b"\0", n)]
        if sname == b".modinfo":
            for entry in elf[off:off + size].split(b"\0"):
                if entry.startswith(b"depends="):
                    v = entry[len(b"depends="):].decode()
                    return [norm(d) for d in v.split(",") if d]
            return []
    return []


def main(argv):
    if len(argv) < 4:
        sys.stderr.write(__doc__)
        return 2
    tarball, release, out_root, wanted = argv[0], argv[1], argv[2], [norm(n) for n in argv[3:]]
    prefix = f"lib/modules/{release}/"
    files = {}      # module name -> path inside lib/modules/RELEASE
    extra = {}      # modules.builtin etc. -> bytes
    members = {}
    with tarfile.open(tarball, "r:gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.startswith(prefix):
                continue
            rel = m.name[len(prefix):]
            if ".ko" in os.path.basename(rel) and rel.startswith("kernel/"):
                files[mod_name(rel)] = rel
                members[rel] = m
            elif rel in ("modules.builtin", "modules.alias", "modules.softdep"):
                extra[rel] = tf.extractfile(m).read()
        if "modules.builtin" not in extra:
            sys.stderr.write(f"error: {tarball} has no {prefix}modules.builtin\n")
            return 1
        builtin = {mod_name(line) for line in extra["modules.builtin"].decode().split()}

        data = {}   # path -> file bytes (as in the tarball)
        deps = {}   # module name -> direct dependencies

        def load(name):
            if name in deps:
                return
            rel = files[name]
            raw = tf.extractfile(members[rel]).read()
            data[rel] = raw
            deps[name] = [d for d in modinfo_depends(decompress(raw)) if d not in builtin]
            for d in deps[name]:
                if d not in files:
                    raise SystemExit(f"error: {name} depends on {d}, which {tarball} does not have")
                load(d)

        for name in wanted:
            if name in builtin:
                print(f"builtin {name}")
            elif name not in files:
                print(f"absent {name}")
            else:
                load(name)

    def load_order(name, seen, order):
        # Dependencies first, the module itself last.
        for d in deps[name]:
            if d not in seen:
                seen.add(d)
                load_order(d, seen, order)
        order.append(name)

    lines = []
    n_deps = {}
    for name in sorted(deps, key=lambda n: files[n]):
        order = []
        load_order(name, {name}, order)
        chain = [files[d] for d in reversed(order[:-1])]
        n_deps[name] = len(chain)
        lines.append(f"{files[name]}:" + "".join(f" {c}" for c in chain))
    for name in wanted:
        if name in deps:
            print(f"module {name} (+{n_deps[name]} deps)")

    out_dir = os.path.join(out_root, "lib", "modules", release)
    for rel, raw in data.items():
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(raw)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "modules.dep"), "w") as f:
        f.write("".join(l + "\n" for l in lines))
    for k, v in extra.items():
        with open(os.path.join(out_dir, k), "wb") as f:
            f.write(v)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
