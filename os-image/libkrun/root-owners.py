# Give an unpacked initramfs, used as a libkrun virtio-fs root, the owners and modes its archive
# says: on macOS libkrun's virtio-fs shows the guest the host's owner (our uid) and mode unless the
# file carries the xattr user.containers.override_stat = "UID:GID:0MODE" (MODE with the file type,
# in octal). Without it the guest sees files owned by uid 501 with the umask's modes, and the
# unprivileged user airt cannot run /bin/sh.
#
#   python3 -I root-owners.py INITRAMFS.cpio.gz DIR
#
# Reads the newc archive itself (standard library only) and sets the xattr on every entry found
# in DIR, symlinks included (not followed), and on DIR itself (the archive's "." entry).
import ctypes, gzip, os, sys

XATTR = b"user.containers.override_stat"
XATTR_NOFOLLOW = 0x0001
libc = ctypes.CDLL(None, use_errno=True)
libc.setxattr.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int]


def entries(data):
    """(name, mode, uid, gid) for each entry of one or more concatenated newc archives."""
    off = 0
    while off + 110 <= len(data):
        if data[off:off + 6] != b"070701":
            off += 1  # padding between archives
            continue
        f = [int(data[off + 6 + 8 * i: off + 14 + 8 * i], 16) for i in range(13)]
        mode, uid, gid, size, namesize = f[1], f[2], f[3], f[6], f[11]
        name = data[off + 110: off + 110 + namesize - 1].decode("utf-8", "surrogateescape")
        off = (off + 110 + namesize + 3) & ~3
        off = (off + size + 3) & ~3
        if name == "TRAILER!!!":
            continue
        yield name, mode, uid, gid


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: root-owners.py INITRAMFS.cpio.gz DIR")
    with gzip.open(sys.argv[1]) as f:
        data = f.read()
    root = os.path.abspath(sys.argv[2])
    n = 0
    for name, mode, uid, gid in entries(data):
        rel = os.path.normpath(name.lstrip("/"))
        path = root if rel == "." else os.path.join(root, rel)
        if os.path.commonpath([root, path]) != root or not os.path.lexists(path):
            continue
        value = f"{uid}:{gid}:0{mode:o}".encode()
        if libc.setxattr(path.encode(), XATTR, value, len(value), 0, XATTR_NOFOLLOW) != 0:
            err = ctypes.get_errno()
            sys.exit(f"root-owners: {path}: {os.strerror(err)}")
        n += 1
    if n == 0:
        sys.exit("root-owners: no entries set")


if __name__ == "__main__":
    main()
