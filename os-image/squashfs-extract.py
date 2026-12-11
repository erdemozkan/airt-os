#!/usr/bin/env python3
"""Copy files out of a squashfs image (Alpine's modloop) without mounting it.

    squashfs-extract.py IMAGE OUTDIR PATH...   # regular files, to OUTDIR/PATH
    squashfs-extract.py IMAGE --list DIR       # the names in a directory

Squashfs 4.0 with xz, gzip or uncompressed blocks (Python's standard
library only). Used by build-image.sh for kernel modules that Alpine's
initramfs-virt lacks; macOS cannot mount squashfs.
"""
import lzma
import os
import struct
import sys
import zlib

MD_SIZE = 8192


class Squashfs:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.img = f.read()
        (magic, _inodes, _mtime, self.block_size, _frags, comp, _blog, _flags, _ids,
         major, _minor, self.root_ref, _used, _id_t, _xattr_t, self.inode_t, self.dir_t,
         self.frag_t, _export_t) = struct.unpack_from("<IIIIIHHHHHHQQQQQQQQ", self.img, 0)
        if magic != 0x73717368 or major != 4:
            raise SystemExit("not a squashfs 4.0 image")
        if comp not in (1, 4):
            raise SystemExit(f"unsupported squashfs compressor {comp} (gzip and xz only)")
        self.comp = comp
        self.md_cache = {}

    def decompress(self, data):
        return zlib.decompress(data) if self.comp == 1 else lzma.decompress(data)

    def md_block(self, pos):
        """The metadata block at absolute position pos: (data, position of the next block)."""
        if pos not in self.md_cache:
            (hdr,) = struct.unpack_from("<H", self.img, pos)
            size = hdr & 0x7FFF
            raw = self.img[pos + 2:pos + 2 + size]
            data = raw if hdr & 0x8000 else self.decompress(raw)
            self.md_cache[pos] = (data, pos + 2 + size)
        return self.md_cache[pos]

    def md_read(self, table, block, offset, length):
        """length bytes of a metadata table, from (block, offset)."""
        out = b""
        pos = table + block
        while len(out) < length:
            data, nxt = self.md_block(pos)
            out += data[offset:]
            offset = 0
            pos = nxt
        return out[:length]

    def inode(self, ref):
        block, offset = ref >> 16, ref & 0xFFFF
        # The largest inodes read here are a file with its block list; read generously.
        head = self.md_read(self.inode_t, block, offset, 64)
        itype = struct.unpack_from("<H", head, 0)[0]
        if itype == 1:  # basic directory
            start, _nlink, size, off, _parent = struct.unpack_from("<IIHHI", head, 16)
            return ("dir", start, off, size)
        if itype == 8:  # extended directory
            _nlink, size, start, _parent, _idx, off, _x = struct.unpack_from("<IIIIHHI", head, 16)
            return ("dir", start, off, size)
        if itype in (2, 9):
            if itype == 2:
                start, frag, frag_off, size = struct.unpack_from("<IIII", head, 16)
                list_at = 32
            else:
                start, size, _sparse, _nlink, frag, frag_off, _x = struct.unpack_from("<QQQIIII", head, 16)
                list_at = 56
            nblocks = size // self.block_size if frag != 0xFFFFFFFF else -(-size // self.block_size)
            raw = self.md_read(self.inode_t, block, offset, list_at + 4 * nblocks)
            sizes = struct.unpack_from(f"<{nblocks}I", raw, list_at)
            return ("file", start, sizes, size, frag, frag_off)
        return ("other",)

    def listdir(self, ino):
        _, start, off, size = ino
        data = self.md_read(self.dir_t, start, off, size - 3)
        entries, i = {}, 0
        while i < len(data):
            count, iblock, _inum = struct.unpack_from("<III", data, i)
            i += 12
            for _ in range(count + 1):
                ioff, _idelta, _t, nlen = struct.unpack_from("<HhHH", data, i)
                name = data[i + 8:i + 8 + nlen + 1].decode()
                entries[name] = (iblock << 16) | ioff
                i += 8 + nlen + 1
        return entries

    def lookup(self, path):
        ino = self.inode(self.root_ref)
        for part in [p for p in path.split("/") if p]:
            if ino[0] != "dir":
                raise SystemExit(f"{path}: not a directory on the way")
            entries = self.listdir(ino)
            if part not in entries:
                raise SystemExit(f"{path}: not in the image")
            ino = self.inode(entries[part])
        return ino

    def read_file(self, ino):
        _, start, sizes, size, frag, frag_off = ino
        out, pos = bytearray(), start
        for s in sizes:
            n = s & 0xFFFFFF
            if n == 0:
                out += bytes(self.block_size)
                continue
            raw = self.img[pos:pos + n]
            out += raw if s & 0x1000000 else self.decompress(raw)
            pos += n
        if frag != 0xFFFFFFFF:
            (index_pos,) = struct.unpack_from("<Q", self.img, self.frag_t + 8 * (frag // 512))
            entry = self.md_read(index_pos, 0, 16 * (frag % 512), 16)
            fstart, fsize, _ = struct.unpack_from("<QII", entry, 0)
            n = fsize & 0xFFFFFF
            raw = self.img[fstart:fstart + n]
            block = raw if fsize & 0x1000000 else self.decompress(raw)
            out += block[frag_off:frag_off + size - len(out)]
        return bytes(out[:size])


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    fs = Squashfs(sys.argv[1])
    if sys.argv[2] == "--list":
        ino = fs.lookup(sys.argv[3])
        if ino[0] != "dir":
            raise SystemExit(f"{sys.argv[3]}: not a directory")
        print("\n".join(sorted(fs.listdir(ino))))
        return
    outdir = sys.argv[2]
    for path in sys.argv[3:]:
        if path.startswith("/") or ".." in path.split("/"):
            raise SystemExit(f"{path}: give a relative path inside the image")
        ino = fs.lookup(path)
        if ino[0] != "file":
            raise SystemExit(f"{path}: not a regular file")
        out = os.path.join(outdir, path)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as f:
            f.write(fs.read_file(ino))


if __name__ == "__main__":
    main()
