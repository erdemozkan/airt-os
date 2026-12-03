#!/usr/bin/env python3
"""Records the README's demo (docs/demo.gif): a real airtd and airt-cli session, drawn as a terminal window.

    cargo build --release --no-default-features -p airtd -p airt-cli
    ./os-image/fetch-model.sh qwen3
    python3 docs/make-demo.py                      # record, then draw docs/demo.gif
    python3 docs/make-demo.py --record session.json
    python3 docs/make-demo.py --render session.json docs/demo.gif

Recording runs a real bash in a pseudo-terminal, in a temporary directory, with the release binaries,
and keeps every piece of output with the time it arrived. Drawing replays it: each command is typed out
(a presentation: about 45 characters a second), then its output appears at the times it really arrived,
so a reply streams at the speed it was generated. The only other edits are the pauses between commands
and one cleared screen before the chat (bash also waits 0.25 s before each prompt while recording, so that
airtd's start-up lines print before the next one). Needs Pillow and ffmpeg.

The speeds in the GIF are measured, so record on a quiet machine: recording waits until no
`examples/infer` run has been going for 12 s, and fails if one is running between its commands.
"""
import fcntl, json, os, pty, re, select, shutil, struct, subprocess, sys, tempfile, termios, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "Qwen3-0.6B-Q8_0.gguf"
THREADS = 4
COLS, ROWS = 125, 27
SENTINEL = "<<airt-prompt>>"  # bash's prompt while recording; drawn as `$ `

# (command, seconds held after its output, clear the screen afterwards)
SCRIPT = [
    ("airtd &", 1.0, False),
    ("airt-cli device pi5", 3.0, True),
    ("airt-cli chat Name the four largest planets in our solar system, largest first.", 1.8, False),
    ("airt-cli fork 1", 1.2, False),
    ("airt-cli chat --session 2 Which one has the most famous rings?", 3.4, False),
]


# ---------------------------------------------------------------- recording

def infer_running():
    out = subprocess.run(["ps", "-Ao", "comm"], capture_output=True, text=True).stdout
    return any(line.rstrip().endswith("examples/infer") for line in out.splitlines())


def wait_quiet(seconds=12.0, limit=600):
    start, quiet_since = time.time(), None
    while time.time() - start < limit:
        if infer_running():
            quiet_since = None
        elif quiet_since is None:
            quiet_since = time.time()
        elif time.time() - quiet_since >= seconds:
            return
        time.sleep(0.2)
    sys.exit("another examples/infer run kept the machine busy; try again later")


def read_until_prompt(fd, timeout=60.0):
    """Output chunks (seconds since the call, text) until bash prints its prompt again."""
    t0, buf, chunks = time.monotonic(), "", []
    while True:
        left = timeout - (time.monotonic() - t0)
        if left <= 0:
            raise RuntimeError(f"no prompt after {timeout} s; got {buf!r}")
        r, _, _ = select.select([fd], [], [], min(left, 0.05))
        if not r:
            continue
        data = os.read(fd, 65536).decode("utf-8", "replace")
        chunks.append((time.monotonic() - t0, data))
        buf += data
        if buf.endswith(SENTINEL):
            return chunks


def record(out_path):
    bins = os.path.join(REPO, "target", "release")
    model = os.path.join(REPO, "dist", "cache", "models", MODEL)
    for p in (os.path.join(bins, "airtd"), os.path.join(bins, "airt-cli"), model):
        if not os.path.exists(p):
            sys.exit(f"missing {os.path.relpath(p, REPO)} (see the top of this file)")
    work = tempfile.mkdtemp(prefix="airt-demo-")
    os.symlink(os.path.dirname(model), os.path.join(work, "models"))
    env = {
        "PATH": f"{bins}:/usr/bin:/bin", "TERM": "xterm-256color", "LANG": "en_US.UTF-8", "HOME": work,
        "AIRT_SOCKET": "airtd.sock", "AIRT_SWAP": "kv.swap", "AIRT_AUDIT_LOG": "audit.jsonl",
        "AIRT_THREADS": str(THREADS), "AIRT_MODEL": f"models/{MODEL}",
    }
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(work)
        os.execve("/bin/bash", ["bash", "--norc", "--noprofile", "-i"], env)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
    busy = False  # checked between commands, not during them (ps costs CPU too); a run lasts longer than this
    steps = []
    try:
        # no echo (the drawing types the commands), a plain prompt to find, and a short pause before each
        # prompt so that airtd's start-up lines come before the next one
        os.write(fd, f"stty -echo; bind 'set enable-bracketed-paste off'; PROMPT_COMMAND='sleep 0.25'; PS1='{SENTINEL}'\n".encode())
        read_until_prompt(fd, 10)
        time.sleep(0.3)
        while select.select([fd], [], [], 0.2)[0]:
            os.read(fd, 65536)
        wait_quiet()
        for cmd, hold, clear in SCRIPT:
            os.write(fd, (cmd + "\n").encode())
            steps.append({"cmd": cmd, "hold": hold, "clear": clear, "out": read_until_prompt(fd, 60)})
            busy = busy or infer_running()
            time.sleep(0.2)
    finally:
        os.write(fd, b"kill %1; wait; exit\n")
        try:
            while select.select([fd], [], [], 5)[0] and os.read(fd, 65536):
                pass
        except OSError:
            pass
        os.waitpid(pid, 0)
        shutil.rmtree(work, ignore_errors=True)
    if busy:
        sys.exit("an examples/infer run started while recording: the speeds are not clean; record again")
    with open(out_path, "w") as f:
        json.dump({"cols": COLS, "rows": ROWS, "steps": steps}, f, indent=1)
    print(f"recorded {out_path}")


# ---------------------------------------------------------------- drawing

S = 2                       # drawn at twice the size, then scaled down: smooth text
W = 1080
FONT_PX, LINE = 13, 19      # at 1x
PAD_X, PAD_Y, BAR = 18, 16, 38
MARGIN = 22
FPS = 25
TYPE_CPS = 45

BG = (30, 30, 46)
FG = (205, 214, 244)
DIM = (127, 132, 156)
PROMPT = (203, 166, 247)
CURSOR = (245, 224, 220)
BAR_BG = (24, 24, 37)
DOTS = [(237, 106, 94), (245, 191, 79), (98, 197, 84)]
BACK_TOP, BACK_BOTTOM = (76, 61, 200), (20, 110, 170)


class Screen:
    """A small terminal: wraps at the last column, scrolls, keeps a colour per cell."""

    def __init__(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.clear()

    def clear(self):
        self.lines = [[]]
        self.col = 0

    def put(self, text, colour=FG):
        text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07", "", text)
        for ch in text:
            if ch == "\n":
                self.lines.append([])
                self.col = 0
            elif ch == "\r":
                self.col = 0
            elif ch >= " ":
                if self.col == self.cols:
                    self.lines.append([])
                    self.col = 0
                line = self.lines[-1]
                if self.col < len(line):
                    line[self.col] = (ch, colour)
                else:
                    line.append((ch, colour))
                self.col += 1
        del self.lines[:-self.rows]

    def prompt(self):
        self.put("$ ", PROMPT)

    def output(self, text):
        parts = text.split(SENTINEL)
        for i, part in enumerate(parts):
            if i:
                self.prompt()
            self.put(part.replace("\r\n", "\n"))

    def state(self, cursor):
        return (tuple(tuple(l) for l in self.lines), cursor)


def timeline(rec):
    """(seconds, screen state) at FPS, merged where nothing changes."""
    scr = Screen(rec["cols"], rec["rows"])
    scr.prompt()
    frames = []
    t = 0.0

    def snap(until, cursor=True):
        nonlocal t
        while t < until - 1e-9:
            frames.append([scr.state(cursor), 1.0 / FPS])
            t += 1.0 / FPS

    snap(0.6)
    for step in rec["steps"]:
        cmd = step["cmd"]
        start = t
        typed = 0
        while typed < len(cmd):
            n = min(len(cmd), int((t - start) * TYPE_CPS) + 1)
            scr.put(cmd[typed:n])
            typed = n
            snap(t + 1.0 / FPS)
        snap(t + 0.35)
        scr.put("\n")
        enter = t
        for dt, text in step["out"]:
            snap(enter + dt, cursor=False)
            scr.output(text)
        snap(t + step["hold"])
        if step["clear"]:
            scr.clear()
            scr.prompt()
            snap(t + 0.5)
    merged = []
    for st, d in frames:
        if merged and merged[-1][0] == st:
            merged[-1][1] += d
        else:
            merged.append([st, d])
    return merged


def render(rec_path, gif_path):
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    rec = json.load(open(rec_path))
    font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", FONT_PX * S, index=0)
    bold = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", FONT_PX * S, index=1)
    cw = font.getlength("M") / S
    win_w = W - 2 * MARGIN
    cols = rec["cols"]
    assert PAD_X * 2 + cols * cw <= win_w, f"{cols} columns do not fit"
    win_h = BAR + PAD_Y * 2 + rec["rows"] * LINE
    H = win_h + 2 * MARGIN
    H += H % 2

    # backdrop: a diagonal gradient, the window's soft shadow, the window and its title bar
    back = Image.new("RGB", (W * S, H * S))
    px = ImageDraw.Draw(back)
    for y in range(H * S):
        a = y / (H * S - 1)
        px.line([(0, y), (W * S, y)], fill=tuple(int(BACK_TOP[i] * (1 - a) + BACK_BOTTOM[i] * a) for i in range(3)))
    shadow = Image.new("L", back.size, 0)
    x0, y0, x1, y1 = MARGIN * S, MARGIN * S, (W - MARGIN) * S, (MARGIN + win_h) * S
    ImageDraw.Draw(shadow).rounded_rectangle((x0, y0 + 10 * S, x1, y1 + 10 * S), 14 * S, fill=150)
    shadow = shadow.filter(ImageFilter.GaussianBlur(14 * S))
    back.paste(Image.new("RGB", back.size, (8, 8, 20)), (0, 0), shadow)
    px = ImageDraw.Draw(back)
    px.rounded_rectangle((x0, y0, x1, y1), 12 * S, fill=BG)
    px.rounded_rectangle((x0, y0, x1, y0 + BAR * S), 12 * S, fill=BAR_BG)
    px.rectangle((x0, y0 + (BAR - 12) * S, x1, y0 + BAR * S), fill=BAR_BG)
    for i, c in enumerate(DOTS):
        cx, cy, r = x0 + (22 + 20 * i) * S, y0 + BAR // 2 * S, 6 * S
        px.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c)
    title = "airtd and airt-cli, native on macOS"
    tw = font.getlength(title)
    px.text(((x0 + x1 - tw) / 2, y0 + (BAR * S - FONT_PX * S) / 2 - 2 * S), title, font=font, fill=DIM)

    tx, ty = (MARGIN + PAD_X) * S, (MARGIN + BAR + PAD_Y) * S
    frames = timeline(rec)
    tmp = tempfile.mkdtemp(prefix="airt-demo-frames-")
    concat = []
    try:
        for n, ((lines, cursor), dur) in enumerate(frames):
            im = back.copy()
            d = ImageDraw.Draw(im)
            for r, line in enumerate(lines):
                y = ty + r * LINE * S
                runs, i = [], 0
                while i < len(line):
                    j = i
                    while j < len(line) and line[j][1] == line[i][1]:
                        j += 1
                    runs.append((i, "".join(c for c, _ in line[i:j]), line[i][1]))
                    i = j
                for c0, text, colour in runs:
                    d.text((tx + c0 * cw * S, y), text, font=bold if colour == PROMPT else font, fill=colour)
            if cursor:
                r, c = len(lines) - 1, len(lines[-1])
                cx, cy = tx + c * cw * S, ty + r * LINE * S - 2 * S
                d.rectangle((cx, cy, cx + cw * S, cy + (LINE - 2) * S), fill=CURSOR)
            im = im.resize((W, H), Image.LANCZOS)
            path = os.path.join(tmp, f"{n:05d}.png")
            im.save(path)
            concat.append(f"file '{path}'\nduration {dur:.3f}\n")
        concat.append(f"file '{path}'\n")
        with open(os.path.join(tmp, "list.txt"), "w") as f:
            f.writelines(concat)
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", os.path.join(tmp, "list.txt"),
            "-filter_complex",
            "[0:v]split[a][b];[a]palettegen=max_colors=256:stats_mode=full[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
            "-fps_mode", "vfr", "-loop", "0", gif_path,
        ], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    total = sum(d for _, d in frames)
    print(f"drew {gif_path}: {W}x{H}, {len(frames)} frames, {total:.1f} s")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--record"] and len(a) == 2:
        record(a[1])
    elif a[:1] == ["--render"] and len(a) == 3:
        render(a[1], a[2])
    elif not a:
        rec = os.path.join(tempfile.mkdtemp(prefix="airt-demo-"), "session.json")
        record(rec)
        render(rec, os.path.join(REPO, "docs", "demo.gif"))
    else:
        sys.exit(__doc__)
