"""How `gq top` looks: the themes, the bars and marks, and the setup (m) where
each user chooses them. The choice is in the user's own preferences (prefs.json,
key "top"); a value that this version does not know counts as not chosen."""
import re

from . import gantt, view
from .gantt import PLAIN, S
from .ops import UserError

ROLES = ("job", "accent", "run", "wait", "held", "bad", "alien", "now", "pick", "grey", "hair", "row", "bg", "fg")
# job: your jobs and the memory bars; accent: keys, cursor, first title; alien: not gpuq, little memory
# free; now: the time now; pick: the lit bar; grey: small text; hair: rules and ticks; row: behind the
# row under the cursor; bg, fg: the page. After the |: the other users.
THEMES = {k: v.replace("|", "").split() for k, v in {
    "classic": "61afef 56b6c2 98c379 56b6c2 e5c07b e06c75 d19a66 e06c75 cdd6df 969ca8 5c6067 2c313c 1a1d23 cdd6df"
               " | c678dd 56b6c2 e5c07b 98c379 f08caf",
    "indigo": "818cf8 818cf8 98c379 56b6c2 e5c07b e06c75 d19a66 e06c75 cdd6df 969ca8 5c6067 2c313c 1a1d23 cdd6df"
              " | c678dd 56b6c2 e5c07b 98c379 f08caf",
    "orange": "d0d3d6 ff6220 d0d3d6 b4b8be ff6220 e06c75 d19a66 ff6220 ff6220 969ca8 5c6067 282a2e 1a1d23 d0d3d6"
              " | 8c929c",
    "lime": "d0d3d6 c6ff00 d0d3d6 b4b8be c6ff00 e06c75 d19a66 c6ff00 c6ff00 969ca8 5c6067 282a2e 1a1d23 d0d3d6"
            " | 8c929c",
    "amber": "ffb000 ffb000 ffc64d cc8c00 ffe08a ff6a4d d98f30 ffe08a ffe0a0 b08a3c 6b5320 33260a 171005 ffc64d"
             " | b8860b",
    "matrix": "00e050 39ff6a 39ff6a 1fb850 c8ff70 ff6b6b d0c04a d8ffd8 c8ffd0 64a876 2f5f3a 143018 0a120a a8f0b8"
              " | 2a9d55",
    "mono": "e6e6e6 ffffff d6d6d6 adadad ffffff ffffff c4c4c4 ffffff ffffff 999999 5c5c5c 303030 161616 dedede"
            " | 8c8c8c",
    "synthwave": "ff7edb 36f9f6 72f1b8 36f9f6 fede5d ff5c66 f97e72 fede5d f4eeff a599c4 5d4f7a 3b2d50 241b2f f4eeff"
                 " | b893ce 36f9f6 fede5d 72f1b8",
    "dracula": "bd93f9 ff79c6 50fa7b 8be9fd f1fa8c ff6e6e ffb86c ff6e6e f8f8f2 9aa5d6 565a70 44475a 282a36 f8f8f2"
               " | ff79c6 8be9fd f1fa8c 50fa7b",
    "nord": "88c0d0 81a1c1 a3be8c 8fbcbb ebcb8b dd8a92 dc9a85 dd8a92 eceff4 a3adbf 5b667a 3b4252 2e3440 d8dee9"
            " | c39dbd 8fbcbb ebcb8b a3be8c",
    "gruvbox": "83a598 fabd2f b8bb26 8ec07c fabd2f ff6b57 fe8019 ff6b57 ebdbb2 a89984 665c54 3c3836 282828 ebdbb2"
               " | d3869b 8ec07c fabd2f b8bb26",
    "monokai": "66d9ef ff5c95 a6e22e ae81ff e6db74 ff6d7a fd971f ff5c95 f8f8f2 a59f85 5f5b4c 3e3d32 272822 f8f8f2"
               " | ae81ff e6db74 a6e22e 5fd7a7",
    "tokyo": "7aa2f7 bb9af7 9ece6a 7dcfff e0af68 f7768e ff9e64 f7768e c0caf5 8f98c4 4b5178 292e42 1a1b26 c0caf5"
             " | bb9af7 7dcfff e0af68 9ece6a 73daca",
    "catppuccin": "cba6f7 89b4fa a6e3a1 89dceb f9e2af f38ba8 fab387 f38ba8 f5e0dc a6adc8 585b70 313244 1e1e2e cdd6f4"
                  " | f5c2e7 94e2d5 f9e2af a6e3a1 89b4fa",
    "rose-pine": "c4a7e7 ebbcba 9ccfd8 5aa0bd f6c177 eb6f92 ea9a97 eb6f92 e0def4 908caa 524f67 26233a 191724 e0def4"
                 " | 9ccfd8 f6c177 ebbcba 5aa0bd",
    "everforest": "a7c080 83c092 a7c080 7fbbb3 dbbc7f ef9092 e69875 ef9092 d3c6aa 9da9a0 5c6a72 3d484d 2d353b d3c6aa"
                  " | d699b6 7fbbb3 dbbc7f 83c092",
    "solarized": "3d9fe0 2aa198 9aae10 2aa198 c99a12 f0605c e8703a e8609c eee8d5 8fa0a2 4f6a72 0b3f4c 002b36 a5b2b2"
                 " | 9a9ee8 e8609c c99a12 2aa198",
    "colorblind": "56b4e9 56b4e9 2cc4a0 e79cc6 f0e442 ff7a33 e69f00 f0e442 ffffff 9aa0aa 5c6067 2c313c 1a1d23 d8dce2"
                  " | e79cc6 f0e442 2cc4a0 b0b0ff",
    "paper": "3b47c9 26272b 2c7a3f 1b7280 8a6100 b3261e a64b00 b3261e 26272b 5f636b b3b1aa e9e7e0 fbfaf7 26272b"
             " | 8a3fa8 1b7280 8a6100 2c7a3f",
    "latte": "7a35d6 1e5fe0 2f7d1f 0f7279 8f5500 c90f37 ad3f00 c90f37 4c4f69 62657a bcc0cc dce0e8 eff1f5 4c4f69"
             " | a8327f 0f7279 8f5500 2f7d1f",
}.items()}
# The bars: full and empty cell; with 4 characters the last two stand around it.
BARS = {"line": "━━", "thin": "──", "block": "█░", "smooth": "█ ▕▏", "shade": "▓░", "square": "■·", "dots": "●·",
        "stripes": "▌·", "ticks": "│·", "braille": "⣿⣀", "slash": "╱·", "htop": "| []", "hash": "#-[]", "jobs": "▌·"}
CODE = "▌│║▎┃"  # "jobs": the stripes of each job of a GPU in its memory bar
PAGES = {  # page -> (key, name, choices: the first one is the default, what it is)
    "theme": (("theme", "theme", tuple(THEMES), "20 sets of colours"),
              ("background", "background", ("auto", "theme", "terminal"),
               "auto: your terminal's, but light themes bring their own"),
              ("others", "other users", ("theme", "grey"), "a colour of the theme for each, or all grey"),
              ("reset", "all settings", ("as set", "defaults"), "defaults: forget every choice of these pages")),
    "bars": (("memory", "memory bar", tuple(BARS), "jobs: stripes for each job; dim: asked, not used"),
             ("length", "its length", (10, 16, 24, 32, 47), "cells; shorter if the window is narrow"),
             ("level", "its colour", ("level", "theme"), "level: green, yellow from 60%, red from 90%"),
             ("load", "load", ("dots", "blocks", "bar", "off"), "the last samples, or a bar like that of the memory"),
             ("bars", "timeline bars", ("line", "solid", "soft", "gradient", "hatch"), "the jobs on the timeline")),
    "marks": (("heads", "titles", ("rule", "bold", "chip", "dots", "plain"), "the head of each part"),
              ("tree", "job branches", ("lines", "round", "dots", "none"), "between a GPU and its jobs"),
              ("cursor", "cursor", ("▸", "›", "●", "┃", "→", ">"), "beside the job that the keys act on"),
              ("grid", "hour lines", ("lines", "dots", "crosses", "none"), "through the timeline"),
              ("nowline", "time now", ("┃", "│", "┇", "║"), "the line of now")),
    "layout": (("place", "timeline", ("below", "above", "off"), "below or above the queue, or none"),
               ("hours", "its hours", (12, 6, 24, 48), "a sixth of them before now"),
               ("queue", "queue rows", (5, 3, 8, 12, 20), "about: the timeline comes first; the queue scrolls"),
               ("air", "GPUs", ("close", "spaced"), "spaced: a blank line between them"),
               ("about", "job details", ("auto", 0, 1, 2, 3), "lines about the job under the cursor"),
               ("every", "refresh", (2, 1, 5, 10), "seconds")),
    "colours": tuple((r, name, None, tip) for r, name, tip in (
        ("job", "your jobs", "and the memory bars, if their colour is theme"), ("accent", "accent", "keys, cursor, first title"),
        ("run", "running", "also the load"), ("wait", "queued", ""), ("held", "held", "also marked jobs"),
        ("bad", "errors", ""), ("now", "time now", ""), ("pick", "lit bar", "the job under the cursor"),
        ("grey", "small text", "")))}
OPTIONS = {key: choices for page in PAGES.values() for key, _, choices, _ in page if choices}
SWATCHES = ("ff5f5f ff6220 ffa500 ffd84d c6ff00 7ddc6f 2cc4a0 36f9f6 56b4e9 5c8dff 818cf8 b58cff ff7edb f08caf "
            "ffffff b4b8be").split()


def rgb(text):
    """'#818cf8' or '818cf8' -> (129, 140, 248); None if it is no colour."""
    m = re.fullmatch("#?([0-9a-fA-F]{6})", text) if isinstance(text, str) else None
    return tuple(bytes.fromhex(m[1])) if m else None


def part(conf, key):
    """A dictionary inside a dictionary; {} if it is something else."""
    v = conf.get(key) if isinstance(conf, dict) else None
    return v if isinstance(v, dict) else {}


class Look:
    """The colours (by role), the marks and the layout of one user. conf: what
    prefs.json has under "top". mode: gantt.color_mode()."""

    def __init__(self, conf=None, mode=None):
        self.mode, self.people = mode, {}
        for key, choices in OPTIONS.items():
            v = conf.get(key) if isinstance(conf, dict) else None
            setattr(self, key, v if any(v == c and type(v) is type(c) for c in choices) else choices[0])
        own = part(part(conf, "colours"), self.theme)
        for role, text in zip(ROLES, THEMES[self.theme]):
            setattr(self, role, rgb(own.get(role)) or rgb(text))
        self.users = [rgb(t) for t in THEMES[self.theme][len(ROLES):]] if self.others == "theme" else [self.grey]
        if not mode:                                      # plain text: a row has no background
            self.row = None
        self.light = gantt.contrast(self.bg, (0, 0, 0)) > 10
        self.painted = self.background == "theme" or self.background == "auto" and self.light

    def ink(self, role, bold=False, bg=None):
        return S(fg=getattr(self, role), bg=bg, bold=bold)

    def chip(self, role="accent"):
        return S(fg=self.bg, bg=getattr(self, role), bold=True)

    def state(self, st, bold=False):
        return self.ink({"running": "run", "starting": "run", "queued": "wait", "held": "held", "failed": "bad",
                         "killed": "alien"}.get(st, "grey"), bold)

    def head(self, g, ln, name):
        """The start of a part's first line. Return the next x."""
        if self.heads == "chip":
            return g.text(ln, 0, f" {name} ", self.chip() if self.mode else S(bold=True))
        lead = {"rule": "┼ ", "bold": "━━ "}.get(self.heads, "")
        x = g.text(ln, 0, lead, self.ink("hair" if self.heads == "rule" else "accent"))
        return g.text(ln, x, name, self.ink("accent", True) if self.heads in ("bold", "dots") else S(bold=True))

    def rest(self, g, ln, x):
        """The rest of that line, from x on."""
        if self.heads in ("rule", "dots"):
            text = "─" * (g.w - 1 - x) + "┼" if self.heads == "rule" else "·" * (g.w - x)
            g.text(ln, x, text, self.ink("hair"))

    def shade(self, color, f):
        """The colour nearer to the page: to black, or to white in a light theme."""
        return tuple(min(255, int(c * f + 255 * (1 - f) * self.light)) for c in color)

    def meet(self, snap):
        """Give each user of the snapshot a colour, the same in every part: you
        that of your jobs, the others in name order."""
        me = snap["me"]["user"]
        names = {j["user"] for j in snap["jobs"]} | {f.get("user", "?") for c in snap["gpus"] for f in c["foreign"]}
        self.people = {u: self.users[k % len(self.users)] for k, u in enumerate(sorted(names - {me}))}
        self.people[me] = self.job
        return self

    def user(self, name):
        return S(fg=self.people.get(name, self.grey))

    def fill(self, percent):
        """The role that colours the memory of a GPU."""
        return "job" if self.level == "theme" else "bad" if percent >= 90 else "held" if percent >= 60 else "run"

    def bar(self, percent, n, color, kind=None):
        """A bar of n cells: a list of (character, style)."""
        kind = kind or self.memory
        chars = "█░" if not self.mode and kind in ("line", "thin") else BARS[kind]
        full, empty = S(fg=color), S(fg=self.shade(self.grey, .4))
        size = max(0, min(100, percent)) * n / 100
        k = int(size) if kind == "smooth" else round(size)
        cells = [(chars[0], full)] * k
        if kind == "smooth" and k < n:
            cells.append((" ▏▎▍▌▋▊▉"[int((size - k) * 8)], full))
        cells += [(chars[1], empty)] * (n - len(cells))
        return [(chars[2], self.ink("grey"))] + cells + [(chars[3], self.ink("grey"))] if chars[2:] else cells

    def job_bar(self, c, items, n):
        """The memory of a GPU, with the stripes of each of its jobs in the
        colour of the user: dim what it asked and does not use yet. ╱ is memory
        outside gpuq, · is free."""
        cells, at, total = [], 0, max(1, c["total"])
        for k, x in enumerate(items):
            live = "state" in x
            used = sum(v for g, v in (x.get("used") or {}).items() if int(g) == c["index"]) if live else x["mem"]
            asked = (x["mem_mb"] or total * (x["mode"] == "reserved")) if live else 0
            color = self.people.get(x.get("user"), self.grey) if live else self.alien
            for mb, st in ((used, S(fg=color)), (max(0, asked - used), S(fg=self.shade(color, .45)))):
                at += mb
                cells += [(CODE[k % len(CODE)] if live else "╱", st)] * (round(at * n / total) - len(cells))
        if c["allowed"]:
            cells += [("╱", self.ink("hair"))] * int((c["total"] - c["avail"] - at) * n / total)
        return cells[:n] + [("·", self.ink("hair"))] * (n - len(cells))

    def paint(self, lines):
        """The lines on the background of the theme, if it is asked for: each
        reset of the colours sets those of the page. They leave it on."""
        if not self.mode or not self.painted:
            return lines
        base = gantt._sgr((self.fg, self.bg, False, False), self.mode)
        return [base + ln.replace("\x1b[0", base[:-1]) + "\x1b[K" for ln in lines]


class Setup:
    """The pages of m. The screen above shows each change at once; Enter keeps
    them, Esc brings back what was."""

    HEIGHT = 11  # lines, the same on every page: the screen above does not move

    def __init__(self, conf):
        self.conf = {k: v for k, v in conf.items() if k != "colours"} if isinstance(conf, dict) else {}
        self.conf["colours"] = {t: dict(part(part(conf, "colours"), t)) for t in THEMES}
        self.page, self.at, self.typed = "theme", 0, None

    def result(self):
        """What to save: only what is not the default."""
        if self.conf.get("reset") == "defaults":
            return {}
        now = vars(Look(self.conf))
        out = {k: now[k] for k in OPTIONS if k != "reset" and now[k] != OPTIONS[k][0]}
        own = {t: {r: v for r, v in c.items() if r in ROLES and rgb(v)} for t, c in self.conf["colours"].items()}
        return dict(out, **{"colours": {t: c for t, c in own.items() if c}} if any(own.values()) else {})

    def look(self, mode):
        return Look(self.result(), mode)

    def value(self, key):
        """The value of a field, as the look has it."""
        if key == "reset":
            return self.conf.get("reset", "as set")
        v = getattr(self.look(None), key)
        return v if key in OPTIONS else "#" + bytes(v).hex()

    def key(self, k, up, down, left, right):
        """Take one key. Return "save", "close" or None."""
        key, _, choices, _ = PAGES[self.page][self.at]
        if k in (b"\n", b"\r"):
            self.settle(key)
            return "save"
        if k in (b"\x1b", b"q"):
            return "close"
        if k in (b"\t", b"\x1b[Z"):
            self.settle(key)
            names = list(PAGES)
            self.page = names[(names.index(self.page) + (1 if k == b"\t" else -1)) % len(names)]
            self.at = 0
        elif k in up + down:
            self.settle(key)
            self.at = (self.at + (1 if k in down else -1)) % len(PAGES[self.page])
        elif k in left + right:
            way, self.typed = 1 if k in right else -1, None
            self.after_reset(key)
            if choices:
                self.conf[key] = choices[(choices.index(self.value(key)) + way) % len(choices)]
            else:
                steps = [THEMES[self.look(None).theme][ROLES.index(key)]] + SWATCHES
                now = self.value(key)[1:]
                self.paint(key, steps[((steps.index(now) if now in steps else 0) + way) % len(steps)])
        elif not choices and k in (b"\x7f", b"\b"):
            self.typed = (self.value(key)[1:] if self.typed is None else self.typed)[:-1]
        elif not choices and re.fullmatch(b"[0-9a-fA-F]", k):  # the first one replaces the value
            self.after_reset(key)
            self.typed = ("" if self.typed is None or len(self.typed) == 6 else self.typed) + chr(k[0]).lower()
            if rgb(self.typed):
                self.paint(key, self.typed)

    def after_reset(self, key):
        """A choice after "defaults" starts from the defaults."""
        if key != "reset" and self.conf.get("reset") == "defaults":
            self.conf = {"colours": {t: {} for t in THEMES}}

    def settle(self, key):
        """Leave a typed colour: empty is that of the theme."""
        typed, self.typed = self.typed, None
        if typed == "":
            self.conf["colours"][self.look(None).theme].pop(key, None)
        elif typed is not None and not rgb(typed):
            raise UserError(f"a colour is 6 characters 0-9 a-f, e.g. {self.value(key)}")

    def paint(self, role, text):
        theme = self.look(None).theme
        own = self.conf["colours"][theme]
        own[role] = "#" + text
        if text == THEMES[theme][ROLES.index(role)]:
            del own[role]

    def lines(self, g, t, title):
        """The page in HEIGHT lines of the grid g. t: the look that it makes."""
        title(g, "SETUP", t, [(f" {p} " if p == self.page else p, t.chip() if p == self.page else t.ink("grey"))
                              for p in PAGES])
        first = len(g.lines)
        for n, (key, name, choices, tip) in enumerate(PAGES[self.page]):
            ln, on, val = g.line(), n == self.at, str(self.value(key))
            g.text(ln, 0, t.cursor if on else " ", t.ink("accent", True))
            g.text(ln, 2, name, S(bold=on))
            if not choices and on and self.typed is not None:
                val = "#" + self.typed + "_" * (6 - len(self.typed))
            x = g.text(ln, 17, f"‹ {val} ›" if on else f"  {val}  ", t.ink("accent", True) if on else PLAIN)
            x = max(x + 2, 34)
            if key == "theme":
                for role in ("job", "accent", "run", "wait", "held", "bad", "alien"):
                    x = g.text(ln, x, "██", t.ink(role))
                for color in t.users:
                    x = g.text(ln, x, "██", S(fg=color))
                x += 2
                tip = f"{list(THEMES).index(t.theme) + 1} of {len(THEMES)}"
            elif not choices:
                x = g.text(ln, x, "████", t.ink(key)) + 2
                was = "#" + THEMES[t.theme][ROLES.index(key)]
                notes = ["hard to read" if gantt.contrast(getattr(t, key), t.bg) < 3 else "",
                         f"{t.theme} has {was}" if self.value(key) != was else "", tip]
                tip = " · ".join(n for n in notes if n)
            g.text(ln, x, tip if x + len(tip) <= g.w else tip[:g.w - x - 1] + "…", t.ink("grey"))
        key, _, choices, _ = PAGES[self.page][self.at]
        if choices:
            g.line()
        ln, x = g.line(), 2
        for c in choices or SWATCHES:
            on = c == self.value(key) if choices else "#" + c == self.value(key)
            cells = self.sample(t, key, c)
            if x + len(cells) + 2 > g.w:
                if len(g.lines) - first >= self.HEIGHT - 1:
                    break
                ln, x = g.line(), 2
            for ch, st in cells:
                x = g.text(ln, x, ch, t.chip() if on and st == PLAIN else st)
            x += 1
        g.lines += [[[" ", PLAIN]] for _ in range(self.HEIGHT - 1 - (len(g.lines) - first))]

    @staticmethod
    def sample(t, key, c):
        """A choice as it looks: (character, style). PLAIN is lit for the chosen one."""
        def of(text, st=PLAIN):
            return [(ch, st) for ch in text]
        if key == "theme":
            look = Look({"theme": c}, t.mode)
            return of(f" {c} ", PLAIN if c == t.theme else S(fg=t.fg if look.light != t.light else look.accent))
        if key not in OPTIONS:
            return of("███", S(fg=rgb(c)))
        name = of(f" {c} " + {"hours": "h ", "every": "s "}.get(key, ""))
        if key == "memory":
            stripes = [("▌", t.ink("job"))] * 2 + [("│", S(fg=t.users[0]))] * 2 + [("·", t.ink("hair"))] * 2
            return name + (stripes if c == "jobs" else t.bar(60, 6, t.job, c)) + of(" ", t.ink("grey"))
        art = {"heads": {"rule": "┼ Q ─┼", "bold": "━━ Q", "chip": "▐Q▌", "dots": "Q ····", "plain": "Q"},
               "tree": {"lines": "├─", "round": "╰─", "dots": "··"},
               "grid": {"lines": "│", "dots": "·", "crosses": "+"},
               "load": {"dots": "⣀⣤⣶⣿", "blocks": "▂▄▆█", "bar": "━━──"},
               "bars": {"solid": "██▓▓", "soft": "▓▓▒▒", "gradient": "░▒▓█", "hatch": "██╱╱", "line": "━━──"}
               }.get(key, {}).get(c, "")
        return name + of(art + " " if art else "", t.ink("job" if key in ("load", "bars") else "grey"))


def load(prefs):
    return part(prefs, "top")


def free(avail, total):
    """The role of the free memory: plenty, little, almost none."""
    return {view.RED: "bad", view.ORANGE: "alien"}.get(view.free_rgb(avail, total), "run")
