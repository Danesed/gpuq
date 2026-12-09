"""R8 (one reader): every read of text that the OS or users control goes
through gpuq/osread.py (bytes in; surrogateescape, U+FFFD or bytes out).
This lint (AST, R9-5) fails on any read that decodes text outside osread:
open/io.open/codecs.open/os.fdopen/X.open in a text read mode, X.read_text,
any .decode(), str(bytes, enc), json.loads of a call that is not osread's,
sys.stdin.read*, and subprocess text options (text=, universal_newlines=,
encoding=, errors=). The explicit allowlist names each exception and why:
the daemon's and the client's own data."""
import ast
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (file, enclosing function, rule): why each is allowed
ALLOW = {
    ("web.py", "read_web", "open-text"): "gpuq's own page assets, shipped with the code",
    ("web.py", "_sha", "decode"): "base64 output, always ASCII",
    ("api.py", "agent_pid", "open-text"): "gpuq's own lock file (a pid it wrote)",
    ("cli.py", "cmd_serve", "open-text"): "gpuq's own lock file, opened only to flock",
    ("api.py", "handle_request", "decode"): "the request: strict on purpose, refused cleanly",
    ("api.py", "handle_request", "json-of-bytes"): "the same request",
    ("api.py", "load_plan", "decode"): "a TOML plan is UTF-8 by spec; a bad one is refused",
    ("sched.py", "decode_answer", "decode"): "the helper's answer: strict, BAD on error",
    ("sched.py", "decode_answer", "json-of-bytes"): "the same answer",
    ("gpu.py", "proc_stat", "decode"): "the kernel's one-letter state field",
    ("wrap.py", "state_of", "decode"): "the kernel's one-letter state field",
    ("limits.py", "read_rules", "decode"): "latin-1 never fails",
    ("proxy.py", "leader_exit", "json-of-bytes"): "the wrapper's own .cmd file; ValueError caught",
    ("store.py", "load_spec", "json-of-bytes"): "a spec file written by gpuq",
    ("store.py", "load_prefs", "json-of-bytes"): "a prefs file written by gpuq; errors caught",
    ("store.py", "clip", "decode"): "cuts gpuq's own valid UTF-8 at a byte bound",
    ("tui.py", "prompt", "decode"): "the user's own keyboard input in curses",
    ("wrap.py", "main", "json-of-bytes"): "the daemon's own request on stdin",
    ("wrap.py", "main", "stdin-text"): "the same request",
}


def violations(pkg):
    out = []
    for name in sorted(os.listdir(pkg)):
        if not name.endswith(".py") or name == "osread.py":
            continue
        tree = ast.parse(open(os.path.join(pkg, name), "rb").read(), name)
        stack = []

        def visit(node):
            is_fn = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            if is_fn:
                stack.append(node.name)
            if isinstance(node, ast.Call):
                for rule in rules(node):
                    fn = stack[-1] if stack else "<module>"
                    if (name, fn, rule) not in ALLOW:
                        out.append(f"{name}:{node.lineno} in {fn}: {rule}")
            for child in ast.iter_child_nodes(node):
                visit(child)
            if is_fn:
                stack.pop()
        visit(tree)
    return out


def binary_mode(call, pos):
    """True when the open() cannot decode text: a "b" mode, or a write-only mode."""
    kws = {k.arg: k.value for k in call.keywords if k.arg}
    mode = call.args[pos] if len(call.args) > pos else kws.get("mode")
    if mode is None:
        return False  # the default mode is "r"
    if not (isinstance(mode, ast.Constant) and isinstance(mode.value, str)):
        return False  # unknown at lint time: flag it
    m = mode.value
    return "b" in m or ("r" not in m and "+" not in m)


def dotted(node):
    """'a.b.c' for a Name/Attribute chain, else ''."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def rules(call):
    """The forms that decode text (R9-5): text-mode open() in every spelling
    (open, io.open, codecs.open, os.fdopen, X.open), Path.read_text, any
    .decode(), str(bytes, enc), json.loads of a call result that is not
    osread's, sys.stdin used as text, and subprocess text options."""
    f = call.func
    name = dotted(f)
    kws = {k.arg: k.value for k in call.keywords if k.arg}
    if name in ("open", "io.open", "codecs.open") and not binary_mode(call, 1):
        yield "open-text"
    elif name == "os.fdopen" and not binary_mode(call, 1):
        yield "open-text"
    elif (isinstance(f, ast.Attribute) and f.attr == "open"
          and name not in ("os.open", "webbrowser.open", "io.open", "codecs.open")
          and not binary_mode(call, 0)):
        yield "open-text"  # Path(...).open() and the like
    if isinstance(f, ast.Attribute) and f.attr == "read_text" and not name.startswith("osread."):
        yield "open-text"
    if any(k in kws for k in ("text", "universal_newlines")):
        yield "subprocess-text"
    if isinstance(f, ast.Attribute) and f.attr in ("run", "Popen", "check_output", "call") \
            and any(k in kws for k in ("encoding", "errors")):
        yield "subprocess-text"
    if isinstance(f, ast.Attribute) and f.attr == "decode":
        yield "decode"
    if name == "str" and len(call.args) >= 2:
        yield "decode"
    if name in ("json.loads", "json.load") and call.args and isinstance(call.args[0], ast.Call) \
            and not dotted(call.args[0].func).startswith("osread."):
        yield "json-of-bytes"
    if name in ("sys.stdin.read", "sys.stdin.readline", "sys.stdin.readlines"):
        yield "stdin-text"


def test_no_text_read_outside_osread():
    bad = violations(os.path.join(ROOT, "gpuq"))
    assert not bad, "read OS/user text through gpuq/osread.py:\n" + "\n".join(bad)


def test_the_lint_catches_each_rule(tmp_path):
    (tmp_path / "x.py").write_text(
        "import subprocess, io, os, sys, json, pathlib\n"
        "def f():\n"
        "    open('/proc/1/stat').read()\n"
        "    open('/proc/1/stat', 'r')\n"
        "    subprocess.run(['x'], text=True)\n"
        "    subprocess.run(['x'], encoding='utf-8')\n"
        "    b''.decode(errors='replace')\n"
        # the eight forms of R9-5
        "    os.fdopen(os.open('/proc/1/stat', 0)).read()\n"
        "    io.open('/proc/1/stat').read()\n"
        "    pathlib.Path('/proc/1/stat').read_text()\n"
        "    open('/proc/1/stat', 'rb').read().decode()\n"
        "    json.loads(open('/proc/1/stat', 'rb').read())\n"
        "    subprocess.check_output(['x']).decode('utf-8')\n"
        "    str(b'', 'utf-8')\n"
        "    sys.stdin.read()\n"
        # not flagged: bytes reads, write-only text, osread
        "    open('/proc/1/stat', 'rb')\n"
        "    os.fdopen(3, 'w').write('x')\n"
        "    osread.read_text('/proc/1/stat')\n"
        "    json.loads(osread.read_text('/proc/1/stat'))\n")
    found = violations(str(tmp_path))
    assert [int(v.split(":")[1].split()[0]) for v in found] == list(range(3, 16)), found


def test_osread_never_raises_on_bad_bytes(tmp_path):
    sys.path.insert(0, ROOT)
    from gpuq import osread
    p = tmp_path / "f"
    p.write_bytes(b"a\xff\xfe\x00b\n")
    assert osread.read_text(str(p)) == "a\udcff\udcfe\x00b\n"
    assert osread.shown(b"\xff") == "�"
    assert osread.run([sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'\\xff')"],
                      capture_output=True).stdout == "\udcff"
