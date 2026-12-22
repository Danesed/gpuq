"""`gq ui`: a small web dashboard, served by the user's own process.

The server runs only while `gq ui` runs and does work only when the page asks
(at most about once per second). It listens on a Unix socket in a private
0700 folder (R9-1, R9-2): only its own user can connect, and the kernel says
who connects (SO_PEERCRED), so no other user can take its connections. The
browser reaches it through `ssh -L PORT:/path/ui.sock`. TCP on 127.0.0.1 is
an opt-in (`gq ui --tcp`). It runs as the user who started it, so every
action reaches the scheduler with that user's identity. A random token in
the URL is always needed. Standard library only; the page is
gpuq/web/index.html + app.js + app.css, with no external resources.

The page never puts server data into HTML: app.js sets textContent only. The
strict Content-Security-Policy allows no inline script and no script from
elsewhere, so even a missed escape cannot run code.
"""
import base64
import gzip
import hashlib
import json
import os
import re
import secrets
import socket
import socketserver
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from . import api, store, view
from .ops import UserError

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
PAGE = os.path.join(WEB, "index.html")
ASSETS = {"/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/app.css": ("app.css", "text/css; charset=utf-8")}
MAX_BODY = 65536
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def read_web(name):
    with open(os.path.join(WEB, name), encoding="utf-8") as f:
        return f.read()


def page_html():
    return read_web("index.html")


def _sha(text):
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


def static_page(snap, refresh=None):
    """The dashboard as one read-only file with the data inside (gq gantt --html).
    The data is JSON with every '<' written as \\u003c, so no value can close the
    script element; a CSP with the hashes of the inline parts blocks all else."""
    data = (json.dumps(snap).replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
    js, css = read_web("app.js"), read_web("app.css")
    if "</" in js or "</" in css:
        raise ValueError("app.js and app.css must not contain '</'")
    boot = f"window.GQ_STATIC = {data};"
    csp = (f"default-src 'none'; script-src {_sha(boot)} {_sha(js)}; style-src {_sha(css)}; "
           "img-src data:; base-uri 'none'; form-action 'none'")
    head = f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
    if refresh:
        head += f'<meta http-equiv="refresh" content="{int(refresh)}">'
    html = page_html().replace("<!--GQ_HEAD-->", head)
    html = html.replace('<link rel="stylesheet" href="/app.css">', f"<style>{css}</style>")
    html = html.replace('<script src="/app.js"></script>', f"<script>{js}</script>")
    return html.replace("<!--GQ_STATIC-->", f"<script>{boot}</script>")


class UI:
    def __init__(self):
        self.token = secrets.token_urlsafe(18)
        self.cache = (0.0, None)
        self.lock = threading.Lock()

    def state(self):
        with self.lock:
            t, v = self.cache
            if time.time() - t >= 1.0:  # at most one snapshot per second
                v = api.call("snapshot")
                v["groups"] = [{"ids": r["ids"], "name": r["name"], "text": view.id_text(r)}
                               for r in view.fold(view.sort_jobs(v["jobs"])) if "ids" in r]
                self.cache = (time.time(), v)
        prefs = store.load_prefs()
        return dict(v, prefs={k: prefs.get(k) for k in
                              ("theme", "tour_seen", "default_gpus", "default_mode")})

    def act(self, path, body):
        m = re.fullmatch(r"/api/jobs/(\w+)", path)
        if m:  # one action on many jobs
            ids = body.get("ids")
            if not isinstance(ids, list) or not all(type(i) is int and i > 0 for i in ids):
                raise UserError("ids must be a list of job ids")
            if m.group(1) == "move":
                api.move_jobs(ids, first=body.get("first") is True, last=body.get("last") is True,
                              before=body.get("before"), after=body.get("after"))
            else:
                api.each(ids, lambda i: self.act(f"/api/job/{i}/{m.group(1)}", body))
            return {"ids": ids}
        m = re.fullmatch(r"/api/job/(\d+)/(\w+)", path)
        if m:
            jid, action = int(m.group(1)), m.group(2)
            if action in ("hold", "release"):
                return api.call("hold", id=jid, on=action == "hold")
            if action == "cancel":
                if body.get("confirm") is not True:
                    raise UserError("cancel needs confirm: true")
                return api.call("cancel", id=jid, grace=10)
            if action == "retry":
                return api.call("retry", id=jid)
            if action == "set":
                keys = {"prio", "gpu_ids", "mode", "est", "mem", "cores"}
                return api.call("set_job", id=jid, **{k: v for k, v in body.items()
                                                      if k in keys})
            if action == "move":
                return api.call("move", id=jid, before=body.get("before"),
                                after=body.get("after"))
        if path == "/api/config":
            keys = {"gpus", "cores", "reserve", "headroom", "details"}
            return api.call("set_config", **{k: v for k, v in body.items() if k in keys})
        if path == "/api/prefs":
            keys = {"theme", "tour_seen", "default_gpus", "default_mode"}
            return store.save_prefs(**{k: v for k, v in body.items() if k in keys})
        raise UserError(f"unknown action {path}")

    def job(self, jid):
        d = api.call("job_detail", id=jid)
        d["log_tail"] = api.log_tail(d, 200)
        return d


def make_handler(ui, port):
    """port: the TCP port, or None on the Unix socket (the browser's port is
    the ssh tunnel's, any). The host name must be localhost: no DNS rebinding."""
    host_rx = re.compile(r"(localhost|127\.0\.0\.1):" + (str(port) if port else r"\d{1,5}"))

    class Allowed:
        def __contains__(self, host):
            return bool(host and host_rx.fullmatch(host))
    allowed_hosts = Allowed()

    class Handler(BaseHTTPRequestHandler):
        timeout = CONN_TIMEOUT  # an idle or slow connection is closed (R7-5)

        def setup(self):
            # One deadline for the whole request, from accept to the end of
            # the body, not a timeout per read (R8-4): a client that sends one
            # byte every few seconds is closed at the deadline.
            super().setup()
            self.rfile = DeadlineReader(self.connection, time.monotonic() + REQUEST_DEADLINE)

        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            small = len(data) > 4096 and "gzip" in self.headers.get("Accept-Encoding", "")
            if small:  # the page often comes through ssh: 2 MB of JSON every 2 s
                data = gzip.compress(data, 1)
            self.send_response(code)
            if small:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def check(self):
            """Only this user's browser: right Host (no DNS rebinding), right token."""
            if self.headers.get("Host") not in allowed_hosts:
                self.send(403, {"error": "bad host"})
                return False
            if not secrets.compare_digest(self.headers.get("X-Gq-Token", ""), ui.token):
                self.send(403, {"error": "missing or wrong token: open the URL that "
                                         "gq ui printed"})
                return False
            return True

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/":
                if self.headers.get("Host") not in allowed_hosts:
                    return self.send(403, {"error": "bad host"})
                return self.send(200, page_html().replace("<!--GQ_HEAD-->", "").replace(
                    "<!--GQ_STATIC-->", ""), "text/html; charset=utf-8")
            if url.path in ASSETS:
                if self.headers.get("Host") not in allowed_hosts:
                    return self.send(403, {"error": "bad host"})
                name, ctype = ASSETS[url.path]
                return self.send(200, read_web(name), ctype)
            if not self.check():
                return
            try:
                if url.path == "/api/state":
                    return self.send(200, ui.state())
                m = re.fullmatch(r"/api/job/(\d+)", url.path)
                if m:
                    return self.send(200, ui.job(int(m.group(1))))
                self.send(404, {"error": "not found"})
            except UserError as e:
                self.send(400, {"error": str(e)})

        def do_POST(self):
            if not self.check():
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self.send(413, {"error": "request too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise UserError("body must be a JSON object")
                res = ui.act(urlsplit(self.path).path, body)
                ui.cache = (0.0, None)
                self.send(200, {"ok": True, "result": res})
            except (UserError, ValueError) as e:
                self.send(400, {"error": str(e)})

    return Handler


CONN_TIMEOUT = 10     # seconds a connection may wait for its next bytes
REQUEST_DEADLINE = 5  # seconds for a whole request, headers and body (R8-4)
MAX_CONNS = 16        # connections served at once (R7-5)
LOCAL_PORT = 8765     # the laptop's port in the printed ssh line


class DeadlineReader:
    """The request's input with one deadline for all reads (R8-4)."""

    def __init__(self, sock, deadline):
        self.sock, self.deadline, self.buf = sock, deadline, b""

    def _fill(self):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("request deadline")
        self.sock.settimeout(left)
        chunk = self.sock.recv(65536)
        self.buf += chunk
        return bool(chunk)

    def readline(self, size=-1):
        while b"\n" not in self.buf and (size < 0 or len(self.buf) < size):
            if not self._fill():
                break
        cut = self.buf.find(b"\n") + 1 or len(self.buf)
        if size >= 0:
            cut = min(cut, size)
        out, self.buf = self.buf[:cut], self.buf[cut:]
        return out

    def read(self, n=-1):
        while (n < 0 or len(self.buf) < n) and self._fill():
            pass
        n = len(self.buf) if n < 0 else n
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def close(self):
        pass


class Limited:
    """At most MAX_CONNS connections are served at once, each within
    REQUEST_DEADLINE s. On the Unix socket the kernel names the peer
    (SO_PEERCRED): a connection of another uid is closed at accept, with no
    read and no file scan (R9-1, R9-2). The folder is 0700 too."""
    request_queue_size = 128

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.lock, self.busy = threading.Lock(), 0

    def allowed(self, request):
        if self.address_family != socket.AF_UNIX:
            return True  # TCP (opt-in): the token is the only guard
        try:
            return api.peer_uid(request) == os.getuid()
        except OSError:
            return False

    def process_request(self, request, client_address):
        with self.lock:
            ok = self.busy < MAX_CONNS and self.allowed(request)
            self.busy += ok
        if not ok:
            self.shutdown_request(request)
            return
        try:
            threading.Thread(target=self.serve_one, args=(request, client_address),
                             daemon=True).start()
        except BaseException:
            self.done()
            self.shutdown_request(request)
            raise

    def done(self):
        with self.lock:
            self.busy -= 1

    def serve_one(self, request, client_address):
        try:
            self.process_request_thread(request, client_address)
        finally:
            self.done()


class TCPServer(Limited, ThreadingHTTPServer):
    daemon_threads = True


class UnixServer(Limited, socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    # spelled out: socketserver.ThreadingUnixStreamServer is documented only
    # from Python 3.12 (D9-1); the floor is 3.9
    daemon_threads = True


def private_dir():
    """A new 0700 folder for the socket: in XDG_RUNTIME_DIR if it is this
    user's, else in /tmp."""
    base = os.environ.get("XDG_RUNTIME_DIR") or ""
    try:
        st = os.stat(base) if base else None
    except OSError:
        st = None
    if not (st and st.st_uid == os.getuid() and len(base) < 60):
        base = "/tmp"
    return tempfile.mkdtemp(prefix="gpuq-ui-", dir=base)


def make_server(port=None, path=None):
    """port (a number, 0 = any free one): TCP on 127.0.0.1 (opt-in).
    Else a Unix socket: path, or ui.sock in a new private folder."""
    ui = UI()
    if port is not None:
        srv = TCPServer(("127.0.0.1", port), None)
        srv.RequestHandlerClass = make_handler(ui, srv.server_address[1])
        return srv, ui
    path = path or os.path.join(private_dir(), "ui.sock")
    srv = UnixServer(path, make_handler(ui, None))
    os.chmod(path, 0o600)
    return srv, ui


def serve_ui(port=None, open_browser=False, tcp=False):
    """tcp: listen on 127.0.0.1:port (0 = free); else on a private Unix
    socket, and port is only the laptop's port in the printed ssh line."""
    user, host = store.my_user(), socket.getfqdn()
    tcp = tcp or open_browser  # a local browser cannot open a Unix socket
    srv, ui = make_server((port or 0) if tcp else None)
    if tcp:
        p = srv.server_address[1]
        print(f"gpuq dashboard for {user}: http://localhost:{p}/?t={ui.token}\n"
              f"It listens on TCP 127.0.0.1:{p}: other users of this machine can connect "
              f"(only the token keeps them out).\nFrom your laptop, open a tunnel first:\n"
              f"  ssh -N -L {p}:localhost:{p} {user}@{host}\n"
              f"Stop with Ctrl-C (the jobs keep running).", flush=True)
    else:
        p, sock = port or LOCAL_PORT, srv.server_address
        print(f"gpuq dashboard for {user}, on a private socket: {sock}\n"
              f"From your laptop, open a tunnel:\n"
              f"  ssh -N -L {p}:{sock} {user}@{host}\n"
              f"then open http://localhost:{p}/?t={ui.token}\n"
              f"Stop with Ctrl-C (the jobs keep running).", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(f"http://localhost:{srv.server_address[1]}/?t={ui.token}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if not tcp:
            for remove, what in ((os.unlink, sock), (os.rmdir, os.path.dirname(sock))):
                try:
                    remove(what)
                except OSError:
                    pass
