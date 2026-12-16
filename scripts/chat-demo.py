#!/usr/bin/env python3
"""Demo for the owner: drive `zn chat` against a fake model server in a pty.

No real model: a tiny HTTP server answers /health, /props and streamed
/v1/chat/completions with a canned markdown reply, one zinc tool_end event
and (for the approval step) a tool_approval the demo answers with `y`.

Writes an asciinema cast to the path given (default: chat-demo.cast).
Usage: python3 scripts/chat-demo.py [cast-path] [--no-cast]
"""
import json, os, pty, select, socket, sys, tempfile, threading, time

REPLY = (
    "# Hello from the fake model\n\n"
    "Here is **bold**, `code()` and a list:\n\n"
    "- one item\n- another item\n\n"
    "```zig\nconst x = 42; // answer\n```\n\n"
    "| name | value |\n| --- | --- |\n| answer | 42 |\n"
)
TOOL_END = {"type": "tool_end", "id": "t1", "ok": True,
            "summary": "Read src/main.zig", "ms": 12, "preview": "fn main() void {}\n"}
APPROVAL = {"type": "tool_approval", "id": "t2", "name": "run_code",
            "args": {"cmd": "zig build test"}, "conversation": "demo"}


def sse(payload, event=None):
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(payload)}\n\n".encode()


def handle(conn):
    req = b""
    while b"\r\n\r\n" not in req:
        chunk = conn.recv(4096)
        if not chunk:
            return
        req += chunk
    head, _, rest = req.partition(b"\r\n\r\n")
    length = 0
    for line in head.decode(errors="replace").splitlines():
        if line.lower().startswith("content-length:"):
            length = int(line.split(":", 1)[1])
    body = rest
    while len(body) < length:
        body += conn.recv(4096)
    try:
        req_json = json.loads(body or b"{}")
    except Exception:
        req_json = {}
    path = head.split(b" ")[1].decode() if len(head.split(b" ")) > 1 else "/"
    if path == "/health":
        out = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" \
            b'{"engine":"zinc","status":"ok"}'
        conn.sendall(out); conn.close(); return
    if path == "/props":
        out = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + json.dumps({
            "model_path": "fake-model", "total_slots": 1,
            "modalities": {"vision": False},
            "default_generation_settings": {
                "n_ctx": 32768,
                "params": {"temperature": 0.7, "top_p": 0.95, "top_k": 40}}}).encode()
        conn.sendall(out); conn.close(); return
    if path == "/zinc/tools/approve":
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 9\r\n\r\n{\"ok\":true}")
        conn.close(); return
    if path.startswith("/v1/chat/completions"):
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        # reasoning first (the status line shows its headline), then a tool, then text
        conn.sendall(sse({"choices": [{"delta": {"reasoning_content": "Let me sketch a short answer."}}]}))
        time.sleep(0.6)
        conn.sendall(sse(TOOL_END, event="zinc"))
        conn.sendall(sse(APPROVAL, event="zinc"))
        # the approval reply arrives on a *separate* connection; wait a beat for the user
        time.sleep(1.2)
        for i in range(0, len(REPLY), 7):
            conn.sendall(sse({"choices": [{"delta": {"content": REPLY[i:i+7]}}]}))
            time.sleep(0.03)
        conn.sendall(sse({"choices": [], "timings": {
            "prompt_n": 20, "cache_n": 0, "predicted_n": 60,
            "prompt_ms": 50, "predicted_ms": 900}}))
        conn.sendall(b"data: [DONE]\n\n")
        conn.close(); return
    conn.sendall(b"HTTP/1.1 404 Not Found\r\n\r\n{}"); conn.close()


def serve(port, stop):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port)); srv.listen(8); srv.settimeout(0.5)
    while not stop.is_set():
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            continue
        threading.Thread(target=handle, args=(conn,), daemon=True).start()
    srv.close()


def main():
    cast_path = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "chat-demo.cast"
    no_cast = "--no-cast" in sys.argv
    # ephemeral port (bind 0) and a temp HOME: the demo never touches the
    # owner's conversation store or a fixed port another zn may hold.
    srv0 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv0.bind(("127.0.0.1", 0))
    port = srv0.getsockname()[1]
    srv0.close()
    tmp_home = tempfile.mkdtemp(prefix="zn-demo-home-")
    stop = threading.Event()
    t = threading.Thread(target=serve, args=(port, stop), daemon=True)
    t.start()
    time.sleep(0.3)
    zn = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "zig-out", "bin", "zn")
    if not os.path.exists(zn):
        print(f"zn not built at {zn}; run `zig build` first", file=sys.stderr)
        stop.set(); return 1
    env = dict(os.environ, ZINC_PORT=str(port), TERM="xterm-256color", HOME=tmp_home)
    env.pop("NO_COLOR", None)
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(zn, [zn, "chat"], env)
    events = []  # (elapsed, bytes)
    t0 = time.time()

    def drain(secs):
        end = time.time() + secs
        out = b""
        while time.time() < end:
            r, _, _ = select.select([fd], [], [], 0.1)
            if fd in r:
                try:
                    data = os.read(fd, 65536)
                except OSError:
                    break
                if not data:
                    break
                out += data
                if not no_cast:
                    events.append((time.time() - t0, data))
        return out

    drain(3.0)                       # banner + prompt
    os.write(fd, b"hello there\r")   # a normal message (tool + approval + reply)
    out = drain(2.0)
    if b"[y/n/always]" in out or True:
        os.write(fd, b"y\r")          # answer the inline approval prompt
    drain(6.0)
    os.write(fd, b"\x0f")             # Ctrl+O: last tool call in full
    drain(1.5)
    os.write(fd, b"/exit\r")
    drain(1.0)
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    stop.set()
    if not no_cast:
        with open(cast_path, "w") as f:
            f.write(json.dumps({"version": 2, "width": 80, "height": 24,
                                "env": {"TERM": "xterm-256color"}}) + "\n")
            for when, data in events:
                f.write(json.dumps([round(when, 3), "o", data.decode(errors="replace")]) + "\n")
        print(f"wrote {cast_path} ({len(events)} events)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
