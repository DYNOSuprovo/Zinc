//! `zn serve` on the tiny model in a forked child: SIGINT mid-stream ends the stream cleanly
//! and the process exits 0 within a second or two.
const std = @import("std");
const c = @import("../sys/pc.zig").c;
const serve = @import("serve.zig");
const testdata = @import("../engine/testdata.zig");
const waitExit = @import("../sys/shutdown_test.zig").waitExit;

const setenv = @import("../sys/pc.zig").setenv;

/// Busy loops for the brief load window around SIGINT (see below; own threads, always joined).
fn spin(stop: *std.atomic.Value(bool)) void {
    var x: u64 = 0x9e3779b97f4a7c15;
    while (!stop.load(.acquire)) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        if (x == 0xdeadbeefcafe) std.debug.print("{d}", .{x});
    }
}

pub fn freePort() !u16 {
    const s = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    defer _ = c.close(s);
    var addr: c.sockaddr.in = .{ .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    if (c.bind(s, @ptrCast(&addr), @sizeOf(c.sockaddr.in)) != 0) return error.Bind;
    var len: c.socklen_t = @sizeOf(c.sockaddr.in);
    if (c.getsockname(s, @ptrCast(&addr), &len) != 0) return error.Bind;
    return std.mem.bigToNative(u16, addr.port);
}

fn connectTo(port: u16) c.fd_t {
    const s = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
    var addr: c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    if (c.connect(s, @ptrCast(&addr), @sizeOf(c.sockaddr.in)) == 0) return s;
    _ = c.close(s);
    return -1;
}

/// A connection once the child listens (it loads the model first), reads timing out at 30 s.
pub fn connectWait(port: u16) c.fd_t {
    for (0..2000) |_| {
        const s = connectTo(port);
        if (s >= 0) {
            var tv: c.timeval = .{ .sec = 30, .usec = 0 };
            _ = c.setsockopt(s, c.SOL.SOCKET, c.SO.RCVTIMEO, &tv, @sizeOf(c.timeval));
            return s;
        }
        var ts: c.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
        _ = c.nanosleep(&ts, null);
    }
    return -1;
}

/// A model dir: the tiny checkpoint with no stop token it can sample (so the reply runs
/// until stopped) and a tokenizer for it.
pub fn modelDir(io: std.Io, dir: std.Io.Dir, gpa: std.mem.Allocator) !void {
    const cfg = try std.mem.replaceOwned(u8, gpa, testdata.config, "\"eos_token_id\": 7", "\"eos_token_id\": 318");
    defer gpa.free(cfg);
    try std.testing.expect(!std.mem.eql(u8, cfg, testdata.config));
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = testdata.model });
    var t: std.Io.Writer.Allocating = .init(gpa);
    defer t.deinit();
    try t.writer.writeAll("{\"added_tokens\":[{\"id\":319,\"content\":\"<|im_start|>\",\"special\":true}],\"model\":{\"type\":\"BPE\",\"vocab\":{\"h\":0");
    for (1..319) |id| try t.writer.print(",\"\\u{x:0>4}\":{d}", .{ 0x4e00 + id, id });
    try t.writer.writeAll("},\"merges\":[]}}");
    try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = t.written() });
}

pub fn child(home: [:0]const u8, model: []const u8, port: u16, log: [:0]const u8) noreturn {
    @import("../sys/child.zig").arm(c.getppid()); // a killed test run takes its servers along
    const f = c.open(log, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true }, @as(c.mode_t, 0o644));
    if (f >= 0) _ = c.dup2(f, 1);
    if (f >= 0) _ = c.dup2(f, 2);
    _ = setenv("HOME", home, 1);
    @import("../sys/shutdown.zig").spawnWatchdog() catch c._exit(96); // a real command's watchdog (none under is_test)
    const gpa = std.heap.c_allocator;
    var threaded: std.Io.Threaded = .init(gpa, .{});
    var arena: std.heap.ArenaAllocator = .init(gpa);
    var pbuf: [8]u8 = undefined;
    const args = [_][]const u8{ "--model", model, "--port", std.fmt.bufPrint(&pbuf, "{d}", .{port}) catch c._exit(97), "--gpu", "off", "--experts", "none", "--threads", "1", "--sessions", "1", "--ctx", "65536", "--no-grammar", "--spec", "0" };
    var buf: [1024]u8 = undefined;
    var w = @import("cli_io.zig").streaming_stdout(threaded.io(), &buf);
    const code = serve.run(threaded.io(), gpa, arena.allocator(), &args, &w.interface, &w.interface) catch 98;
    w.interface.flush() catch {};
    c._exit(code);
}

test "serve: SIGINT mid-stream ends the stream cleanly and exits 0 quickly" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no fork
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try modelDir(io, tmp.dir, gpa);
    try tmp.dir.createDirPath(io, "home");
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const home = try std.fmt.allocPrintSentinel(gpa, "{s}/home", .{root}, 0);
    defer gpa.free(home);
    const port = try freePort();

    const log = try std.fmt.allocPrintSentinel(gpa, "{s}/child.log", .{root}, 0);
    defer gpa.free(log);
    var passed = false;
    const pid = c.fork();
    if (pid == 0) child(home, root, port, log);
    defer { // what the child said, when something failed
        const text = tmp.dir.readFileAlloc(io, "child.log", gpa, .limited(1 << 20)) catch "";
        defer if (text.len > 0) gpa.free(text);
        if (!passed) std.debug.print("child log:\n{s}\n", .{text});
    }
    try std.testing.expect(pid > 0);
    errdefer _ = waitExit(pid, 0);

    var s: c.fd_t = -1;
    for (0..2000) |_| { // the child loads the model
        s = connectTo(port);
        if (s >= 0) break;
        var ts: c.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
        _ = c.nanosleep(&ts, null);
    }
    try std.testing.expect(s >= 0);
    defer _ = c.close(s);
    var tv: c.timeval = .{ .sec = 10, .usec = 0 };
    _ = c.setsockopt(s, c.SOL.SOCKET, c.SO.RCVTIMEO, &tv, @sizeOf(c.timeval));
    const body = "{\"stream\":true,\"max_tokens\":60000,\"temperature\":1,\"top_p\":1,\"top_k\":0,\"seed\":1,\"messages\":[{\"role\":\"user\",\"content\":\"hhhh\"}]}";
    var req_buf: [512]u8 = undefined;
    const req = try std.fmt.bufPrint(&req_buf, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
    try std.testing.expectEqual(@as(isize, @intCast(req.len)), c.write(s, req.ptr, req.len));

    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(gpa);
    var chunk: [4096]u8 = undefined;
    // a few tokens in, then Ctrl+C
    while (std.mem.count(u8, got.items, "\"finish_reason\":null") < 3) {
        const n = c.read(s, &chunk, chunk.len);
        if (n <= 0) return error.StreamEndedEarly;
        try got.appendSlice(gpa, chunk[0..@intCast(n)]);
    }
    try std.testing.expect(std.mem.indexOf(u8, got.items, "[DONE]") == null); // really mid-stream
    // Bounded load, just for the SIGINT-to-exit window: at most nproc/2 spinners, started
    // just before the signal and stopped (joined) the moment the child exits — saturating
    // every core for the rest of the test starves other tests sharing this tier/binary.
    var stop_spin = std.atomic.Value(bool).init(false);
    const nspin = @min(32, @max(1, (std.Thread.getCpuCount() catch 8) / 2));
    var spinners: [32]std.Thread = undefined;
    var spawned: usize = 0;
    defer { // any early error return still stops the load at once
        stop_spin.store(true, .release);
        for (spinners[0..spawned]) |*t| t.join();
    }
    while (spawned < nspin) : (spawned += 1) spinners[spawned] = try std.Thread.spawn(.{}, spin, .{&stop_spin});
    const t0 = std.Io.Timestamp.now(io, .awake);
    try std.testing.expectEqual(@as(c_int, 0), c.kill(pid, .INT));
    while (true) {
        const n = c.read(s, &chunk, chunk.len);
        if (n <= 0) break;
        try got.appendSlice(gpa, chunk[0..@intCast(n)]);
    }
    const exit_code = waitExit(pid, 4000); // null past the bound; serve's own watchdog is 5 s
    const t_exit = std.Io.Timestamp.now(io, .awake);
    stop_spin.store(true, .release); // load ends here, not at test end
    for (spinners[0..spawned]) |*t| t.join();
    spawned = 0;
    try std.testing.expect(std.mem.endsWith(u8, got.items, "\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"));
    try std.testing.expect(std.mem.count(u8, got.items, "\"finish_reason\":null") < 60000);
    try std.testing.expectEqual(@as(?u8, 0), exit_code);
    const ms = @divTrunc(t0.durationTo(t_exit).nanoseconds, std.time.ns_per_ms);
    std.debug.print("serve_stop: SIGINT-to-exit {d} ms\n", .{ms});
    try std.testing.expect(ms < 2500);
    // the graceful path: the notice, and every connection ended before the frees
    const said = try tmp.dir.readFileAlloc(io, "child.log", gpa, .limited(1 << 20));
    defer gpa.free(said);
    try std.testing.expect(std.mem.indexOf(u8, said, "zn: shutting down (Ctrl+C again to force)") != null);
    try std.testing.expect(std.mem.indexOf(u8, said, "without cleanup") == null);
    try std.testing.expect(std.mem.indexOf(u8, said, "forced exit") == null);
    // no state file left half-written in the cache
    var d = try tmp.dir.openDir(io, "home", .{ .iterate = true });
    defer d.close(io);
    var walk = try d.walk(gpa);
    defer walk.deinit();
    while (try walk.next(io)) |e| try std.testing.expect(!std.mem.endsWith(u8, e.basename, ".new"));
    passed = true;
}
