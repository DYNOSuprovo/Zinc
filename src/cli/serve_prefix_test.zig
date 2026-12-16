//! `zn serve` (the tiny model in a forked child), batched and ZINC_SERIAL=1: a second
//! conversation with the same system prompt restores it from the shared prefix cache.
const std = @import("std");
const c = @import("../sys/pc.zig").c;
const st = @import("serve_stop_test.zig");
const testdata = @import("../engine/testdata.zig");
const waitExit = @import("../sys/shutdown_test.zig").waitExit;

const setenv = @import("../sys/pc.zig").setenv;

/// The tiny checkpoint; letters are one token each, <|im_start|> is 301.
fn modelDir(io: std.Io, dir: std.Io.Dir, gpa: std.mem.Allocator) !void {
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = testdata.config });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = testdata.model });
    var t: std.Io.Writer.Allocating = .init(gpa);
    defer t.deinit();
    try t.writer.writeAll("{\"added_tokens\":[{\"id\":300,\"content\":\"<|im_end|>\",\"special\":true},{\"id\":301,\"content\":\"<|im_start|>\",\"special\":true}],\"model\":{\"type\":\"BPE\",\"merges\":[],\"vocab\":{\"a\":0");
    for (1..300) |i| {
        if (i < 26) try t.writer.print(",\"{c}\":{d}", .{ @as(u8, @intCast('a' + i)), i }) else try t.writer.print(",\"t{d} \":{d}", .{ i, i });
    }
    try t.writer.writeAll("}}}");
    try dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = t.written() });
}

/// One request on a new connection; the whole reply.
fn ask(a: std.mem.Allocator, port: u16, req: []const u8) ![]u8 {
    const s = st.connectWait(port);
    if (s < 0) return error.NoServer;
    defer _ = c.close(s);
    if (c.write(s, req.ptr, req.len) != @as(isize, @intCast(req.len))) return error.WriteFailed;
    var got: std.ArrayList(u8) = .empty;
    errdefer got.deinit(a);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = c.read(s, &chunk, chunk.len);
        if (n <= 0) break;
        try got.appendSlice(a, chunk[0..@intCast(n)]);
    }
    return got.toOwnedSlice(a);
}

fn num(body: []const u8, key: []const u8) !usize {
    const at = (std.mem.indexOf(u8, body, key) orelse return error.NoField) + key.len;
    var end = at;
    while (end < body.len and std.ascii.isDigit(body[end])) end += 1;
    return std.fmt.parseInt(usize, body[at..end], 10);
}

fn chat(a: std.mem.Allocator, user: []const u8) ![]u8 {
    const sys = "abcdefghij";
    var s: [400]u8 = undefined; // 400 tokens
    for (&s, 0..) |*ch, i| ch.* = sys[i % sys.len];
    const body = try std.fmt.allocPrint(a, "{{\"max_tokens\":2,\"messages\":[{{\"role\":\"system\",\"content\":\"{s}\"}},{{\"role\":\"user\",\"content\":\"{s}\"}}]}}", .{ &s, user });
    defer a.free(body);
    return std.fmt.allocPrint(a, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
}

test "serve: a second conversation restores the shared system prompt (batched and serial)" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows: no fork
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    for ([_]bool{ false, true }) |serial| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try modelDir(io, tmp.dir, gpa);
        try tmp.dir.createDirPath(io, "home");
        var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const root = buf[0..try tmp.dir.realPath(io, &buf)];
        const home = try std.fmt.allocPrintSentinel(gpa, "{s}/home", .{root}, 0);
        defer gpa.free(home);
        const log = try std.fmt.allocPrintSentinel(gpa, "{s}/child.log", .{root}, 0);
        defer gpa.free(log);
        var passed = false;
        defer if (!passed) {
            const said = tmp.dir.readFileAlloc(io, "child.log", gpa, .limited(1 << 20)) catch "";
            defer if (said.len > 0) gpa.free(said);
            std.debug.print("child log:\n{s}\n", .{said});
        };
        const port = try st.freePort();
        const pid = c.fork();
        if (pid == 0) {
            if (serial) _ = setenv("ZINC_SERIAL", "1", 1);
            st.child(home, root, port, log);
        }
        try std.testing.expect(pid > 0);
        defer {
            _ = c.kill(pid, .INT);
            _ = waitExit(pid, 5000);
        }
        for ([_][]const u8{ "hello", "zebra" }, 0..) |user, i| {
            const req = try chat(gpa, user);
            defer gpa.free(req);
            const got = try ask(gpa, port, req);
            defer gpa.free(got);
            try std.testing.expect(std.mem.startsWith(u8, got, "HTTP/1.1 200"));
            if (i == 1) try std.testing.expect(try num(got, "\"cache_n\":") >= 400);
        }
        const health = try ask(gpa, port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        defer gpa.free(health);
        try std.testing.expect(try num(health, "\"puts\":") >= 1);
        try std.testing.expect(try num(health, "\"hits\":") >= 1);
        passed = true;
    }
}
