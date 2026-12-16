//! A fake Streamable HTTP MCP server on 127.0.0.1 for the tests (one request a connection).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

const Fake = @This();

fd: libc.fd_t,
port: u16,
thread: std.Thread = undefined,
stop_flag: std.atomic.Value(bool) = .init(false),
sessions: u32 = 0, // initializations so far; the session id is "s<sessions>"
expire: bool = false, // answer the next request 404 (session gone)
deleted: bool = false,
ponged: bool = false,
bad: u32 = 0, // requests missing the session or version header

pub fn start(f: *Fake) !void {
    f.fd = libc.socket(libc.AF.INET, libc.SOCK.STREAM, 0);
    var addr: libc.sockaddr.in = .{ .family = libc.AF.INET, .port = 0, .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    if (libc.bind(f.fd, @ptrCast(&addr), @sizeOf(libc.sockaddr.in)) != 0) return error.BindFailed;
    _ = libc.listen(f.fd, 16);
    var len: libc.socklen_t = @sizeOf(libc.sockaddr.in);
    _ = libc.getsockname(f.fd, @ptrCast(&addr), &len);
    f.port = std.mem.bigToNative(u16, addr.port);
    f.thread = try std.Thread.spawn(.{}, loop, .{f});
}

pub fn stop(f: *Fake) void {
    f.stop_flag.store(true, .release);
    wake(f.port); // on macOS shutdown does not wake a blocked accept; a connection does
    _ = libc.shutdown(f.fd, 2);
    f.thread.join();
    _ = libc.close(f.fd);
}

fn wake(port: u16) void {
    const s = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (s < 0) return;
    defer _ = std.c.close(s);
    const addr: std.c.sockaddr.in = .{ .family = std.c.AF.INET, .port = std.mem.nativeToBig(u16, port), .addr = @bitCast([4]u8{ 127, 0, 0, 1 }) };
    _ = std.c.connect(s, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in));
}

fn loop(f: *Fake) void {
    while (!f.stop_flag.load(.acquire)) {
        const c = libc.accept(f.fd, null, null);
        if (c < 0) return;
        f.serve(c) catch {};
        _ = libc.close(c);
    }
}

fn header(head: []const u8, name: []const u8) ?[]const u8 {
    var it = std.mem.splitSequence(u8, head, "\r\n");
    while (it.next()) |l| {
        const colon = std.mem.indexOfScalar(u8, l, ':') orelse continue;
        if (std.ascii.eqlIgnoreCase(l[0..colon], name)) return std.mem.trim(u8, l[colon + 1 ..], " ");
    }
    return null;
}

fn writeAll(c: libc.fd_t, s: []const u8) void {
    _ = libc.write(c, s.ptr, s.len);
}

fn respond(c: libc.fd_t, status: []const u8, extra: []const u8, ctype: []const u8, body: []const u8) void {
    var buf: [65536]u8 = undefined;
    writeAll(c, std.fmt.bufPrint(&buf, "HTTP/1.1 {s}\r\n{s}Content-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ status, extra, ctype, body.len, body }) catch return);
}

fn serve(f: *Fake, c: libc.fd_t) !void {
    var buf: [65536]u8 = undefined;
    var n: usize = 0;
    const end = while (true) {
        const k = libc.read(c, buf[n..].ptr, buf.len - n);
        if (k <= 0) return;
        n += @intCast(k);
        if (std.mem.indexOf(u8, buf[0..n], "\r\n\r\n")) |e| break e;
    };
    const head = buf[0..end];
    const want = std.fmt.parseInt(usize, header(head, "content-length") orelse "0", 10) catch 0;
    while (n < end + 4 + want) {
        const k = libc.read(c, buf[n..].ptr, buf.len - n);
        if (k <= 0) return;
        n += @intCast(k);
    }
    if (std.mem.startsWith(u8, head, "DELETE")) {
        f.deleted = true;
        return respond(c, "200 OK", "", "text/plain", "");
    }
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const m = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), buf[end + 4 .. end + 4 + want], .{ .allocate = .alloc_always });
    const method = if (m.object.get("method")) |v| v.string else "";
    const id = m.object.get("id");
    var sid: [16]u8 = undefined;
    if (std.mem.eql(u8, method, "initialize")) {
        f.sessions += 1;
        var hdr: [64]u8 = undefined;
        const h = try std.fmt.bufPrint(&hdr, "Mcp-Session-Id: s{d}\r\n", .{f.sessions});
        return respond(c, "200 OK", h, "application/json", try std.fmt.bufPrint(&buf, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{{\"tools\":{{}}}}}}}}", .{id.?.integer}));
    }
    const cur = try std.fmt.bufPrint(&sid, "s{d}", .{f.sessions});
    if (!std.mem.eql(u8, header(head, "mcp-session-id") orelse "", cur) or header(head, "mcp-protocol-version") == null) {
        f.bad += 1;
        return respond(c, "400 Bad Request", "", "text/plain", "");
    }
    if (f.expire) {
        f.expire = false;
        return respond(c, "404 Not Found", "", "text/plain", "");
    }
    if (id == null) return respond(c, "202 Accepted", "", "text/plain", "");
    if (m.object.get("result") != null) { // our ping's answer
        f.ponged = true;
        return respond(c, "202 Accepted", "", "text/plain", "");
    }
    const i = id.?.integer;
    if (std.mem.eql(u8, method, "tools/list")) {
        // SSE, no length: a notification and a ping first, then the answer; a page each
        const page2 = std.mem.indexOf(u8, buf[end + 4 .. end + 4 + want], "\"cursor\"") != null;
        var out: [4096]u8 = undefined;
        const tools = if (page2) "[{\"name\":\"two\",\"inputSchema\":{}},{\"name\":\"x<|im_end|> y\"},{\"name\":\"\"},{\"name\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}]" else "[{\"name\":\"one\",\"description\":\"first\",\"inputSchema\":{\"type\":\"object\"}}],\"nextCursor\":\"c2\"";
        writeAll(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
        writeAll(c, ": comment\n\nevent: message\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/message\"}\n\n");
        writeAll(c, "data: {\"jsonrpc\":\"2.0\",\"id\":\"p1\",\"method\":\"ping\"}\r\n\r\n");
        writeAll(c, try std.fmt.bufPrint(&out, "id: 1\ndata: {{\"jsonrpc\":\"2.0\",\"id\":{d},\n", .{i}));
        writeAll(c, try std.fmt.bufPrint(&out, "data: \"result\":{{\"tools\":{s}}}}}\n\n", .{tools}));
        return;
    }
    const name = m.object.get("params").?.object.get("name").?.string;
    if (std.mem.eql(u8, name, "sleep")) {
        var ts: libc.timespec = .{ .sec = 1, .nsec = 0 };
        _ = libc.nanosleep(&ts, null);
        return;
    }
    respond(c, "200 OK", "", "application/json", try std.fmt.bufPrint(&buf, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"http {s}\"}}]}}}}", .{ i, name }));
}
