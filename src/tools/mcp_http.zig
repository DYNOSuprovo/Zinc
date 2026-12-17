//! MCP Streamable HTTP transport: POST JSON-RPC, reply as JSON or SSE, Mcp-Session-Id.
//! Timeouts: a watchdog thread shuts the socket down (std.Io sockets have no read timeout).
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const rpc = @import("mcp_rpc.zig");

const Http = @This();
const max_body = 64 << 20;

a: std.mem.Allocator,
io: std.Io,
url: []const u8,
headers: []const rpc.KV,
client: std.http.Client,
session: ?[]u8 = null,
version: ?[]const u8 = null, // sent as MCP-Protocol-Version once negotiated

pub fn init(a: std.mem.Allocator, io: std.Io, url: []const u8, headers: []const rpc.KV) !Http {
    _ = try std.Uri.parse(url);
    return .{ .a = a, .io = io, .url = url, .headers = headers, .client = .{ .allocator = a, .io = io } };
}

const Dog = struct {
    fd: libc.fd_t,
    deadline: i64,
    io: std.Io,
    done: std.atomic.Value(bool) = .init(false),
    fired: std.atomic.Value(bool) = .init(false),

    fn run(d: *Dog) void {
        while (!d.done.load(.acquire)) {
            if (rpc.now(d.io) >= d.deadline) {
                d.fired.store(true, .release);
                _ = libc.shutdown(d.fd, 2);
                return;
            }
            var ts: libc.timespec = .{ .sec = 0, .nsec = 10 * std.time.ns_per_ms };
            _ = libc.nanosleep(&ts, null);
        }
    }
};

fn tick(io: std.Io, ms: i64) anyerror!void {
    try io.sleep(.fromMilliseconds(ms), .awake);
}

const Opened = union(enum) { req: std.http.Client.RequestError!std.http.Client.Request, tick: anyerror!void };

fn openOnce(c: *std.http.Client, method: std.http.Method, uri: std.Uri, o: std.http.Client.RequestOptions) std.http.Client.RequestError!std.http.Client.Request {
    return c.request(method, uri, o);
}

/// `client.request` (DNS, connect, TLS handshake: std gives none of them a deadline) raced
/// against a timer; the loser is cancelled and a request that still finished is closed.
fn open(h: *Http, method: std.http.Method, o: std.http.Client.RequestOptions, deadline: i64) !std.http.Client.Request {
    const uri = try std.Uri.parse(h.url);
    const left = deadline - rpc.now(h.io);
    if (left <= 0) return error.Timeout;
    var buf: [2]Opened = undefined;
    var sel = std.Io.Select(Opened).init(h.io, &buf);
    try sel.concurrent(.req, openOnce, .{ &h.client, method, uri, o });
    sel.concurrent(.tick, tick, .{ h.io, left }) catch |e| {
        drain(&sel);
        return e;
    };
    const first = sel.await() catch |e| {
        drain(&sel);
        return e;
    };
    switch (first) {
        .req => |r| {
            drain(&sel);
            return r;
        },
        .tick => {
            drain(&sel);
            return error.Timeout;
        },
    }
}

fn drain(sel: *std.Io.Select(Opened)) void {
    while (sel.cancel()) |o| switch (o) {
        .req => |r| if (r) |q| {
            var req = q;
            req.deinit();
        } else |_| {},
        .tick => {},
    };
}

pub fn request(h: *Http, msg: []const u8, id: u64, deadline: i64) ![]u8 {
    return (try h.post(.POST, msg, id, deadline)) orelse error.NoResponse;
}

pub fn notify(h: *Http, msg: []const u8, deadline: i64) !void {
    if (try h.post(.POST, msg, null, deadline)) |r| h.a.free(r);
}

/// One request; with `want`, the matching response (owned) from a JSON or SSE body.
fn post(h: *Http, method: std.http.Method, msg: []const u8, want: ?u64, deadline: i64) !?[]u8 {
    var hdrs: std.ArrayList(std.http.Header) = .empty;
    defer hdrs.deinit(h.a);
    try hdrs.append(h.a, .{ .name = "Accept", .value = "application/json, text/event-stream" });
    if (h.session) |s| try hdrs.append(h.a, .{ .name = "Mcp-Session-Id", .value = s });
    if (h.version) |v| try hdrs.append(h.a, .{ .name = "MCP-Protocol-Version", .value = v });
    for (h.headers) |kv| try hdrs.append(h.a, .{ .name = kv.name, .value = kv.value });
    var req = try h.open(method, .{
        .keep_alive = false,
        .redirect_behavior = .unhandled,
        .headers = .{ .accept_encoding = .omit, .content_type = .{ .override = "application/json" } },
        .extra_headers = hdrs.items,
    }, deadline);
    defer req.deinit();
    var dog: Dog = .{ .fd = @import("../sys/pc.zig").fdOf(req.connection.?.stream_reader.stream.socket.handle), .deadline = deadline, .io = h.io };
    const th = try std.Thread.spawn(.{}, Dog.run, .{&dog});
    defer {
        dog.done.store(true, .release);
        th.join();
    }
    return h.exchange(&req, msg, want) catch |e| if (dog.fired.load(.acquire)) error.Timeout else e;
}

fn exchange(h: *Http, req: *std.http.Client.Request, msg: []const u8, want: ?u64) !?[]u8 {
    const body = try h.a.dupe(u8, msg);
    defer h.a.free(body);
    if (req.method == .DELETE) try req.sendBodiless() else try req.sendBodyComplete(body);
    var redirect: [2048]u8 = undefined;
    var resp = try req.receiveHead(&redirect);
    const st = @backingInt(resp.head.status);
    if (st == 404 and h.session != null) return error.SessionExpired;
    if (st < 200 or st > 299) return error.HttpStatus;
    var it = resp.head.iterateHeaders();
    while (it.next()) |hd| if (std.ascii.eqlIgnoreCase(hd.name, "mcp-session-id")) {
        const n = try h.a.dupe(u8, hd.value);
        if (h.session) |s| h.a.free(s);
        h.session = n;
    };
    const sse = if (resp.head.content_type) |ct| std.ascii.startsWithIgnoreCase(ct, "text/event-stream") else false;
    if (st == 202 or st == 204 or want == null) return null;
    var tbuf: [16384]u8 = undefined;
    const r = resp.reader(&tbuf);
    if (!sse) {
        const all = try r.allocRemaining(h.a, .limited(max_body));
        errdefer h.a.free(all);
        if (try h.take(all, want.?)) return all;
        h.a.free(all);
        return error.NoResponse;
    }
    // SSE: "data:" lines up to a blank line make one message; other messages may come first.
    var line: std.ArrayList(u8) = .empty;
    defer line.deinit(h.a);
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(h.a);
    var chunk: [16384]u8 = undefined;
    while (true) {
        var vec = [1][]u8{&chunk};
        const n = r.readVec(&vec) catch |e| switch (e) {
            error.EndOfStream => return error.NoResponse,
            else => return e,
        };
        for (chunk[0..n]) |c| {
            if (c != '\n') {
                if (line.items.len + data.items.len > max_body) return error.MessageTooLarge;
                try line.append(h.a, c);
                continue;
            }
            const l = std.mem.trimEnd(u8, line.items, "\r");
            if (l.len == 0 and data.items.len > 0) {
                if (try h.take(data.items, want.?)) return try data.toOwnedSlice(h.a);
                data.clearRetainingCapacity();
            } else if (std.mem.startsWith(u8, l, "data:")) {
                if (data.items.len > 0) try data.append(h.a, '\n');
                try data.appendSlice(h.a, std.mem.trimStart(u8, l[5..], " "));
            }
            line.clearRetainingCapacity();
        }
    }
}

/// True for the response we wait for; server requests get their reply POSTed back.
fn take(h: *Http, msg: []const u8, want: u64) !bool {
    switch (try rpc.handle(h.a, msg, want)) {
        .ours => return true,
        .reply => |r| {
            defer h.a.free(r);
            h.answer(r);
        },
        .skip => {},
    }
    return false;
}

fn answer(h: *Http, msg: []const u8) void {
    if (h.post(.POST, msg, null, rpc.now(h.io) + 5000)) |r| {
        if (r) |b| h.a.free(b);
    } else |_| {}
}

/// Ends the session (DELETE, best effort) and frees everything.
pub fn deinit(h: *Http) void {
    if (h.session != null) _ = h.post(.DELETE, "", null, rpc.now(h.io) + 2000) catch {};
    if (h.session) |s| h.a.free(s);
    h.client.deinit();
}
