//! One line per generating request on stderr: time, route, client, prompt tokens (cached),
//! generated tokens, tok/s prefill and decode, tools called, finish reason.
//! http.zig brackets a request (begin/end); the timing sites call timings() and tool().
const std = @import("std");
const ui = @import("../sys/ui.zig");

const Req = struct {
    route: [24]u8 = undefined,
    route_len: usize = 0,
    client: [16]u8 = undefined,
    client_len: usize = 0,
    prompt: usize = 0,
    cached: usize = 0,
    prefill_ms: f64 = 0,
    gen: usize = 0,
    decode_ms: f64 = 0,
    tools: usize = 0,
    timed: bool = false,
    src: ?Source = null, // where the cached prefix came from (the first generation's)
    src_set: bool = false,
    // the tool round (decode / execute / prefill / next-token, ms); 0 = not measured
    rd_decode: f64 = 0,
    rd_execute: f64 = 0,
    rd_prefill: f64 = 0,
    rd_next: f64 = 0,
};

const Source = @import("../engine/prefix_cache.zig").Source;

/// Where the request's cached prompt prefix came from (slot, shared, disk).
pub fn source(src: ?Source) void {
    if (cur.src_set) return; // cached_n is the first generation's
    cur.src_set = true;
    cur.src = src;
}

threadlocal var cur: Req = .{};

/// The request line's route and the User-Agent's product ("curl", "OpenAI").
pub fn begin(req: []const u8) void {
    cur = .{};
    const line = req[0 .. std.mem.indexOf(u8, req, "\r\n") orelse req.len];
    var it = std.mem.tokenizeScalar(u8, line, ' ');
    _ = it.next();
    set(&cur.route, &cur.route_len, shortRoute(it.next() orelse ""));
    const ua = header(req, "user-agent") orelse "";
    const product = ua[0 .. std.mem.indexOfAny(u8, ua, "/ (") orelse ua.len];
    set(&cur.client, &cur.client_len, if (product.len == 0) "-" else product);
}

fn set(buf: []u8, len: *usize, s: []const u8) void {
    len.* = @min(s.len, buf.len);
    @memcpy(buf[0..len.*], s[0..len.*]);
    for (buf[0..len.*]) |*c| if (c.* < 0x20 or c.* > 0x7e) {
        c.* = '?'; // a client's bytes must not reach the terminal as escapes or forged lines
    };
}

fn header(req: []const u8, name: []const u8) ?[]const u8 {
    const head = req[0 .. std.mem.indexOf(u8, req, "\r\n\r\n") orelse req.len];
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    _ = lines.next();
    while (lines.next()) |l| {
        const c = std.mem.indexOfScalar(u8, l, ':') orelse continue;
        if (std.ascii.eqlIgnoreCase(l[0..c], name)) return std.mem.trim(u8, l[c + 1 ..], " ");
    }
    return null;
}

/// "/v1/chat/completions" -> "chat"; conversation turns -> "turn"; else the path's tail.
pub fn shortRoute(path: []const u8) []const u8 {
    const p = path[0 .. std.mem.indexOfScalar(u8, path, '?') orelse path.len];
    if (std.mem.eql(u8, p, "/v1/chat/completions") or std.mem.eql(u8, p, "/chat/completions")) return "chat";
    if (std.mem.eql(u8, p, "/v1/messages")) return "messages";
    if (std.mem.eql(u8, p, "/v1/responses")) return "responses";
    if (std.mem.startsWith(u8, p, "/zinc/conversations")) return "turn";
    return if (std.mem.lastIndexOfScalar(u8, p, '/')) |i| p[i + 1 ..] else p;
}

/// The reply's figures (what stats.record gets).
pub fn timings(prompt: usize, cached: usize, prefill_ms: f64, gen: usize, decode_ms: f64) void {
    cur.prompt = prompt + cached;
    cur.cached = cached;
    cur.prefill_ms = prefill_ms;
    cur.gen = gen;
    cur.decode_ms = decode_ms;
    cur.timed = true;
}

/// One tool call in the reply.
pub fn tool() void {
    cur.tools += 1;
}

/// The tool round's phases (ms, summed over the round); all zero: no round ran.
pub fn round(decode_ms: f64, execute_ms: f64, prefill_ms: f64, next_token_ms: f64) void {
    cur.rd_decode = decode_ms;
    cur.rd_execute = execute_ms;
    cur.rd_prefill = prefill_ms;
    cur.rd_next = next_token_ms;
}

pub fn end(truncated: bool) void {
    if (!cur.timed or @import("builtin").is_test) return;
    var buf: [384]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    const style = ui.Style.detect(2);
    format(&w, style, wallClock(), cur, if (cur.tools > 0) "tool_calls" else if (truncated) "length" else "stop") catch return;
    ui.writeErr(w.buffered());
    cur = .{};
}

const Tm = @import("../sys/pc.zig").Tm;
extern "c" fn time(t: ?*i64) i64;
const localtime_r = @import("../sys/pc.zig").localtime_r;

fn wallClock() [3]u8 {
    const t = time(null);
    var tm: Tm = undefined;
    if (localtime_r(&t, &tm) == null) return .{ 0, 0, 0 };
    return .{ @intCast(tm.hour), @intCast(tm.min), @intCast(tm.sec) };
}

fn rate(n: usize, ms: f64) f64 {
    return if (n == 0 or ms <= 0) 0 else @as(f64, @floatFromInt(n)) * 1000 / ms;
}

fn format(w: *std.Io.Writer, style: ui.Style, hms: [3]u8, r: Req, finish: []const u8) !void {
    var a: [16]u8 = undefined;
    var b: [16]u8 = undefined;
    try style.on(w, ui.dim);
    try w.print("{d:0>2}:{d:0>2}:{d:0>2}", .{ hms[0], hms[1], hms[2] });
    try style.off(w);
    try w.print("  {s: <9} {s: <10} in {s: >5} ({s: >5} cached)  out {d: >5}  prefill {d: >6.0} tok/s  decode {d: >6.1} tok/s", .{
        r.route[0..r.route_len],  r.client[0..r.client_len],
        ui.count(&a, r.prompt),   ui.count(&b, r.cached),
        r.gen,                    rate(r.prompt - r.cached, r.prefill_ms),
        rate(r.gen, r.decode_ms),
    });
    if (r.tools > 0) try w.print("  {d} tool{s}", .{ r.tools, if (r.tools == 1) "" else "s" });
    if (r.rd_decode + r.rd_execute + r.rd_prefill + r.rd_next > 0)
        try w.print("  round dec {d:.1} exec {d:.1} pre {d:.1} next {d:.1}ms", .{ r.rd_decode, r.rd_execute, r.rd_prefill, r.rd_next });
    if (r.cached > 0) if (r.src) |x| try w.print("  from {s}", .{@tagName(x)});
    try w.print("  {s}\n", .{finish});
}

test "a request line, aligned, plain" {
    begin("POST /v1/chat/completions HTTP/1.1\r\nUser-Agent: curl/8.5\r\n\r\n{}");
    timings(1200, 1100, 250, 142, 3447);
    tool();
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try format(&w, .{}, .{ 14, 2, 7 }, cur, "stop");
    try std.testing.expectEqualStrings("14:02:07  chat      curl       in  2.2K ( 1.1K cached)  out   142  prefill   4800 tok/s  decode   41.2 tok/s  1 tool  stop\n", w.buffered());
    round(1.5, 12.25, 0.5, 3);
    var buf2: [384]u8 = undefined;
    var w2: std.Io.Writer = .fixed(&buf2);
    try format(&w2, .{}, .{ 14, 2, 7 }, cur, "stop");
    try std.testing.expect(std.mem.indexOf(u8, w2.buffered(), "round dec 1.5 exec 12.3 pre 0.5 next 3.0ms") != null);
}

test "client bytes are plain, the first generation's source stays" {
    begin("POST /v1/chat/completions HTTP/1.1\r\nUser-Agent: \x1b]0;x\x07cu\nrl/8\r\n\r\n{}");
    try std.testing.expectEqualStrings("?]0;x?cu?rl", cur.client[0..cur.client_len]);
    source(.slot);
    source(null);
    try std.testing.expect(cur.src.? == .slot);
}

test "routes get short names" {
    try std.testing.expectEqualStrings("", shortRoute(""));
    try std.testing.expectEqualStrings("messages", shortRoute("/v1/messages?x=1"));
    try std.testing.expectEqualStrings("turn", shortRoute("/zinc/conversations/c1/turn"));
}

// ZINC_UI_DEMO=1: request lines for the real model's speeds (stderr, between markers).
test "demo: request lines" {
    if (std.c.getenv("ZINC_UI_DEMO") == null) return;
    const rows = [_]struct { route: []const u8, client: []const u8, p: usize, c: usize, pre: f64, g: usize, dec: f64, tools: usize, fin: []const u8, t: [3]u8 }{
        .{ .route = "chat", .client = "curl", .p = 38, .c = 0, .pre = 590, .g = 142, .dec = 5330, .tools = 0, .fin = "stop", .t = .{ 14, 2, 7 } },
        .{ .route = "messages", .client = "claude-cli", .p = 600, .c = 17900, .pre = 9100, .g = 311, .dec = 11200, .tools = 2, .fin = "tool_calls", .t = .{ 14, 2, 41 } },
        .{ .route = "turn", .client = "Mozilla", .p = 400, .c = 380, .pre = 6100, .g = 2048, .dec = 79000, .tools = 0, .fin = "length", .t = .{ 14, 5, 3 } },
    };
    for ([_]ui.Style{ .{}, .{ .color = true, .uni = true } }, [_][]const u8{ "AFTER", "AFTER-ANSI" }) |style, tag| {
        var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer aw.deinit();
        for (rows) |r| {
            var q: Req = .{ .prompt = r.p + r.c, .cached = r.c, .prefill_ms = r.pre, .gen = r.g, .decode_ms = r.dec, .tools = r.tools, .timed = true };
            set(&q.route, &q.route_len, r.route);
            set(&q.client, &q.client_len, r.client);
            format(&aw.writer, style, r.t, q, r.fin) catch {};
        }
        ui.demo(tag, aw.written());
    }
}
