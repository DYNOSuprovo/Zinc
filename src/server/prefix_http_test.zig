//! The shared prefix cache over HTTP: a second conversation with the same system prompt
//! (and tools) restores it, batched or serial, on /v1/chat/completions and /v1/messages.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const testing = std.testing;
const http = @import("http.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const PrefixCache = @import("../engine/prefix_cache.zig").Cache;

/// Letters are one token each; the specials are 300 (<|im_end|>) and 301 (<|im_start|>).
fn tokenizer(alloc: std.mem.Allocator) !bpe.Tokenizer {
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(alloc);
    try j.appendSlice(alloc, "{\"added_tokens\":[{\"id\":300,\"content\":\"<|im_end|>\",\"special\":true},{\"id\":301,\"content\":\"<|im_start|>\",\"special\":true}],\"model\":{\"type\":\"BPE\",\"merges\":[],\"vocab\":{");
    for (0..300) |i| {
        if (i < 26) try j.print(alloc, "\"{c}\":{d},", .{ @as(u8, @intCast('a' + i)), i }) else try j.print(alloc, "\"t{d} \":{d},", .{ i, i });
    }
    j.items.len -= 1;
    try j.appendSlice(alloc, "}}}");
    return bpe.Tokenizer.loadHuggingFaceJson(alloc, j.items);
}

fn send(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8) ![]u8 {
    var fds: [2]libc.fd_t = undefined;
    _ = libc.socketpair(libc.AF.UNIX, libc.SOCK.STREAM, 0, &fds);
    _ = libc.write(fds[1], req.ptr, req.len);
    _ = libc.shutdown(fds[1], libc.SHUT.WR);
    const t = try std.Thread.spawn(.{}, http.testConnection, .{ testing.allocator, cfg, fds[0] });
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var buf: [512]u8 = undefined;
    while (true) {
        const n = libc.read(fds[1], &buf, buf.len);
        if (n <= 0) break;
        try out.appendSlice(alloc, buf[0..@intCast(n)]);
    }
    _ = libc.close(fds[1]);
    t.join();
    return out.toOwnedSlice(alloc);
}

fn rep(comptime s: []const u8, comptime n: usize) []const u8 {
    comptime var out: []const u8 = "";
    inline for (0..n) |_| out = out ++ s;
    return out;
}

const sys = rep("abcdefghij", 40); // 400 tokens
const tools = "[{\"name\":\"lookup\",\"description\":\"" ++ rep("klmnopqrst", 20) ++ "\",\"input_schema\":{}}]";

const Api = enum { openai, anthropic, anthropic_stream };

fn request(comptime api: Api, comptime user: []const u8) []const u8 {
    const msgs = "\"messages\":[{\"role\":\"user\",\"content\":\"" ++ user ++ "\"}]}";
    return switch (api) {
        .openai => "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n{\"max_tokens\":2,\"messages\":[{\"role\":\"system\",\"content\":\"" ++ sys ++ "\"},{\"role\":\"user\",\"content\":\"" ++ user ++ "\"}]}",
        .anthropic, .anthropic_stream => "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n\r\n{\"max_tokens\":2," ++
            (if (api == .anthropic_stream) "\"stream\":true," else "") ++
            "\"tools\":" ++ tools ++ ",\"system\":[{\"type\":\"text\",\"text\":\"" ++ sys ++ "\"}]," ++ msgs,
    };
}

/// The number after `key` in a reply.
fn field(body: []const u8, key: []const u8) !usize {
    const at = (std.mem.indexOf(u8, body, key) orelse return error.NoField) + key.len;
    var end = at;
    while (end < body.len and std.ascii.isDigit(body[end])) end += 1;
    return std.fmt.parseInt(usize, body[at..end], 10);
}

const Rig = struct {
    tok: bpe.Tokenizer,
    ckpt: engine.Checkpoint,
    model: engine.Model,

    fn init(r: *Rig, alloc: std.mem.Allocator) !void {
        r.tok = try tokenizer(alloc);
        r.ckpt = engine.Checkpoint.init(alloc);
        try r.ckpt.addSafetensors(engine.testdata.model);
        r.model = try engine.Model.init(alloc, &r.ckpt, engine.testdata.config);
    }

    fn deinit(r: *Rig) void {
        r.model.deinit();
        r.ckpt.deinit();
        r.tok.deinit();
    }
};

/// Two conversations sharing the system prompt (and tools): the second restores them.
fn check(cfg: http.ServerConfig, cache: *PrefixCache, comptime api: Api, comptime users: [2][]const u8) !void {
    const alloc = testing.allocator;
    const a = try send(alloc, cfg, request(api, users[0]));
    defer alloc.free(a);
    try testing.expect(std.mem.indexOf(u8, a, "200 OK") != null);
    try testing.expect(cache.puts >= 1);
    const hits = cache.hits;
    const b = try send(alloc, cfg, request(api, users[1]));
    defer alloc.free(b);
    try testing.expect(std.mem.indexOf(u8, b, "200 OK") != null);
    try testing.expectEqual(hits + 1, cache.hits);
    if (api == .openai) {
        try testing.expect(try field(b, "\"cache_n\":") >= sys.len);
    } else { // the tools' 200 letters too
        try testing.expect(try field(b, "\"cache_read_input_tokens\":") >= sys.len + 200);
        try testing.expect(try field(b, "\"input_tokens\":") < 50);
    }
    // its next turn (a reply other than the one generated) leaves no entry of its own
    const puts = cache.puts;
    const more = "\"},{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":\"more";
    const c = try send(alloc, cfg, request(api, users[1] ++ more));
    defer alloc.free(c);
    try testing.expect(std.mem.indexOf(u8, c, "200 OK") != null);
    try testing.expectEqual(puts, cache.puts);
}

fn checkAll(cfg: http.ServerConfig, cache: *PrefixCache) !void {
    try check(cfg, cache, .openai, .{ "hello", "zebra" });
    try check(cfg, cache, .anthropic_stream, .{ "hello", "zebra" });
    try check(cfg, cache, .anthropic, .{ "quick", "vivid" });
}

test "prefix cache over HTTP: a new conversation restores the shared system prompt (batched)" {
    const alloc = testing.allocator;
    var r: Rig = undefined;
    try r.init(alloc);
    defer r.deinit();
    for ([_]usize{ 1, 2 }) |n| {
        var slots = try Slots.init(alloc, &r.model, .{ .max_context = 4096, .turn = r.tok.special_to_id.get("<|im_start|>") }, n, std.math.maxInt(usize));
        defer slots.deinit();
        const s = try Scheduler.create(alloc, testing.io, &slots, .{ .chunk = 64 });
        defer s.destroy();
        try s.start();
        const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &r.tok, .max_tokens = 4, .default_sample = .{}, .queue_timeout_ms = 30_000 };
        try checkAll(cfg, &s.cache);
    }
}

test "prefix cache over HTTP: the same one request at a time (ZINC_SERIAL)" {
    const alloc = testing.allocator;
    var r: Rig = undefined;
    try r.init(alloc);
    defer r.deinit();
    var cache = PrefixCache.init(alloc, std.math.maxInt(usize));
    defer cache.deinit();
    var slots = try Slots.init(alloc, &r.model, .{ .max_context = 4096, .turn = r.tok.special_to_id.get("<|im_start|>"), .prefixes = &cache }, 1, std.math.maxInt(usize));
    defer slots.deinit();
    const cfg: http.ServerConfig = .{ .io = testing.io, .slots = &slots, .tokenizer = &r.tok, .max_tokens = 4, .default_sample = .{}, .queue_timeout_ms = 30_000 };
    try checkAll(cfg, &cache);
}
