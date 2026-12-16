//! Real-harness request fixtures (src/server/testdata/harness/fixtures.json + *.prompt.txt):
//! replayed through the real HTTP request path on the tiny model, they assert nothing a
//! harness sent is dropped, reordered or repeated — the bug class that shipped silently
//! (docs/29 §Capture). Each fixture's request is sent as a real HTTP request; the rendered
//! prompt is captured (ZINC_CAPTURE_DIR path) and checked four ways: the golden prompt, the
//! fixture's expect_texts (each exactly once, in order), absent strings, and the thinking
//! effort/budget the request asks for. Assistant history byte-identity is the golden match.
//! The golden is the capture read back from disk, never a re-encode: the test cfg sets
//! stable_effort/ascii_only so a capture that re-encoded with default opts would differ.
const std = @import("std");
const testing = std.testing;
const http = @import("http.zig");
const engine = @import("../engine/model.zig");
const chat = @import("../tok/chat.zig");
const fixture = @import("../tok/grammar_fixture.zig");
const think_level = @import("../tok/think_level.zig");
const think_req = @import("think_req.zig");
const Value = std.json.Value;

const fixtures_json = @embedFile("testdata/harness/fixtures.json");

const Fixture = struct {
    name: []const u8,
    route: []const u8,
    api: chat.Api,
    request: []const u8,
    golden: []const u8,
    expect_texts: []const []const u8,
    expect_order: []const []const u8,
    expect_absent: []const []const u8,
    expect_effort: ?[]const u8,
    expect_think_tokens: ?usize,
};

fn strs(a: std.mem.Allocator, v: ?Value) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    const arr = v orelse return &.{};
    if (arr != .array) return &.{};
    for (arr.array.items) |x| if (x == .string) try out.append(a, x.string);
    return out.items;
}

fn goldenFor(name: []const u8) []const u8 {
    if (std.mem.eql(u8, name, "pi-codemode")) return @embedFile("testdata/harness/pi-codemode.prompt.txt");
    if (std.mem.eql(u8, name, "pi-tool-result-parts")) return @embedFile("testdata/harness/pi-tool-result-parts.prompt.txt");
    if (std.mem.eql(u8, name, "claude-code")) return @embedFile("testdata/harness/claude-code.prompt.txt");
    if (std.mem.eql(u8, name, "codex")) return @embedFile("testdata/harness/codex.prompt.txt");
    if (std.mem.eql(u8, name, "opencode")) return @embedFile("testdata/harness/opencode.prompt.txt");
    unreachable;
}

fn fixtures(a: std.mem.Allocator) ![]const Fixture {
    const cases = (try std.json.parseFromSliceLeaky(Value, a, fixtures_json, .{})).array.items;
    var out: std.ArrayList(Fixture) = .empty;
    for (cases) |cv| {
        const c = cv.object;
        const nm = c.get("name").?.string;
        try out.append(a, .{
            .name = nm,
            .route = c.get("route").?.string,
            .api = std.meta.stringToEnum(chat.Api, c.get("api").?.string).?,
            .request = c.get("request").?.string,
            .golden = goldenFor(nm),
            .expect_texts = try strs(a, c.get("expect_texts")),
            .expect_order = try strs(a, c.get("expect_order")),
            .expect_absent = try strs(a, c.get("expect_absent")),
            .expect_effort = if (c.get("expect_effort")) |e| if (e == .string) e.string else null else null,
            .expect_think_tokens = if (c.get("expect_think_tokens")) |e| if (e == .integer) @intCast(e.integer) else null else null,
        });
    }
    return out.items;
}

fn count(s: []const u8, needle: []const u8) usize {
    if (needle.len == 0) return 0;
    var n: usize = 0;
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, s, i, needle)) |p| {
        n += 1;
        i = p + needle.len;
    }
    return n;
}

fn expectInOrder(haystack: []const u8, needles: []const []const u8) !void {
    var at: usize = 0;
    for (needles) |n| {
        const p = std.mem.indexOfPos(u8, haystack, at, n) orelse {
            std.debug.print("missing or out of order after byte {d}: {s}\n", .{ at, n });
            return error.MissingOrOutOfOrder;
        };
        at = p + n.len;
    }
}

fn check(f: Fixture, rendered: []const u8) !void {
    errdefer std.debug.print("harness fixture {s}\n", .{f.name});
    const placeholder = std.mem.startsWith(u8, f.golden, "PLACEHOLDER");
    if (!placeholder and !std.mem.eql(u8, f.golden, rendered)) {
        var d: usize = 0;
        while (d < @min(f.golden.len, rendered.len) and f.golden[d] == rendered[d]) d += 1;
        std.debug.print("golden len {d} rendered len {d} first diff {d}: golden {x} rendered {x}\n", .{ f.golden.len, rendered.len, d, if (d < f.golden.len) f.golden[d] else 0, if (d < rendered.len) rendered[d] else 0 });
        std.debug.print("===GOLDEN {s} BEGIN===\n{s}\n===GOLDEN {s} END===\n", .{ f.name, rendered, f.name });
        return error.GoldenMismatch;
    }
    for (f.expect_texts) |t| try testing.expectEqual(@as(usize, 1), count(rendered, t));
    try expectInOrder(rendered, f.expect_order);
    for (f.expect_absent) |t| try testing.expectEqual(@as(usize, 0), count(rendered, t));
}

fn checkGolden(f: Fixture, rendered: []const u8) !void {
    if (std.mem.startsWith(u8, f.golden, "PLACEHOLDER")) return;
    try testing.expectEqualStrings(f.golden, rendered);
}

test "harness fixtures replay through the real request path (tiny model)" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    var tok = try fixture.tokenizer(aa);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(aa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(aa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var session = try engine.Session.init(aa, &model, null);
    defer session.deinit();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cap_dir = try std.fmt.allocPrint(aa, ".zig-cache/tmp/{s}/cap", .{tmp.sub_path});

    const cfg: http.ServerConfig = .{
        .io = testing.io,
        .loaded_model = &session,
        .tokenizer = &tok,
        .max_tokens = 1,
        .capture_dir = cap_dir,
        // serve's chat opts (serve.zig): a re-encode with .{} would change the effort line
        .chat = .{ .stable_effort = true, .ascii_only = false },
    };

    const list = try fixtures(aa);
    try testing.expectEqual(@as(usize, 5), list.len);

    for (list, 0..) |f, i| {
        const req = try std.fmt.allocPrint(aa, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAuthorization: Bearer harness-test-key\r\n\r\n{s}", .{ f.route, f.request.len, f.request });
        const resp = try http.handleRequest(aa, cfg, req);
        defer aa.free(resp.body);
        try testing.expectEqualStrings("200 OK", resp.status);

        // the capture pair this request produced (ZINC_CAPTURE_DIR semantics, indexed by arrival)
        const body_path = try std.fmt.allocPrint(aa, "{s}/{d:0>4}.request.json", .{ cap_dir, i });
        const prompt_path = try std.fmt.allocPrint(aa, "{s}/{d:0>4}.prompt.txt", .{ cap_dir, i });
        const captured_req = try std.Io.Dir.cwd().readFileAlloc(testing.io, body_path, aa, .unlimited);
        const rendered = try std.Io.Dir.cwd().readFileAlloc(testing.io, prompt_path, aa, .unlimited);
        try testing.expect(std.mem.indexOf(u8, captured_req, "harness-test-key") == null);
        try testing.expect(std.mem.indexOf(u8, captured_req, "\"messages\"") != null or std.mem.indexOf(u8, captured_req, "\"input\"") != null);

        try check(f, rendered);

        // thinking: the prompt's effort line, and the budget a request asks for.
        // The golden is compared with the capture only (above); here we only read the
        // effort back out of a fresh encode to decide the expected line, never to
        // re-derive the prompt (that was the circular comparison this guards against).
        const root = (try std.json.parseFromSliceLeaky(Value, aa, f.request, .{})).object;
        const p = try chat.encode(aa, f.api, f.request, .{});
        if (f.expect_effort) |e| {
            const want: []const u8 = switch (std.meta.stringToEnum(chat.Effort, e).?) {
                .xhigh => "Reasoning effort is set to xhigh.",
                .high => "Reasoning effort is set to high.",
                .low => "Reasoning effort is set to low.",
                .off => "Reasoning effort is set to off.",
            };
            // stable_effort flattens every non-xhigh line to high in the served prompt
            const line: []const u8 = if (p.effort != .xhigh) "Reasoning effort is set to high." else want;
            try testing.expect(std.mem.indexOf(u8, rendered, line) != null);
        }
        if (f.expect_think_tokens) |n| {
            const b = (try think_req.budget(aa, &tok, root, p.effort != .off)).?;
            try testing.expectEqual(n, b.limit);
        }
    }
    try testing.expectEqual(@as(usize, 5), try countCaptures(testing.io, cap_dir));
}

fn countCaptures(io: std.Io, dir: []const u8) !usize {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    var n: usize = 0;
    while (try it.next(io)) |e| {
        if (std.mem.endsWith(u8, e.name, ".prompt.txt")) n += 1;
    }
    return n;
}
