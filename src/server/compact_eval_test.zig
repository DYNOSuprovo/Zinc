//! The compaction eval (src/eval/compaction.zig) driven in-process against the tiny model: the same
//! run `zn eval --compaction N` makes over HTTP against the real one.
const std = @import("std");
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const cr = @import("compact_run.zig");
const ct = @import("compact_test.zig");
const evc = @import("../eval/compaction.zig");
const Value = std.json.Value;

const Wire = struct {
    cfg: http.ServerConfig,

    fn call(w: *Wire, a: std.mem.Allocator, method: []const u8, path: []const u8, body: []const u8) ![]const u8 {
        const req = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ method, path, body.len, body });
        const r = try hf.exchange(std.testing.allocator, w.cfg, req);
        defer std.testing.allocator.free(r);
        if (!std.mem.startsWith(u8, r, "HTTP/1.1 200")) return error.Http;
        return a.dupe(u8, r[std.mem.indexOf(u8, r, "\r\n\r\n").? + 4 ..]);
    }
    fn post(ctx: *anyopaque, a: std.mem.Allocator, path: []const u8, body: []const u8) anyerror![]const u8 {
        return call(@ptrCast(@alignCast(ctx)), a, "POST", path, body);
    }
    fn get(ctx: *anyopaque, a: std.mem.Allocator, path: []const u8) anyerror![]const u8 {
        return call(@ptrCast(@alignCast(ctx)), a, "GET", path, "");
    }
    fn ask(ctx: *anyopaque, a: std.mem.Allocator, msgs: []const evc.Msg) anyerror![]const u8 {
        const body = try std.json.Stringify.valueAlloc(a, .{ .messages = msgs, .max_tokens = 4, .temperature = 0, .chat_template_kwargs = .{ .enable_thinking = false } }, .{});
        const reply = try call(@ptrCast(@alignCast(ctx)), a, "POST", "/v1/chat/completions", body);
        const v = try std.json.parseFromSliceLeaky(Value, a, reply, .{});
        return v.object.get("choices").?.array.items[0].object.get("message").?.object.get("content").?.string;
    }
};

test "the eval harness runs end to end on the tiny model" {
    var r: ct.Rig = undefined;
    try r.init(16384, .{});
    defer r.deinit();
    var stub: ct.Stub = .{ .s = .{ .goal = &.{"change the retry limit and read the timeout"}, .progress = &.{"ran the tests"}, .next = &.{"add a test"} } };
    cr.test_writer = stub.writer();
    defer cr.test_writer = null;
    var w: Wire = .{ .cfg = r.cfg };
    const link: evc.Link = .{ .ctx = &w, .post = Wire.post, .get = Wire.get, .ask = Wire.ask };
    const res = try evc.run(r.arena.allocator(), link, 1, 300);
    try std.testing.expectEqual(@as(usize, 1), res.sessions);
    try std.testing.expectEqual(@as(usize, 1), res.compacted);
    try std.testing.expect(res.tokens_after < res.tokens_before);
    // the file list in the summary is made by code from the tool calls: exact
    try std.testing.expectApproxEqAbs(@as(f64, 1), res.ledger_f1, 1e-9);
    try std.testing.expectEqual(@as(usize, 1), res.files[0].n);
    try std.testing.expectEqual(@as(usize, 1), res.user_fact[1].n);
    var out: std.Io.Writer.Allocating = .init(r.arena.allocator());
    try evc.report(&out.writer, res);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "files in the summary (by code), F1 1.00") != null);
}
