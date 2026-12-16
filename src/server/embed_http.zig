//! HTTP handlers for `POST /v1/embeddings` (OpenAI-compatible CPU embeddings) and
//! `POST /v1/requests/{id}/cancel` (explicit in-flight cancellation).
const std = @import("std");
const http = @import("http.zig");
const embed = @import("../embed/embed.zig");
const request_cancel = @import("request_cancel.zig");

const max_batch: usize = 256;
pub const max_total_tokens: usize = 16_384;
const default_embed_timeout_ns: i64 = 60 * std.time.ns_per_s;

/// One embedding computation at a time: the BERT forward is CPU-heavy and shares the
/// cores the scheduler's decode and its CPU MoE experts need. A second request is
/// refused (429) instead of queueing behind the first.
var in_flight: std.atomic.Value(u32) = .init(0);

fn tryAcquire() bool {
    return in_flight.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null;
}

fn release() void {
    in_flight.store(0, .release);
}

fn errResp(alloc: std.mem.Allocator, status: []const u8, err_type: []const u8, msg: []const u8) !http.Response {
    var a = std.heap.ArenaAllocator.init(alloc);
    defer a.deinit();
    const body = try std.json.Stringify.valueAlloc(a.allocator(), .{
        .@"error" = .{
            .message = msg,
            .type = err_type,
        },
    }, .{});
    return .{ .status = status, .content_type = "application/json", .body = try alloc.dupe(u8, body) };
}

/// Match `POST /v1/requests/<id>/cancel` and flip the active request's cancel flag for `owner`.
pub fn handleCancel(alloc: std.mem.Allocator, path: []const u8, owner: request_cancel.Owner) !?http.Response {
    const prefix = "/v1/requests/";
    const suffix = "/cancel";
    if (!std.mem.startsWith(u8, path, prefix) or !std.mem.endsWith(u8, path, suffix)) return null;
    if (path.len <= prefix.len + suffix.len) return try errResp(alloc, "400 Bad Request", "invalid_request_error", "missing request id");
    const id = path[prefix.len .. path.len - suffix.len];
    if (std.mem.indexOfScalar(u8, id, '/') != null) return null;
    if (!request_cancel.isValidId(id)) return try errResp(alloc, "400 Bad Request", "invalid_request_error", "invalid request id");
    if (!request_cancel.cancel(owner, id)) return try errResp(alloc, "404 Not Found", "not_found", "no active request with that id");
    var a = std.heap.ArenaAllocator.init(alloc);
    defer a.deinit();
    const body = try std.json.Stringify.valueAlloc(a.allocator(), .{ .id = id, .cancelled = true }, .{});
    return .{ .status = "200 OK", .content_type = "application/json", .body = try alloc.dupe(u8, body) };
}

/// Resolve the configured embedding model (direct or lazily loaded on first call).
pub fn resolveModel(cfg: http.ServerConfig) ?*const embed.Model {
    if (cfg.embed_model) |m| return m;
    if (cfg.embed_lazy) |l| return l.get();
    return null;
}

/// `POST /v1/embeddings`: OpenAI-compatible embeddings endpoint backed by the CPU encoder.
pub fn handleEmbeddings(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8) !http.Response {
    if (cfg.embed_model == null and cfg.embed_lazy == null) {
        return errResp(alloc, "503 Service Unavailable", "service_unavailable", "no embedding model configured (start zn serve with --embed-model <dir> or set ZINC_EMBED_MODEL)");
    }

    // validate request body before resolving/lazy-loading the model so bad requests never trigger a load
    const body_off = std.mem.indexOf(u8, req, "\r\n\r\n");
    const body = if (body_off) |o| req[o + 4 ..] else "";
    if (body.len == 0) return errResp(alloc, "400 Bad Request", "invalid_request_error", "empty request body");

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch
        return errResp(alloc, "400 Bad Request", "invalid_request_error", "invalid JSON body");
    if (parsed != .object) return errResp(alloc, "400 Bad Request", "invalid_request_error", "request body must be a JSON object");
    const obj = parsed.object;

    var raw_dims: ?i64 = null;
    if (obj.get("dimensions")) |dv| {
        if (dv != .integer or dv.integer <= 0) {
            return errResp(alloc, "400 Bad Request", "invalid_request_error", "dimensions must be between 1 and the embedding model's hidden_size");
        }
        raw_dims = dv.integer;
    }

    var as_base64 = false;
    if (obj.get("encoding_format")) |fv| {
        if (fv != .string) return errResp(alloc, "400 Bad Request", "invalid_request_error", "encoding_format must be 'float' or 'base64'");
        if (std.mem.eql(u8, fv.string, "base64")) {
            as_base64 = true;
        } else if (!std.mem.eql(u8, fv.string, "float")) {
            return errResp(alloc, "400 Bad Request", "invalid_request_error", "encoding_format must be 'float' or 'base64'");
        }
    }

    const input_v = obj.get("input") orelse return errResp(alloc, "400 Bad Request", "invalid_request_error", "missing required field 'input'");
    var inputs: std.ArrayList([]const u8) = .empty;
    switch (input_v) {
        .string => |s| try inputs.append(a, s),
        .array => |arr| {
            if (arr.items.len == 0) return errResp(alloc, "400 Bad Request", "invalid_request_error", "input array must not be empty");
            if (arr.items.len > max_batch) return errResp(alloc, "400 Bad Request", "invalid_request_error", "input batch exceeds 256 items");
            for (arr.items) |it| {
                if (it != .string) return errResp(alloc, "400 Bad Request", "invalid_request_error", "input array elements must be strings");
                try inputs.append(a, it.string);
            }
        },
        else => return errResp(alloc, "400 Bad Request", "invalid_request_error", "input must be a string or array of strings"),
    }

    // the load, the tokenizing and the forward are the expensive part: one at a time
    if (!tryAcquire()) {
        var busy = try errResp(alloc, "429 Too Many Requests", "rate_limit_error", "another embedding request is running; retry");
        busy.extra = "Retry-After: 1\r\n";
        return busy;
    }
    defer release();

    const model = resolveModel(cfg) orelse {
        const msg = if (cfg.embed_lazy) |l|
            (if (l.isFailed()) "embedding model failed to load; check --embed-model directory" else "no embedding model configured (start zn serve with --embed-model <dir> or set ZINC_EMBED_MODEL)")
        else
            "no embedding model configured (start zn serve with --embed-model <dir> or set ZINC_EMBED_MODEL)";
        return errResp(alloc, "503 Service Unavailable", "service_unavailable", msg);
    };

    const req_model = if (obj.get("model")) |mv| (if (mv == .string and mv.string.len > 0) mv.string else model.name) else model.name;
    var dims: ?usize = null;
    if (raw_dims) |dv| {
        if (dv > @as(i64, @intCast(model.cfg.hidden_size))) {
            return errResp(alloc, "400 Bad Request", "invalid_request_error", "dimensions must be between 1 and the embedding model's hidden_size");
        }
        dims = @intCast(dv);
    }

    // tokenize upfront to bound aggregate work per request before running any forward pass
    const tok_ids = try a.alloc([]u32, inputs.items.len);
    var total_tokens: usize = 0;
    for (inputs.items, 0..) |text, idx| {
        if (request_cancel.isCancelled()) return errResp(alloc, "499 Client Closed Request", "cancelled", "request cancelled");
        tok_ids[idx] = try model.tok.encode(a, text, model.cfg.max_position_embeddings);
        total_tokens += tok_ids[idx].len;
        if (total_tokens > max_total_tokens) {
            return errResp(alloc, "413 Payload Too Large", "invalid_request_error", "total tokens across batch exceed 16384 limit");
        }
    }

    const out_dim = dims orelse model.cfg.hidden_size;
    const cancel_flag = request_cancel.currentFlag();
    const start_ns: ?i64 = if (cfg.io) |io| @intCast(@min(std.Io.Clock.awake.now(io).nanoseconds, std.math.maxInt(i64))) else null;
    const timeout_ns: i64 = if (cfg.gen_limit.max_ns > 0) @intCast(@min(cfg.gen_limit.max_ns, @as(u64, @intCast(default_embed_timeout_ns)))) else default_embed_timeout_ns;

    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.writeAll("{\"object\":\"list\",\"data\":[");
    for (tok_ids, 0..) |ids, idx| {
        if (request_cancel.isCancelled()) return errResp(alloc, "499 Client Closed Request", "cancelled", "request cancelled");
        if (start_ns) |t0| {
            const now_ns: i64 = @intCast(@min(std.Io.Clock.awake.now(cfg.io.?).nanoseconds, std.math.maxInt(i64)));
            if (now_ns - t0 >= timeout_ns) return errResp(alloc, "504 Gateway Timeout", "timeout", "embedding request timed out");
        }
        if (idx > 0) try w.writeByte(',');
        const vec = model.embedIdsWithCancel(a, ids, out_dim, cancel_flag) catch |e| switch (e) {
            error.RequestCancelled => return errResp(alloc, "499 Client Closed Request", "cancelled", "request cancelled"),
            else => return errResp(alloc, "500 Internal Server Error", "server_error", "embedding failed"),
        };
        try w.print("{{\"object\":\"embedding\",\"index\":{d},\"embedding\":", .{idx});
        if (as_base64) {
            const raw_bytes = try a.alloc(u8, vec.len * 4);
            for (vec, 0..) |v, vi| std.mem.writeInt(u32, raw_bytes[vi * 4 ..][0..4], @bitCast(v), .little);
            const b64_len = std.base64.standard.Encoder.calcSize(raw_bytes.len);
            const b64 = try a.alloc(u8, b64_len);
            _ = std.base64.standard.Encoder.encode(b64, raw_bytes);
            try w.print("{f}", .{std.json.fmt(b64, .{})});
        } else {
            try w.writeByte('[');
            for (vec, 0..) |v, vi| {
                if (vi > 0) try w.writeByte(',');
                const safe: f32 = if (std.math.isFinite(v)) v else 0.0;
                try w.print("{d}", .{safe});
            }
            try w.writeByte(']');
        }
        try w.writeByte('}');
    }
    try w.print("],\"model\":{f},\"usage\":{{\"prompt_tokens\":{d},\"total_tokens\":{d}}}}}", .{
        std.json.fmt(req_model, .{}), total_tokens, total_tokens,
    });

    return .{
        .status = "200 OK",
        .content_type = "application/json",
        .body = try alloc.dupe(u8, out.written()),
    };
}

test "POST /v1/embeddings returns 503 when unconfigured, 200 float and base64 when lazy-loaded" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const r503 = try http.handleRequest(a, .{}, "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n{\"input\":\"cat\"}");
    defer a.free(r503.body);
    try std.testing.expectEqualStrings("503 Service Unavailable", r503.status);
    try std.testing.expect(std.mem.indexOf(u8, r503.body, "--embed-model") != null);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try embed.bert.writeSyntheticDir(io, a, tmp.dir);
    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var lazy: embed.Lazy = .{ .gpa = a, .io = io, .dir = root, .threads = 1 };
    defer lazy.deinit();
    try std.testing.expect(!lazy.isLoaded());

    const cfg: http.ServerConfig = .{ .embed_lazy = &lazy };
    const r200 = try http.handleRequest(a, cfg, "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n{\"model\":\"mini\",\"input\":[\"cat\",\"feline\"],\"dimensions\":4}");
    defer a.free(r200.body);
    try std.testing.expectEqualStrings("200 OK", r200.status);
    try std.testing.expect(lazy.isLoaded());

    var p = try std.json.parseFromSlice(std.json.Value, a, r200.body, .{});
    defer p.deinit();
    try std.testing.expectEqualStrings("list", p.value.object.get("object").?.string);
    try std.testing.expectEqualStrings("mini", p.value.object.get("model").?.string);
    const data = p.value.object.get("data").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), data.len);
    try std.testing.expectEqual(@as(usize, 4), data[0].object.get("embedding").?.array.items.len);
    try std.testing.expectEqual(@as(i64, 6), p.value.object.get("usage").?.object.get("prompt_tokens").?.integer);

    const rb64 = try http.handleRequest(a, cfg, "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n{\"input\":\"cat\",\"encoding_format\":\"base64\",\"dimensions\":4}");
    defer a.free(rb64.body);
    try std.testing.expectEqualStrings("200 OK", rb64.status);
    var pb = try std.json.parseFromSlice(std.json.Value, a, rb64.body, .{});
    defer pb.deinit();
    const b64_str = pb.value.object.get("data").?.array.items[0].object.get("embedding").?.string;
    var dec_buf: [16]u8 = undefined;
    try std.base64.standard.Decoder.decode(&dec_buf, b64_str);
    const f0: f32 = @bitCast(std.mem.readInt(u32, dec_buf[0..4], .little));
    const exp0: f32 = @floatCast(data[0].object.get("embedding").?.array.items[0].float);
    try std.testing.expectApproxEqAbs(exp0, f0, 1e-4);

    const rbad = try http.handleRequest(a, cfg, "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n{\"input\":\"cat\",\"dimensions\":99}");
    defer a.free(rbad.body);
    try std.testing.expectEqualStrings("400 Bad Request", rbad.status);

    // malformed request against an unloaded lazy embedder must 400 without triggering model load
    var lazy2: embed.Lazy = .{ .gpa = a, .io = io, .dir = "/nonexistent-embed-dir-test", .threads = 1 };
    defer lazy2.deinit();
    const rbad2 = try http.handleRequest(a, .{ .embed_lazy = &lazy2 }, "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n{bad json");
    defer a.free(rbad2.body);
    try std.testing.expectEqualStrings("400 Bad Request", rbad2.status);
    try std.testing.expect(!lazy2.isFailed());

    // cancelled embeddings request returns 499 immediately
    const cg = try request_cancel.begin(.{ .peer = .loopback }, "emb-cancel-1");
    defer cg.end();
    try std.testing.expect(request_cancel.cancel(.{ .peer = .loopback }, "emb-cancel-1"));
    const r499 = try http.handleRequest(a, cfg, "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n{\"input\":\"cat\"}");
    defer a.free(r499.body);
    try std.testing.expectEqualStrings("499 Client Closed Request", r499.status);
}

test "a second concurrent embedding request gets 429 without loading the model" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try embed.bert.writeSyntheticDir(io, a, tmp.dir);
    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var lazy: embed.Lazy = .{ .gpa = a, .io = io, .dir = root, .threads = 1 };
    defer lazy.deinit();

    try std.testing.expect(tryAcquire());
    defer release();
    const r = try http.handleRequest(a, .{ .embed_lazy = &lazy }, "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n{\"input\":\"cat\"}");
    defer a.free(r.body);
    try std.testing.expectEqualStrings("429 Too Many Requests", r.status);
    try std.testing.expectEqualStrings("Retry-After: 1\r\n", r.extra);
    try std.testing.expect(!lazy.isLoaded());
}

test "POST /v1/requests/{id}/cancel enforces peer ownership and tailnet/remote auth matrix" {
    const a = std.testing.allocator;
    const r404 = try http.handleRequest(a, .{}, "POST /v1/requests/missing-1/cancel HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer a.free(r404.body);
    try std.testing.expectEqualStrings("404 Not Found", r404.status);

    // loopback cancels its own request
    const lo_owner: request_cancel.Owner = .{ .peer = .loopback };
    const g = try request_cancel.begin(lo_owner, "job-77");
    defer g.end();
    // a Tailscale peer cannot cancel loopback's request (404)
    const ts_a: [16]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 100, 64, 0, 10 };
    const ts_b: [16]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 100, 64, 0, 11 };
    const r_cross = try http.handleRequest(a, .{ .api_key = "k", .test_peer = .tailscale, .test_peer_addr = ts_a }, "POST /v1/requests/job-77/cancel HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    defer a.free(r_cross.body);
    try std.testing.expectEqualStrings("404 Not Found", r_cross.status);
    try std.testing.expect(!request_cancel.isCancelled());

    const r200 = try http.handleRequest(a, .{}, "POST /v1/requests/job-77/cancel HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer a.free(r200.body);
    try std.testing.expectEqualStrings("200 OK", r200.status);
    try std.testing.expect(std.mem.indexOf(u8, r200.body, "\"cancelled\":true") != null);
    try std.testing.expect(request_cancel.isCancelled());

    // keyless Tailscale peer A cancels its own request, while Tailscale peer B gets 404
    const ts_owner_a: request_cancel.Owner = .{ .peer = .tailscale, .addr = ts_a, .keyed = false };
    const ga = try request_cancel.begin(ts_owner_a, "ts-job-1");
    defer ga.end();
    const rb_404 = try http.handleRequest(a, .{ .api_key = "k", .test_peer = .tailscale, .test_peer_addr = ts_b }, "POST /v1/requests/ts-job-1/cancel HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    defer a.free(rb_404.body);
    try std.testing.expectEqualStrings("404 Not Found", rb_404.status);
    try std.testing.expect(!request_cancel.isCancelled());

    const ra_200 = try http.handleRequest(a, .{ .api_key = "k", .test_peer = .tailscale, .test_peer_addr = ts_a }, "POST /v1/requests/ts-job-1/cancel HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    defer a.free(ra_200.body);
    try std.testing.expectEqualStrings("200 OK", ra_200.status);
    try std.testing.expect(request_cancel.isCancelled());

    // remote peer without API key is still refused (401 when key set, 403 when unset)
    const rem_401 = try http.handleRequest(a, .{ .api_key = "k", .test_peer = .other }, "POST /v1/requests/ts-job-1/cancel HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer a.free(rem_401.body);
    try std.testing.expectEqualStrings("401 Unauthorized", rem_401.status);
    const rem_403 = try http.handleRequest(a, .{ .test_peer = .other }, "POST /v1/requests/ts-job-1/cancel HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer a.free(rem_403.body);
    try std.testing.expectEqualStrings("403 Forbidden", rem_403.status);
}
