//! HTTP handlers for `POST /v1/embeddings` (OpenAI-compatible CPU embeddings) and
//! `POST /v1/requests/{id}/cancel` (explicit in-flight cancellation).
const std = @import("std");
const http = @import("http.zig");
const embed = @import("../embed/embed.zig");
const request_cancel = @import("request_cancel.zig");

const max_batch: usize = 256;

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

/// Match `POST /v1/requests/<id>/cancel` and flip the active request's cancel flag.
pub fn handleCancel(alloc: std.mem.Allocator, path: []const u8) !?http.Response {
    const prefix = "/v1/requests/";
    const suffix = "/cancel";
    if (!std.mem.startsWith(u8, path, prefix) or !std.mem.endsWith(u8, path, suffix)) return null;
    if (path.len <= prefix.len + suffix.len) return try errResp(alloc, "400 Bad Request", "invalid_request_error", "missing request id");
    const id = path[prefix.len .. path.len - suffix.len];
    if (std.mem.indexOfScalar(u8, id, '/') != null) return null;
    if (!request_cancel.isValidId(id)) return try errResp(alloc, "400 Bad Request", "invalid_request_error", "invalid request id");
    if (!request_cancel.cancel(id)) return try errResp(alloc, "404 Not Found", "not_found", "no active request with that id");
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
    const model = resolveModel(cfg) orelse {
        const msg = if (cfg.embed_lazy) |l|
            (if (l.isFailed()) "embedding model failed to load; check --embed-model directory" else "no embedding model configured (start zn serve with --embed-model <dir> or set ZINC_EMBED_MODEL)")
        else
            "no embedding model configured (start zn serve with --embed-model <dir> or set ZINC_EMBED_MODEL)";
        return errResp(alloc, "503 Service Unavailable", "service_unavailable", msg);
    };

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

    const req_model = if (obj.get("model")) |mv| (if (mv == .string and mv.string.len > 0) mv.string else model.name) else model.name;

    var dims: ?usize = null;
    if (obj.get("dimensions")) |dv| {
        if (dv != .integer or dv.integer <= 0 or dv.integer > @as(i64, @intCast(model.cfg.hidden_size))) {
            return errResp(alloc, "400 Bad Request", "invalid_request_error", "dimensions must be between 1 and the embedding model's hidden_size");
        }
        dims = @intCast(dv.integer);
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

    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.writeAll("{\"object\":\"list\",\"data\":[");
    var total_tokens: usize = 0;
    for (inputs.items, 0..) |text, idx| {
        if (idx > 0) try w.writeByte(',');
        const enc = model.embedText(a, text, dims) catch
            return errResp(alloc, "500 Internal Server Error", "server_error", "embedding failed");
        total_tokens += enc.tokens;
        try w.print("{{\"object\":\"embedding\",\"index\":{d},\"embedding\":", .{idx});
        if (as_base64) {
            const raw_bytes = try a.alloc(u8, enc.vec.len * 4);
            for (enc.vec, 0..) |v, vi| std.mem.writeInt(u32, raw_bytes[vi * 4 ..][0..4], @bitCast(v), .little);
            const b64_len = std.base64.standard.Encoder.calcSize(raw_bytes.len);
            const b64 = try a.alloc(u8, b64_len);
            _ = std.base64.standard.Encoder.encode(b64, raw_bytes);
            try w.print("{f}", .{std.json.fmt(b64, .{})});
        } else {
            try w.writeByte('[');
            for (enc.vec, 0..) |v, vi| {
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
}

test "POST /v1/requests/{id}/cancel cancels active request and 404s unknown" {
    const a = std.testing.allocator;
    const r404 = try http.handleRequest(a, .{}, "POST /v1/requests/missing-1/cancel HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer a.free(r404.body);
    try std.testing.expectEqualStrings("404 Not Found", r404.status);

    const g = try request_cancel.begin("job-77");
    defer g.end();
    const r200 = try http.handleRequest(a, .{}, "POST /v1/requests/job-77/cancel HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer a.free(r200.body);
    try std.testing.expectEqualStrings("200 OK", r200.status);
    try std.testing.expect(std.mem.indexOf(u8, r200.body, "\"cancelled\":true") != null);
    try std.testing.expect(request_cancel.isCancelled());
}
