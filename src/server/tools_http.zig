//! /zinc/files (upload, download, workspace outputs) and /zinc/tools/approve (docs/29).
const std = @import("std");
const http = @import("http.zig");
const tools = @import("../tools/tools.zig");
const embed_http = @import("embed_http.zig");
const request_cancel = @import("request_cancel.zig");

fn reply(alloc: std.mem.Allocator, status: []const u8, ctype: []const u8, body: []const u8) !http.Response {
    return .{ .status = status, .content_type = ctype, .body = try alloc.dupe(u8, body) };
}

fn err(alloc: std.mem.Allocator, status: []const u8, msg: []const u8) !http.Response {
    var a = std.heap.ArenaAllocator.init(alloc);
    defer a.deinit();
    return reply(alloc, status, "application/json", try std.json.Stringify.valueAlloc(a.allocator(), .{ .@"error" = .{ .message = msg } }, .{}));
}

fn header(head: []const u8, name: []const u8) ?[]const u8 {
    var it = std.mem.splitSequence(u8, head, "\r\n");
    _ = it.next();
    while (it.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[0..colon], " "), name)) return std.mem.trim(u8, line[colon + 1 ..], " \t");
    }
    return null;
}

/// The routes this file answers, else null.
pub fn route(alloc: std.mem.Allocator, cfg: http.ServerConfig, req: []const u8) !?http.Response {
    const line = std.mem.sliceTo(req, '\r');
    const post = std.mem.startsWith(u8, line, "POST ");
    const get = std.mem.startsWith(u8, line, "GET ");
    const target = std.mem.sliceTo(std.mem.sliceTo(line[@min(line.len, @as(usize, if (post) 5 else 4))..], ' '), '?');
    if (get and std.mem.eql(u8, target, "/zinc/mcp/tools")) return try mcpTools(alloc, cfg);
    if (get and std.mem.startsWith(u8, target, "/zinc/favicon/")) return try favicon(alloc, cfg, target["/zinc/favicon/".len..]);
    if (post and std.mem.eql(u8, target, "/zinc/rag/search")) {
        const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse req.len;
        const body = if (sep + 4 <= req.len) req[sep + 4 ..] else "";
        return try ragSearch(alloc, cfg, body);
    }
    if (!std.mem.startsWith(u8, target, "/zinc/files") and !std.mem.eql(u8, target, "/zinc/tools/approve")) return null;
    const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse req.len;
    const head = req[0..sep];
    const body = if (sep + 4 <= req.len) req[sep + 4 ..] else "";
    if (post and std.mem.eql(u8, target, "/zinc/tools/approve")) return try approve(alloc, body);
    const store = (cfg.tools orelse return try err(alloc, "503 Service Unavailable", "tools are off")).env.store orelse return try err(alloc, "503 Service Unavailable", "no file store");
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    if (post and std.mem.eql(u8, target, "/zinc/files")) {
        var name = header(head, "X-Filename") orelse "upload";
        var data = body;
        if (header(head, "Content-Type")) |ct| if (std.mem.startsWith(u8, ct, "multipart/form-data")) {
            const part = multipart(ct, body) orelse return try err(alloc, "400 Bad Request", "no file in the form");
            name = part.name;
            data = part.data;
        };
        const raw_name = try percentDecode(a, name);
        const info = store.save(a, raw_name, data) catch |e| return try err(alloc, "500 Internal Server Error", @errorName(e));
        return try reply(alloc, "200 OK", "application/json", try std.json.Stringify.valueAlloc(a, info, .{}));
    }
    if (!get) return null;
    // GET /zinc/files downloads are streamed by http.zig's serveFileDownload (B7);
    // reaching here (no socket / no io) keeps the buffered reply as a fallback.
    const rest = target["/zinc/files".len..];
    if (std.mem.startsWith(u8, rest, "/w/")) {
        const p = rest[3..];
        const slash = std.mem.indexOfScalar(u8, p, '/') orelse return try err(alloc, "404 Not Found", "not found");
        const data = store.readWorkspace(a, p[0..slash], try percentDecode(a, p[slash + 1 ..]), 1 << 30) catch return try err(alloc, "404 Not Found", "not found");
        return try reply(alloc, "200 OK", mime(p), data);
    }
    if (rest.len < 2 or rest[0] != '/') return try err(alloc, "404 Not Found", "not found");
    const id = rest[1..];
    const info = store.info(a, id) catch return try err(alloc, "404 Not Found", "not found");
    const data = store.read(a, id) catch return try err(alloc, "404 Not Found", "not found");
    return try reply(alloc, "200 OK", mime(info.name), data);
}

/// GET /zinc/favicon/<domain>: the cached site icon (docs/29), else 404; a malformed
/// domain is 400. Same auth as the other /zinc routes (http.zig's verdict).
fn favicon(alloc: std.mem.Allocator, cfg: http.ServerConfig, raw: []const u8) !http.Response {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const domain = (tools.favicons.normalizeDomain(a, raw) catch return try err(alloc, "500 Internal Server Error", "oops")) orelse return try err(alloc, "400 Bad Request", "bad domain");
    var local: tools.favicons.Cache = undefined;
    var cache: *const tools.favicons.Cache = undefined;
    var have = false;
    if (cfg.tools) |rt| if (rt.env.favicons) |fc| {
        cache = fc;
        have = true;
    };
    if (!have) {
        const io = cfg.io orelse return try err(alloc, "503 Service Unavailable", "no icon cache");
        const home = cfg.home orelse return try err(alloc, "503 Service Unavailable", "no icon cache");
        const dir = try std.fmt.allocPrint(a, "{s}/{s}/favicons", .{ home, @import("../config.zig").dataDirName(io, home) });
        local = .{ .dir = dir, .io = io };
        cache = &local;
    }
    const entry = cache.get(a, domain, tools.favicons.nowSeconds()) orelse return try err(alloc, "404 Not Found", "no icon for that domain");
    // cached entries are sniff-checked on read (svg is never served); the CSP +
    // nosniff keep even a bad cached type from executing same-origin, top-level or not
    return .{ .status = "200 OK", .content_type = entry.content_type, .body = try alloc.dupe(u8, entry.body), .extra = "Cache-Control: max-age=86400\r\nContent-Security-Policy: default-src 'none'; sandbox\r\nX-Content-Type-Options: nosniff\r\n" };
}

/// [{server, name, description, schema}] of the MCP tools registered (mcp__<server>__<name>).
fn mcpTools(alloc: std.mem.Allocator, cfg: http.ServerConfig) !http.Response {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const T = struct { server: []const u8, name: []const u8, description: []const u8, schema: std.json.Value };
    var list: std.ArrayList(T) = .empty;
    if (cfg.tools) |rt| for (rt.reg.list.items) |t| {
        if (!std.mem.startsWith(u8, t.name, "mcp__")) continue;
        const rest = t.name[5..];
        const sep = std.mem.indexOf(u8, rest, "__") orelse continue;
        const schema = std.json.parseFromSliceLeaky(std.json.Value, a, if (t.full_schema.len > 0) t.full_schema else t.schema, .{}) catch std.json.Value{ .object = .empty };
        try list.append(a, .{ .server = rest[0..sep], .name = rest[sep + 2 ..], .description = t.description, .schema = schema });
    };
    return reply(alloc, "200 OK", "application/json", try std.json.Stringify.valueAlloc(a, list.items, .{}));
}

fn approve(alloc: std.mem.Allocator, body: []const u8) !http.Response {
    const B = struct { conversation: ?[]const u8 = null, id: []const u8, decision: []const u8 };
    var p = std.json.parseFromSlice(B, alloc, body, .{ .ignore_unknown_fields = true }) catch return err(alloc, "400 Bad Request", "want {conversation, id, decision}");
    defer p.deinit();
    const d = std.meta.stringToEnum(tools.approvals.Decision, p.value.decision) orelse return err(alloc, "400 Bad Request", "decision: allow, deny or always");
    if (d == .pending) return err(alloc, "400 Bad Request", "decision: allow, deny or always");
    if (!tools.approvals.decide(p.value.id, p.value.conversation, d)) return err(alloc, "404 Not Found", "no such call is waiting");
    return reply(alloc, "200 OK", "application/json", "{\"ok\":true}");
}

/// `POST /zinc/rag/search`: cited search over uploaded files/ZIPs (`file_id`/`file_ids`),
/// a conversation's files/workspace (`conversation`), or a configured `--rag-dir` folder.
fn ragSearch(alloc: std.mem.Allocator, cfg: http.ServerConfig, body: []const u8) !http.Response {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, body, .{}) catch
        return err(alloc, "400 Bad Request", "invalid JSON body");
    if (parsed != .object) return err(alloc, "400 Bad Request", "request body must be a JSON object");
    const obj = parsed.object;

    const q_v = obj.get("query") orelse return err(alloc, "400 Bad Request", "missing required field 'query'");
    if (q_v != .string) return err(alloc, "400 Bad Request", "query must be a string");
    const query = std.mem.trim(u8, q_v.string, " \t\r\n");
    if (query.len == 0) return err(alloc, "400 Bad Request", "query must not be empty");

    var top_k: usize = 5;
    if (obj.get("top_k")) |kv| {
        if (kv != .integer or kv.integer < 1 or kv.integer > 20) return err(alloc, "400 Bad Request", "top_k must be between 1 and 20");
        top_k = @intCast(kv.integer);
    }

    var chunks: std.ArrayList(tools.rag.Chunk) = .empty;
    var had_source = false;
    const rag_opts: tools.rag.Opts = .{};
    var budget: tools.rag.Budget = .{};

    var file_ids: std.ArrayList([]const u8) = .empty;
    if (obj.get("file_id")) |fv| {
        if (fv != .string or fv.string.len == 0) return err(alloc, "400 Bad Request", "file_id must be a non-empty string");
        try file_ids.append(a, fv.string);
    }
    if (obj.get("file_ids")) |fv| {
        if (fv != .array) return err(alloc, "400 Bad Request", "file_ids must be an array of strings");
        if (fv.array.items.len > 32) return err(alloc, "400 Bad Request", "at most 32 file_ids per request");
        for (fv.array.items) |it| {
            if (it != .string or it.string.len == 0) return err(alloc, "400 Bad Request", "file_ids elements must be non-empty strings");
            var dup = false;
            for (file_ids.items) |existing| if (std.mem.eql(u8, existing, it.string)) {
                dup = true;
                break;
            };
            if (!dup) try file_ids.append(a, it.string);
        }
    }

    if (file_ids.items.len > 0) {
        had_source = true;
        const store = (cfg.tools orelse return err(alloc, "503 Service Unavailable", "tools are off")).env.store orelse
            return err(alloc, "503 Service Unavailable", "no file store");
        for (file_ids.items) |fid| {
            if (budget.exhausted(rag_opts)) {
                budget.truncated = true;
                break;
            }
            const info = store.info(a, fid) catch return err(alloc, "404 Not Found", "file not found");
            if (std.ascii.endsWithIgnoreCase(info.name, ".zip")) {
                const zip_room = budget.remainingTotal(rag_opts);
                if (info.bytes > zip_room) return err(alloc, "413 Payload Too Large", "file exceeds RAG request byte budget");
                const raw = store.readLimited(a, fid, zip_room) catch |e| switch (e) {
                    error.TooLarge => return err(alloc, "413 Payload Too Large", "file exceeds RAG request byte budget"),
                    else => return err(alloc, "404 Not Found", "file not found"),
                };
                tools.rag.indexZipBudget(a, store.io, raw, "", rag_opts, &budget, &chunks) catch
                    return err(alloc, "400 Bad Request", "invalid zip archive");
            } else {
                const room = budget.remaining(rag_opts);
                if (info.bytes > room) return err(alloc, "413 Payload Too Large", "file exceeds RAG request byte budget");
                const txt = store.textLimited(a, fid, room) catch |e| switch (e) {
                    error.TooLarge => return err(alloc, "413 Payload Too Large", "extracted file text exceeds RAG byte budget"),
                    else => "",
                };
                budget.files_seen += 1;
                budget.bytes_seen +|= @max(info.bytes, txt.len);
                if (txt.len > 0) try tools.rag.chunkLines(a, info.name, txt, rag_opts.chunk_bytes, &chunks);
            }
        }
    }

    if (obj.get("conversation")) |cv| {
        if (cv != .string or cv.string.len == 0) return err(alloc, "400 Bad Request", "conversation must be a non-empty string");
        had_source = true;
        const store = (cfg.tools orelse return err(alloc, "503 Service Unavailable", "tools are off")).env.store orelse
            return err(alloc, "503 Service Unavailable", "no file store");
        const ws = store.workspacePath(a, cv.string) catch return err(alloc, "400 Bad Request", "invalid conversation id");
        var attached_names: std.ArrayList([]const u8) = .empty;
        for (store.attached(a, cv.string) catch &.{}) |f| {
            if (budget.exhausted(rag_opts)) {
                budget.truncated = true;
                break;
            }
            try attached_names.append(a, f.name);
            if (std.ascii.endsWithIgnoreCase(f.name, ".zip")) {
                const zip_room = budget.remainingTotal(rag_opts);
                if (zip_room == 0) {
                    budget.truncated = true;
                    break;
                }
                var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                defer scratch.deinit();
                const raw = (if (store.isUnedited(scratch.allocator(), cv.string, f.id, f.name))
                    store.readLimited(scratch.allocator(), f.id, zip_room)
                else
                    store.readWorkspace(scratch.allocator(), cv.string, f.name, zip_room)) catch {
                    budget.bytes_seen +|= zip_room;
                    budget.truncated = true;
                    continue;
                };
                tools.rag.indexZipBudget(a, store.io, raw, f.name, rag_opts, &budget, &chunks) catch {
                    budget.bytes_seen +|= raw.len;
                };
                continue;
            }
            const room = budget.remaining(rag_opts);
            if (room == 0) {
                budget.truncated = true;
                break;
            }
            var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer scratch.deinit();
            const sa = scratch.allocator();
            var too_large = false;
            const txt: []const u8 = if (store.isUnedited(sa, cv.string, f.id, f.name))
                store.textLimited(sa, f.id, room) catch |e| blk: {
                    if (e == error.TooLarge) too_large = true;
                    break :blk "";
                }
            else blk: {
                const raw = store.readWorkspace(sa, cv.string, f.name, room) catch |e| {
                    if (e == error.TooLarge) too_large = true;
                    break :blk "";
                };
                break :blk tools.extract.textLimited(sa, store.io, f.name, raw, null, room) catch |e| {
                    if (e == error.TooLarge) too_large = true;
                    break :blk "";
                };
            };
            budget.files_seen += 1;
            if (too_large) {
                budget.bytes_seen +|= room;
                budget.truncated = true;
                continue;
            }
            budget.bytes_seen +|= txt.len;
            if (txt.len > 0) try tools.rag.chunkLines(a, f.name, try a.dupe(u8, txt), rag_opts.chunk_bytes, &chunks);
        }
        tools.rag.indexDirSubBudget(a, store.io, ws, "", attached_names.items, rag_opts, &budget, &chunks) catch {};
    }

    if (obj.get("subdir") != null or !had_source) {
        if (cfg.rag_dir) |root_path| {
            const io = cfg.io orelse return err(alloc, "503 Service Unavailable", "no io available");
            had_source = true;
            var sub: []const u8 = "";
            if (obj.get("subdir")) |sv| {
                if (sv != .string) return err(alloc, "400 Bad Request", "subdir must be a string");
                sub = sv.string;
            }
            tools.rag.indexDirSubBudget(a, io, root_path, sub, &.{}, rag_opts, &budget, &chunks) catch |e| switch (e) {
                error.BadPath => return err(alloc, "400 Bad Request", "invalid subdir"),
                error.FileNotFound, error.NotDir => return err(alloc, "404 Not Found", "subdir not found"),
                error.AccessDenied, error.SymLinkLoop => return err(alloc, "403 Forbidden", "subdir escapes rag root"),
                else => return err(alloc, "500 Internal Server Error", "failed to index rag directory"),
            };
        } else if (!had_source) {
            return err(alloc, "400 Bad Request", "specify file_id, file_ids, conversation, or start zn serve with --rag-dir <dir>");
        }
    }

    const embed_model = embed_http.resolveModel(cfg);
    const res = try tools.rag.searchCtl(a, chunks.items, query, top_k, embed_model, .{ .io = cfg.io, .cancel = request_cancel.currentFlag() });

    const HitJson = struct {
        path: []const u8,
        start_line: usize,
        end_line: usize,
        citation: []const u8,
        score: f32,
        text: []const u8,
    };
    const hits_json = try a.alloc(HitJson, res.hits.len);
    for (res.hits, hits_json) |h, *o| {
        o.* = .{
            .path = h.path,
            .start_line = h.start_line,
            .end_line = h.end_line,
            .citation = try h.citation(a),
            .score = h.score,
            .text = h.text,
        };
    }
    const resp_body = try std.json.Stringify.valueAlloc(a, .{
        .query = query,
        .mode = @tagName(res.mode),
        .truncated = budget.truncated,
        .hits = hits_json,
    }, .{});
    return reply(alloc, "200 OK", "application/json", resp_body);
}

const Part = struct { name: []const u8, data: []const u8 };

/// The first part of a multipart body that carries a filename.
fn multipart(ct: []const u8, body: []const u8) ?Part {
    const b = std.mem.indexOf(u8, ct, "boundary=") orelse return null;
    const boundary = std.mem.trim(u8, ct[b + 9 ..], "\"");
    var delim_buf: [80]u8 = undefined;
    const delim = std.fmt.bufPrint(&delim_buf, "--{s}", .{boundary}) catch return null;
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, body, at, delim)) |start| {
        const hs = start + delim.len + 2;
        const he = std.mem.indexOfPos(u8, body, hs, "\r\n\r\n") orelse return null;
        const next = std.mem.indexOfPos(u8, body, he, delim) orelse return null;
        at = next;
        const hdr = body[hs..he];
        const fnp = std.mem.indexOf(u8, hdr, "filename=\"") orelse continue;
        const name = std.mem.sliceTo(hdr[fnp + 10 ..], '"');
        const end = if (next >= he + 6 and body[next - 2] == '\r') next - 2 else next;
        return .{ .name = name, .data = body[he + 4 .. end] };
    }
    return null;
}

pub fn percentDecode(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    return std.Uri.percentDecodeInPlace(try a.dupe(u8, s));
}

pub fn mimeType(name: []const u8) []const u8 {
    return mime(name);
}

fn mime(name: []const u8) []const u8 {
    const types = [_][2][]const u8{ .{ ".png", "image/png" }, .{ ".jpg", "image/jpeg" }, .{ ".jpeg", "image/jpeg" }, .{ ".gif", "image/gif" }, .{ ".webp", "image/webp" }, .{ ".pdf", "application/pdf" }, .{ ".json", "application/json" }, .{ ".csv", "text/csv; charset=utf-8" }, .{ ".html", "text/plain; charset=utf-8" }, .{ ".txt", "text/plain; charset=utf-8" }, .{ ".md", "text/plain; charset=utf-8" } };
    for (types) |t| if (std.ascii.endsWithIgnoreCase(name, t[0])) return t[1];
    return "application/octet-stream";
}

test "GET /zinc/mcp/tools lists a running fake server's tools" {
    const t = std.testing;
    std.Io.Dir.cwd().access(t.io, "/usr/bin/python3", .{}) catch return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "fake.py", .data = @embedFile("../testdata/mcp_fake.py") });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const script = try std.fmt.allocPrint(a, "{s}/fake.py", .{buf[0..try tmp.dir.realPath(t.io, &buf)]});
    const mcp = tools.builtins.mcp;
    var m = try mcp.Manager.init(t.allocator, t.io, &.{.{ .name = "fk", .command = "/usr/bin/python3", .args = &.{script} }});
    defer m.deinit();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = t.allocator } };
    defer rt.reg.deinit();
    try tools.builtins.addMcp(&rt.reg, a, &m);
    const r = (try route(t.allocator, .{ .io = t.io, .tools = &rt }, "GET /zinc/mcp/tools HTTP/1.1\r\n\r\n")).?;
    defer t.allocator.free(r.body);
    const T = struct { server: []const u8, name: []const u8, schema: std.json.Value };
    const list = try std.json.parseFromSliceLeaky([]T, a, r.body, .{ .ignore_unknown_fields = true });
    try t.expectEqual(@as(usize, 5), list.len);
    try t.expectEqualStrings("fk", list[0].server);
    try t.expectEqualStrings("echo", list[0].name);
    try t.expect(list[0].schema.object.get("properties") != null);
}

test "GET /zinc/mcp/tools lists a deferred tool's real schema, not the stub" {
    const t = std.testing;
    var rt: tools.Runtime = .{ .reg = .{ .gpa = t.allocator } };
    defer rt.reg.deinit();
    try rt.reg.add(.{ .name = "mcp__fk__echo", .description = "d", .schema = tools.tool.stub_schema, .call = undefined, .deferred = true, .full_schema = "{\"type\":\"object\",\"properties\":{\"x\":{}}}" });
    const r = (try route(t.allocator, .{ .io = t.io, .tools = &rt }, "GET /zinc/mcp/tools HTTP/1.1\r\n\r\n")).?;
    defer t.allocator.free(r.body);
    try t.expect(std.mem.indexOf(u8, r.body, "\"properties\"") != null);
}

test "multipart: the file part" {
    const body = "--XY\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nv\r\n--XY\r\nContent-Disposition: form-data; name=\"file\"; filename=\"r.txt\"\r\nContent-Type: text/plain\r\n\r\nhello\r\n--XY--\r\n";
    const p = multipart("multipart/form-data; boundary=XY", body).?;
    try std.testing.expectEqualStrings("r.txt", p.name);
    try std.testing.expectEqualStrings("hello", p.data);
    // the next delimiter right after the part's headers: empty, not a reversed slice
    const e = multipart("multipart/form-data; boundary=XY", "--XY\r\nContent-Disposition: form-data; filename=\"e\"\r\n\r\n--XY--").?;
    try std.testing.expectEqualStrings("", e.data);
}

test "GET /zinc/favicon/<domain>: 200 with type and cache header, 404, bad domain 400" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    var cache: tools.favicons.Cache = .{ .dir = try std.fmt.allocPrint(a, "{s}/favicons", .{root}), .io = t.io };
    const png = "\x89PNG\r\n\x1a\nbody";
    try t.expect(cache.put(a, "example.com", "image/png", png, tools.favicons.nowSeconds()));
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a }, .env = .{ .io = t.io, .favicons = &cache } };
    const cfg: http.ServerConfig = .{ .io = t.io, .tools = &rt };
    const ok = (try route(t.allocator, cfg, "GET /zinc/favicon/example.com HTTP/1.1\r\n\r\n")).?;
    defer t.allocator.free(ok.body);
    try t.expectEqualStrings("200 OK", ok.status);
    try t.expectEqualStrings("image/png", ok.content_type);
    try t.expectEqualStrings("Cache-Control: max-age=86400\r\nContent-Security-Policy: default-src 'none'; sandbox\r\nX-Content-Type-Options: nosniff\r\n", ok.extra);
    try t.expectEqualStrings(png, ok.body);
    const missing = (try route(t.allocator, cfg, "GET /zinc/favicon/absent.org HTTP/1.1\r\n\r\n")).?;
    defer t.allocator.free(missing.body);
    try t.expectEqualStrings("404 Not Found", missing.status);
    for ([_][]const u8{ "../secret", "a/b", "-bad.com", "a..com" }) |bad| {
        const uri = try std.fmt.allocPrint(a, "GET /zinc/favicon/{s} HTTP/1.1\r\n\r\n", .{bad});
        const r = (try route(t.allocator, cfg, uri)).?;
        defer t.allocator.free(r.body);
        try t.expectEqualStrings("400 Bad Request", r.status);
    }
    // a cached svg (an older build left it) is not served at all
    try std.Io.Dir.cwd().createDirPath(t.io, cache.dir);
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/evil.com", .{cache.dir}), .data = "<svg onload=\"alert(1)\">" });
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/evil.com.meta", .{cache.dir}), .data = "image/svg+xml 1\n" });
    const svg = (try route(t.allocator, cfg, "GET /zinc/favicon/evil.com HTTP/1.1\r\n\r\n")).?;
    defer t.allocator.free(svg.body);
    try t.expectEqualStrings("404 Not Found", svg.status);
    try t.expectEqualStrings("application/json", svg.content_type);
}

test "POST /zinc/rag/search indexes uploaded zip archive and rag_dir with exact file:line citations" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];

    var store: tools.files.Store = .{ .root = try std.fmt.allocPrint(a, "{s}/store", .{root}), .io = t.io };
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a }, .env = .{ .io = t.io, .store = &store } };

    // upload a real .zip archive and query it via POST /zinc/rag/search
    const zip_bytes = try tools.rag.buildTestZip(a, &.{
        .{ .name = "notes/arch.md", .body = "header line\nsecond line\nquantized experts stream over pcie\nfourth line\n" },
        .{ .name = "notes/misc.txt", .body = "unrelated grocery list\n" },
    });
    const saved = try store.save(a, "bundle.zip", zip_bytes);

    // also prepare a rag_dir with a subfolder
    try tmp.dir.createDirPath(t.io, "docs/sub");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "docs/sub/spec.md", .data = "intro\nspeculative drafting uses mtp heads\nend\n" });
    const rag_root = try std.fmt.allocPrint(a, "{s}/docs", .{root});

    const cfg: http.ServerConfig = .{ .io = t.io, .tools = &rt, .rag_dir = rag_root };

    const req_zip = try std.fmt.allocPrint(a, "POST /zinc/rag/search HTTP/1.1\r\nHost: localhost\r\n\r\n{{\"query\":\"quantized experts\",\"file_id\":\"{s}\"}}", .{saved.id});
    const r_zip = (try route(t.allocator, cfg, req_zip)).?;
    defer t.allocator.free(r_zip.body);
    try t.expectEqualStrings("200 OK", r_zip.status);
    try t.expect(std.mem.indexOf(u8, r_zip.body, "\"citation\":\"notes/arch.md:1-4\"") != null);
    try t.expect(std.mem.indexOf(u8, r_zip.body, "\"mode\":\"bm25\"") != null);
    try t.expect(std.mem.indexOf(u8, r_zip.body, "\"truncated\":false") != null);

    // oversized extracted text (even if compressed upload info.bytes is small) is rejected with 413
    const small_doc = try store.save(a, "bigtext.txt", "small");
    const big_txt = try a.alloc(u8, (4 << 20) + 128);
    @memset(big_txt, 'a');
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/store/files/{s}/text.txt", .{ root, small_doc.id }), .data = big_txt });
    const req_big = try std.fmt.allocPrint(a, "POST /zinc/rag/search HTTP/1.1\r\nHost: localhost\r\n\r\n{{\"query\":\"aaa\",\"file_id\":\"{s}\"}}", .{small_doc.id});
    const r_big = (try route(t.allocator, cfg, req_big)).?;
    defer t.allocator.free(r_big.body);
    try t.expectEqualStrings("413 Payload Too Large", r_big.status);

    const r_dir = (try route(t.allocator, cfg, "POST /zinc/rag/search HTTP/1.1\r\nHost: localhost\r\n\r\n{\"query\":\"mtp heads\",\"subdir\":\"sub\"}")).?;
    defer t.allocator.free(r_dir.body);
    try t.expectEqualStrings("200 OK", r_dir.status);
    try t.expect(std.mem.indexOf(u8, r_dir.body, "\"citation\":\"sub/spec.md:1-3\"") != null);

    const r_bad = (try route(t.allocator, cfg, "POST /zinc/rag/search HTTP/1.1\r\nHost: localhost\r\n\r\n{\"query\":\"mtp\",\"subdir\":\"../store\"}")).?;
    defer t.allocator.free(r_bad.body);
    try t.expectEqualStrings("400 Bad Request", r_bad.status);
}
