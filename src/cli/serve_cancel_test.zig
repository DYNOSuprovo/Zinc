//! Live `zn serve` integration test: explicit cancel-by-request-id mid-stream,
//! `X-Request-Id` response header echo, lazy CPU `/v1/embeddings`, and cited `.zip` RAG.
const std = @import("std");
const c = @import("../sys/pc.zig").c;
const serve = @import("serve.zig");
const stop_test = @import("serve_stop_test.zig");
const embed = @import("../embed/embed.zig");
const rag = @import("../tools/rag.zig");
const waitExit = @import("../sys/shutdown_test.zig").waitExit;
const setenv = @import("../sys/pc.zig").setenv;

fn childWithEmbed(home: [:0]const u8, model: []const u8, embed_dir: []const u8, rag_dir: []const u8, port: u16, log: [:0]const u8) noreturn {
    @import("../sys/child.zig").arm(c.getppid());
    const f = c.open(log, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true }, @as(c.mode_t, 0o644));
    if (f >= 0) _ = c.dup2(f, 1);
    if (f >= 0) _ = c.dup2(f, 2);
    _ = setenv("HOME", home, 1);
    @import("../sys/shutdown.zig").spawnWatchdog() catch c._exit(96);
    const gpa = std.heap.c_allocator;
    var threaded: std.Io.Threaded = .init(gpa, .{});
    var arena: std.heap.ArenaAllocator = .init(gpa);
    var pbuf: [8]u8 = undefined;
    const args = [_][]const u8{
        "--model",       model,
        "--embed-model", embed_dir,
        "--rag-dir",     rag_dir,
        "--port",        std.fmt.bufPrint(&pbuf, "{d}", .{port}) catch c._exit(97),
        "--gpu",         "off",
        "--experts",     "none",
        "--threads",     "1",
        "--sessions",    "1",
        "--ctx",         "65536",
        "--no-grammar",  "--spec",
        "0",
    };
    var buf: [1024]u8 = undefined;
    var w = @import("cli_io.zig").streaming_stdout(threaded.io(), &buf);
    const code = serve.run(threaded.io(), gpa, arena.allocator(), &args, &w.interface, &w.interface) catch 98;
    w.interface.flush() catch {};
    c._exit(code);
}

fn sendAndRead(alloc: std.mem.Allocator, port: u16, req: []const u8) ![]u8 {
    const s = stop_test.connectWait(port);
    if (s < 0) return error.ConnectFailed;
    defer _ = c.close(s);
    var sent: usize = 0;
    while (sent < req.len) {
        const n = c.write(s, req.ptr + sent, req.len - sent);
        if (n <= 0) return error.WriteFailed;
        sent += @intCast(n);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = c.read(s, &buf, buf.len);
        if (n <= 0) break;
        try out.appendSlice(alloc, buf[0..@intCast(n)]);
    }
    return out.toOwnedSlice(alloc);
}

test "serve: X-Request-Id cancel stops an active stream, and /v1/embeddings + zip RAG work live" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try stop_test.modelDir(io, tmp.dir, gpa);
    try tmp.dir.createDirPath(io, "home");
    try tmp.dir.createDirPath(io, "embed");
    try tmp.dir.createDirPath(io, "corpus");
    var embed_sub = try tmp.dir.openDir(io, "embed", .{});
    defer embed_sub.close(io);
    try embed.bert.writeSyntheticDir(io, gpa, embed_sub);

    var zip_arena = std.heap.ArenaAllocator.init(gpa);
    defer zip_arena.deinit();
    const zip_bytes = try rag.buildTestZip(zip_arena.allocator(), &.{
        .{ .name = "notes/animals.txt", .body = "intro\ncat\nend\n" },
        .{ .name = "notes/other.txt", .body = "zinc zip\n" },
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "corpus/docs.zip", .data = zip_bytes });

    var rbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = rbuf[0..try tmp.dir.realPath(io, &rbuf)];
    const home = try std.fmt.allocPrintSentinel(gpa, "{s}/home", .{root}, 0);
    defer gpa.free(home);
    const embed_dir = try std.fmt.allocPrint(gpa, "{s}/embed", .{root});
    defer gpa.free(embed_dir);
    const rag_dir = try std.fmt.allocPrint(gpa, "{s}/corpus", .{root});
    defer gpa.free(rag_dir);
    const log = try std.fmt.allocPrintSentinel(gpa, "{s}/child.log", .{root}, 0);
    defer gpa.free(log);

    const port = try stop_test.freePort();
    var passed = false;
    const pid = c.fork();
    if (pid == 0) childWithEmbed(home, root, embed_dir, rag_dir, port, log);
    defer {
        const text = tmp.dir.readFileAlloc(io, "child.log", gpa, .limited(1 << 20)) catch "";
        defer if (text.len > 0) gpa.free(text);
        if (!passed) std.debug.print("child log:\n{s}\n", .{text});
    }
    try std.testing.expect(pid > 0);
    defer {
        _ = c.kill(pid, c.SIG.INT);
        _ = waitExit(pid, 10);
    }

    // 1. Start a long streaming chat request with a client-chosen X-Request-Id
    const s = stop_test.connectWait(port);
    try std.testing.expect(s >= 0);
    defer _ = c.close(s);
    const chat_body = "{\"stream\":true,\"max_tokens\":60000,\"temperature\":1,\"top_p\":1,\"top_k\":0,\"seed\":1,\"messages\":[{\"role\":\"user\",\"content\":\"hhhh\"}]}";
    var req_buf: [512]u8 = undefined;
    const chat_req = try std.fmt.bufPrint(&req_buf, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: live-cancel-99\r\nContent-Length: {d}\r\n\r\n{s}", .{ chat_body.len, chat_body });
    try std.testing.expectEqual(@as(isize, @intCast(chat_req.len)), c.write(s, chat_req.ptr, chat_req.len));

    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(gpa);
    var chunk: [4096]u8 = undefined;
    while (std.mem.count(u8, got.items, "\"finish_reason\":null") < 3) {
        const n = c.read(s, &chunk, chunk.len);
        if (n <= 0) return error.StreamEndedEarly;
        try got.appendSlice(gpa, chunk[0..@intCast(n)]);
    }
    try std.testing.expect(std.mem.indexOf(u8, got.items, "X-Request-Id: live-cancel-99\r\n") != null);

    // 1b. Duplicate X-Request-Id from the same peer returns 409 Conflict and echoes X-Request-Id
    const dup_resp = try sendAndRead(gpa, port, chat_req);
    defer gpa.free(dup_resp);
    try std.testing.expect(std.mem.startsWith(u8, dup_resp, "HTTP/1.1 409 Conflict"));
    try std.testing.expect(std.mem.indexOf(u8, dup_resp, "X-Request-Id: live-cancel-99\r\n") != null);

    // 2. Cancel it on a second connection while streaming
    const cancel_resp = try sendAndRead(gpa, port, "POST /v1/requests/live-cancel-99/cancel HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
    defer gpa.free(cancel_resp);
    try std.testing.expect(std.mem.startsWith(u8, cancel_resp, "HTTP/1.1 200 OK"));
    try std.testing.expect(std.mem.indexOf(u8, cancel_resp, "\"cancelled\":true") != null);

    // The stream must end promptly with a cancelled event instead of generating 60,000 tokens
    while (true) {
        const n = c.read(s, &chunk, chunk.len);
        if (n <= 0) break;
        try got.appendSlice(gpa, chunk[0..@intCast(n)]);
        if (got.items.len > 256 * 1024) return error.CancelDidNotStopStream;
    }
    try std.testing.expect(std.mem.indexOf(u8, got.items, "\"type\":\"cancelled\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, got.items, "data: [DONE]") != null);

    // 3. After completion, cancelling again returns 404
    const cancel2 = try sendAndRead(gpa, port, "POST /v1/requests/live-cancel-99/cancel HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
    defer gpa.free(cancel2);
    try std.testing.expect(std.mem.startsWith(u8, cancel2, "HTTP/1.1 404 Not Found"));

    // 4. Lazy CPU /v1/embeddings works live without touching GPU/LLM
    const emb_body = "{\"input\":[\"cat\",\"feline\"]}";
    const emb_req = try std.fmt.allocPrint(gpa, "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ emb_body.len, emb_body });
    defer gpa.free(emb_req);
    const emb_resp = try sendAndRead(gpa, port, emb_req);
    defer gpa.free(emb_resp);
    try std.testing.expect(std.mem.startsWith(u8, emb_resp, "HTTP/1.1 200 OK"));
    try std.testing.expect(std.mem.indexOf(u8, emb_resp, "\"object\":\"embedding\"") != null);

    // 5. Cited hybrid RAG over the .zip inside --rag-dir finds semantic match with file:line citation
    const rag_body = "{\"query\":\"feline\",\"top_k\":2}";
    const rag_req = try std.fmt.allocPrint(gpa, "POST /zinc/rag/search HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ rag_body.len, rag_body });
    defer gpa.free(rag_req);
    const rag_resp = try sendAndRead(gpa, port, rag_req);
    defer gpa.free(rag_resp);
    try std.testing.expect(std.mem.startsWith(u8, rag_resp, "HTTP/1.1 200 OK"));
    try std.testing.expect(std.mem.indexOf(u8, rag_resp, "\"mode\":\"hybrid\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, rag_resp, "docs.zip/notes/animals.txt:1-3") != null);

    passed = true;
}
