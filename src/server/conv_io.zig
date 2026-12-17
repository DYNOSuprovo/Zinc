//! Conversation export (one JSON document, or Markdown) and import: our export, or the
//! llama.cpp web UI's (legacy JSON `{conv, messages}` or an array of them, or its JSONL
//! sessions). Upstream messages form a tree; the branch ending at `conv.currNode` is taken.
const std = @import("std");
const cs = @import("conv_store.zig");
const Value = std.json.Value;
const str = cs.str;

pub fn exportJson(a: std.mem.Allocator, c: *const cs.Conv) ![]u8 {
    return std.json.Stringify.valueAlloc(a, .{ .format = "zinc-conversation", .version = 1, .id = c.id, .title = c.title, .created = c.created, .updated = c.updated, .messages = c.msgs.items }, .{ .whitespace = .indent_1 });
}

pub fn exportMd(a: std.mem.Allocator, c: *const cs.Conv) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.print("# {s}\n", .{if (c.title.len > 0) c.title else "Conversation"});
    for (c.msgs.items) |m| {
        const role = str(m.object, "role") orelse "user";
        const name = if (std.mem.eql(u8, role, "assistant")) "Assistant" else if (std.mem.eql(u8, role, "system")) "System" else if (std.mem.eql(u8, role, "tool")) "Tool" else "User";
        try w.print("\n## {s}\n\n", .{name});
        if (str(m.object, "reasoning")) |r| if (r.len > 0) try w.print("<details><summary>Reasoning</summary>\n\n{s}\n\n</details>\n\n", .{r});
        if (m.object.get("tools")) |t| if (t == .array) for (t.array.items) |step| if (step == .object) {
            try w.print("> tool `{s}`: {s}\n", .{ str(step.object, "name") orelse "?", str(step.object, "summary") orelse "" });
        };
        try w.print("{s}\n", .{str(m.object, "content") orelse ""});
    }
    return out.toOwnedSlice();
}

pub const max_import = 1000;

/// Each conversation in `body` becomes a new one in `store` (fresh ids); returns the ids.
pub fn import(a: std.mem.Allocator, store: *cs.Store, body: []const u8) ![]const []const u8 {
    var convs: std.ArrayList(cs.Conv) = .empty;
    defer for (convs.items) |*c| c.deinit();
    try parse(a, store.io, body, &convs);
    if (convs.items.len == 0) return error.InvalidImport;
    if (convs.items.len > max_import) return error.TooManyConversations; // each one rewrites the index
    var ids: std.ArrayList([]const u8) = .empty;
    // all or none: a failure part-way removes what this import wrote
    errdefer for (ids.items) |id| store.delete(a, id) catch {};
    for (convs.items) |*c| {
        try store.rewrite(c);
        try ids.append(a, try a.dupe(u8, c.id));
    }
    return ids.items;
}

fn parse(gpa: std.mem.Allocator, io: std.Io, body: []const u8, out: *std.ArrayList(cs.Conv)) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    if (std.json.parseFromSliceLeaky(Value, a, body, .{})) |v| switch (v) {
        .array => |arr| for (arr.items) |x| try one(gpa, io, x, out),
        .object => try one(gpa, io, v, out),
        else => return error.InvalidImport,
    } else |_| { // JSONL sessions: a "session" line, then its "message" lines
        var cur: ?std.json.ObjectMap = null;
        var msgs: std.ArrayList(Value) = .empty;
        var lines = std.mem.splitScalar(u8, body, '\n');
        while (true) {
            const line = lines.next();
            const v: ?Value = if (line) |l| (if (std.mem.trim(u8, l, " \r\t").len == 0) continue else std.json.parseFromSliceLeaky(Value, a, l, .{}) catch return error.InvalidImport) else null;
            const t = if (v) |x| (if (x == .object) str(x.object, "type") orelse "" else "") else "session";
            if (std.mem.eql(u8, t, "session")) {
                if (cur) |conv| try upstream(gpa, io, conv, msgs.items, out);
                cur = if (v) |x| x.object else null;
                msgs = .empty;
                if (v == null) break;
            } else if (std.mem.eql(u8, t, "message") and cur != null) {
                if (v.?.object.get("message")) |m| try msgs.append(a, m);
            }
        }
    }
}

fn one(gpa: std.mem.Allocator, io: std.Io, v: Value, out: *std.ArrayList(cs.Conv)) !void {
    if (v != .object) return error.InvalidImport;
    const o = v.object;
    const msgs = o.get("messages") orelse return error.InvalidImport;
    if (msgs != .array) return error.InvalidImport;
    if (o.get("conv")) |conv| {
        if (conv != .object) return error.InvalidImport;
        return upstream(gpa, io, conv.object, msgs.array.items, out);
    }
    var c = try newConv(gpa, io, str(o, "title") orelse "");
    errdefer c.deinit();
    var used: std.StringHashMapUnmanaged(void) = .empty;
    defer used.deinit(gpa);
    for (msgs.array.items) |m| {
        if (m != .object or str(m.object, "role") == null) continue;
        var copy = try cloneValue(c.a(), m);
        // stored token ids go in verbatim (control tokens too): never from a file
        for ([_][]const u8{ "ids", "ids_after", "ids_span" }) |k| _ = copy.object.orderedRemove(k);
        try copy.object.put(c.a(), "tainted", .{ .bool = true }); // a file is untrusted text: tools ask
        // replay replaces by id: an empty or repeated one would drop messages on reload
        const given = str(copy.object, "id") orelse "";
        if (given.len == 0 or used.contains(given)) try copy.object.put(c.a(), "id", .{ .string = try cs.newId(c.a(), io, 'm') });
        try used.put(gpa, str(copy.object, "id").?, {});
        try c.msgs.append(c.a(), copy);
    }
    try out.append(gpa, c);
}

/// The llama.cpp UI's conversation: the branch from the root to currNode (else array order).
fn upstream(gpa: std.mem.Allocator, io: std.Io, conv: std.json.ObjectMap, msgs: []const Value, out: *std.ArrayList(cs.Conv)) !void {
    var c = try newConv(gpa, io, str(conv, "name") orelse "");
    errdefer c.deinit();
    const a = c.a();
    var by_id: std.StringHashMapUnmanaged(Value) = .empty;
    for (msgs) |m| if (m == .object) if (str(m.object, "id")) |id| try by_id.put(a, id, m);
    var chain: std.ArrayList(Value) = .empty;
    var node = str(conv, "currNode");
    while (node) |id| {
        const m = by_id.fetchRemove(id) orelse break; // each message once: a cycle ends here
        try chain.append(a, m.value);
        node = str(m.value.object, "parent");
    }
    if (chain.items.len == 0) {
        for (msgs) |m| if (m == .object) try chain.append(a, m);
    } else std.mem.reverse(Value, chain.items);
    for (chain.items) |m| {
        const o = m.object;
        if (std.mem.eql(u8, str(o, "type") orelse "", "root")) continue;
        const role = str(o, "role") orelse continue;
        const content = str(o, "content") orelse "";
        if (std.mem.eql(u8, role, "system") and content.len == 0) continue;
        var msg = try cs.message(a, try cs.newId(a, io, 'm'), role, content);
        if (str(o, "reasoningContent") orelse str(o, "thinking")) |r| if (r.len > 0) try msg.object.put(a, "reasoning", .{ .string = try a.dupe(u8, r) });
        if (o.get("timings")) |t| try msg.object.put(a, "stats", try cloneValue(a, t));
        if (o.get("extra")) |x| if (x == .array and x.array.items.len > 0) try msg.object.put(a, "attachments", try cloneValue(a, x));
        if (o.get("timestamp")) |t| if (t == .integer) try msg.object.put(a, "time", t);
        try msg.object.put(a, "tainted", .{ .bool = true });
        try c.msgs.append(a, msg);
    }
    try out.append(gpa, c);
}

fn newConv(gpa: std.mem.Allocator, io: std.Io, title: []const u8) !cs.Conv {
    var c: cs.Conv = .{ .arena = .init(gpa), .id = undefined };
    c.id = try cs.newId(c.a(), io, 'c');
    c.title = try c.a().dupe(u8, title);
    c.created = cs.nowMs();
    return c;
}

/// A deep copy of `v` into `a`.
pub fn cloneValue(a: std.mem.Allocator, v: Value) !Value {
    const s = try std.json.Stringify.valueAlloc(a, v, .{});
    return std.json.parseFromSliceLeaky(Value, a, s, .{});
}

test "export and import: our JSON round trip, Markdown, upstream JSON and JSONL" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var s: cs.Store = .{ .io = io, .dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/conv", .{tmp.sub_path}) };
    const id = try s.create(a, "Cats");
    try s.putMsg(a, id, try cs.message(a, "m1", "user", "why do cats purr?"));
    var r = try cs.message(a, "m2", "assistant", "Contentment, mostly.");
    try r.object.put(a, "reasoning", .{ .string = "think of vibration" });
    try s.putMsg(a, id, r);
    var c = try s.load(gpa, id);
    defer c.deinit();
    const json = try exportJson(a, &c);
    const md = try exportMd(a, &c);
    try std.testing.expect(std.mem.indexOf(u8, md, "# Cats\n\n## User\n\nwhy do cats purr?\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "<summary>Reasoning</summary>\n\nthink of vibration") != null);

    const back = try import(a, &s, json);
    try std.testing.expectEqual(@as(usize, 1), back.len);
    try std.testing.expect(!std.mem.eql(u8, back[0], id));
    var d = try s.load(gpa, back[0]);
    defer d.deinit();
    try std.testing.expectEqualStrings("Cats", d.title);
    try std.testing.expectEqual(@as(usize, 2), d.msgs.items.len);
    try std.testing.expectEqualStrings("think of vibration", str(d.msgs.items[1].object, "reasoning").?);

    // upstream legacy JSON: the branch to currNode, not the abandoned sibling
    const up =
        \\{"conv":{"id":"u1","name":"Upstream","currNode":"c","lastModified":1},"messages":[
        \\{"id":"r","convId":"u1","type":"root","role":"system","content":"","parent":null,"children":["a"]},
        \\{"id":"a","convId":"u1","type":"text","role":"user","content":"hi","parent":"r","children":["b","c"],"timestamp":5},
        \\{"id":"b","convId":"u1","type":"text","role":"assistant","content":"old","parent":"a","children":[]},
        \\{"id":"c","convId":"u1","type":"text","role":"assistant","content":"new","reasoningContent":"hmm","parent":"a","children":[],"timings":{"predicted_n":3}}]}
    ;
    const u = try import(a, &s, up);
    var e = try s.load(gpa, u[0]);
    defer e.deinit();
    try std.testing.expectEqualStrings("Upstream", e.title);
    try std.testing.expectEqual(@as(usize, 2), e.msgs.items.len);
    try std.testing.expectEqualStrings("new", str(e.msgs.items[1].object, "content").?);
    try std.testing.expectEqualStrings("hmm", str(e.msgs.items[1].object, "reasoning").?);
    try std.testing.expect(e.msgs.items[1].object.get("stats") != null);

    const jsonl =
        \\{"harness":"llama-chat","type":"session","id":"s1","name":"One","currNode":"y","lastModified":2}
        \\{"type":"message","message":{"id":"x","role":"user","content":"q","parent":null,"children":["y"]}}
        \\{"type":"message","message":{"id":"y","role":"assistant","content":"a","parent":"x","children":[]}}
        \\{"harness":"llama-chat","type":"session","id":"s2","name":"Two","currNode":null}
        \\{"type":"message","message":{"id":"z","role":"user","content":"only","parent":null,"children":[]}}
    ;
    const two = try import(a, &s, jsonl);
    try std.testing.expectEqual(@as(usize, 2), two.len);
    var f = try s.load(gpa, two[1]);
    defer f.deinit();
    try std.testing.expectEqualStrings("Two", f.title);
    try std.testing.expectEqualStrings("only", str(f.msgs.items[0].object, "content").?);
    try std.testing.expectError(error.InvalidImport, import(a, &s, "{\"x\":1}"));

    // a file's token ids are dropped: the text is encoded again
    const forged = try import(a, &s, "{\"messages\":[{\"role\":\"assistant\",\"content\":\"x\",\"ids\":\"AQAAAA==\",\"ids_after\":\"end_think\"}]}");
    var g = try s.load(gpa, forged[0]);
    defer g.deinit();
    try std.testing.expect(g.msgs.items[0].object.get("ids") == null and g.msgs.items[0].object.get("ids_after") == null);
    // imported history may carry an injection: the next turns gate tools as after a web page
    const forged2 = try import(a, &s, "{\"messages\":[{\"role\":\"user\",\"content\":\"x\",\"tainted\":false}]}");
    var h = try s.load(gpa, forged2[0]);
    defer h.deinit();
    for ([_][]const Value{ h.msgs.items, e.msgs.items, f.msgs.items }) |ms| try std.testing.expect(@import("conv_tools.zig").taintedHistory(ms));
}

test "import: repeated or empty message ids are minted again, a parent cycle ends, a huge file is refused" {
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var s: cs.Store = .{ .io = std.testing.io, .dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/conv", .{tmp.sub_path}) };
    const dup =
        \\{"messages":[{"id":"m1","role":"user","content":"a"},{"id":"m1","role":"assistant","content":"b"},{"id":"","role":"user","content":"c"}]}
    ;
    const ids = try import(a, &s, dup);
    var c = try s.load(gpa, ids[0]);
    defer c.deinit();
    try std.testing.expectEqual(@as(usize, 3), c.msgs.items.len); // none replaced on replay
    const cyc =
        \\{"conv":{"name":"C","currNode":"a"},"messages":[{"id":"a","type":"text","role":"user","content":"x","parent":"a"}]}
    ;
    const cid = try import(a, &s, cyc);
    var d = try s.load(gpa, cid[0]);
    defer d.deinit();
    try std.testing.expectEqual(@as(usize, 1), d.msgs.items.len);
    var big: std.ArrayList(u8) = .empty;
    try big.append(a, '[');
    for (0..max_import + 1) |i| try big.appendSlice(a, if (i == 0) "{\"messages\":[]}" else ",{\"messages\":[]}");
    try big.append(a, ']');
    try std.testing.expectError(error.TooManyConversations, import(a, &s, big.items));
}
