//! The conversation: system prompt, reasoning effort, turns. It renders to an OpenAI chat
//! request (what chat.encode reads, and what /save writes and /load reads back).
const std = @import("std");
const chat = @import("../../tok/chat.zig");
const think_level = @import("../../tok/think_level.zig");
const msgs_zig = @import("../../tok/chat_msgs.zig");

pub const Role = enum { user, assistant };

pub const Msg = struct {
    role: Role,
    content: []const u8,
    reasoning: []const u8 = "",
    image: ?[]const u8 = null, // base64
    mime: []const u8 = "image/png",
};

pub const Convo = struct {
    arena: std.heap.ArenaAllocator,
    msgs: std.ArrayList(Msg) = .empty,
    system: []const u8 = "",
    /// the thinking level (a budget; think_level.zig)
    think: think_level.Level = .auto,

    pub fn init(gpa: std.mem.Allocator) Convo {
        return .{ .arena = .init(gpa) };
    }

    pub fn deinit(c: *Convo) void {
        c.arena.deinit();
    }

    fn a(c: *Convo) std.mem.Allocator {
        return c.arena.allocator();
    }

    /// Drop the turns; the system prompt and effort stay.
    pub fn clear(c: *Convo) !void {
        var fresh: std.heap.ArenaAllocator = .init(c.arena.child_allocator);
        errdefer fresh.deinit();
        const sys = try fresh.allocator().dupe(u8, c.system);
        c.arena.deinit();
        c.arena = fresh;
        c.msgs = .empty;
        c.system = sys;
    }

    pub fn setSystem(c: *Convo, s: []const u8) !void {
        c.system = try c.a().dupe(u8, s);
    }

    pub fn add(c: *Convo, m: Msg) !void {
        var copy = m;
        copy.content = try c.a().dupe(u8, m.content);
        copy.reasoning = try c.a().dupe(u8, m.reasoning);
        if (m.image) |img| copy.image = try c.a().dupe(u8, img);
        copy.mime = try c.a().dupe(u8, m.mime);
        try c.msgs.append(c.a(), copy);
    }

    pub fn last(c: *const Convo) ?Msg {
        return if (c.msgs.items.len > 0) c.msgs.items[c.msgs.items.len - 1] else null;
    }

    pub fn pop(c: *Convo) ?Msg {
        return c.msgs.pop();
    }

    pub fn images(c: *const Convo) usize {
        var n: usize = 0;
        for (c.msgs.items) |m| n += @intFromBool(m.image != null);
        return n;
    }

    /// The template's mode: off, xhigh for the largest budgets, else high (the level is a
    /// budget: think_level.zig).
    pub fn effort(c: *const Convo) chat.Effort {
        return switch (c.think) {
            .off => .off,
            .auto => .high,
            .tokens => |n| if (n >= think_level.xhigh) .xhigh else .high,
        };
    }

    /// The level as reasoning_effort (with thinking_budget for a count) says it.
    pub fn effortName(e: chat.Effort) []const u8 {
        return switch (e) {
            .off => "none",
            .low => "low",
            .high => "high",
            .xhigh => "xhigh",
        };
    }

    /// The OpenAI chat request for the whole conversation.
    pub fn write(c: *const Convo, w: *std.Io.Writer) !void {
        var j: std.json.Stringify = .{ .writer = w, .options = .{ .whitespace = .indent_1 } };
        try j.beginObject();
        try j.objectField("reasoning_effort");
        try j.write(effortName(c.effort()));
        if (c.think == .tokens) {
            try j.objectField("thinking_budget");
            try j.write(c.think.tokens);
        }
        try j.objectField("messages");
        try j.beginArray();
        if (c.system.len > 0) {
            try j.beginObject();
            try j.objectField("role");
            try j.write("system");
            try j.objectField("content");
            try j.write(c.system);
            try j.endObject();
        }
        for (c.msgs.items) |m| {
            try j.beginObject();
            try j.objectField("role");
            try j.write(@tagName(m.role));
            try j.objectField("content");
            if (m.image) |img| {
                try j.beginArray();
                try j.beginObject();
                try j.objectField("type");
                try j.write("image_url");
                try j.objectField("image_url");
                try j.beginObject();
                try j.objectField("url");
                try j.beginWriteRaw();
                try w.writeAll("\"data:");
                for (m.mime) |ch| try w.writeByte(if (std.ascii.isAlphanumeric(ch) or ch == '/' or ch == '+' or ch == '.' or ch == '-') ch else '_');
                try w.writeAll(";base64,");
                for (img) |ch| if (std.ascii.isAlphanumeric(ch) or ch == '+' or ch == '/' or ch == '=') try w.writeByte(ch); // a loaded file's text must not break out of the JSON string
                try w.writeByte('"');
                j.endWriteRaw();
                try j.endObject();
                try j.endObject();
                try j.beginObject();
                try j.objectField("type");
                try j.write("text");
                try j.objectField("text");
                try j.write(m.content);
                try j.endObject();
                try j.endArray();
            } else try j.write(m.content);
            if (m.role == .assistant and m.reasoning.len > 0) {
                try j.objectField("reasoning_content");
                try j.write(m.reasoning);
            }
            try j.endObject();
        }
        try j.endArray();
        try j.endObject();
    }

    pub fn toJson(c: *const Convo, gpa: std.mem.Allocator) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(gpa);
        errdefer out.deinit();
        try c.write(&out.writer);
        return out.toOwnedSlice();
    }

    /// Replace the conversation with a saved one (an OpenAI chat request).
    pub fn load(c: *Convo, json: []const u8) !void {
        var next = Convo.init(c.arena.child_allocator);
        errdefer next.deinit();
        const na = next.a();
        const root = std.json.parseFromSliceLeaky(std.json.Value, na, json, .{}) catch return error.InvalidConversation;
        if (root != .object) return error.InvalidConversation;
        next.think = levelOf(root.object);
        const msgs = root.object.get("messages") orelse return error.InvalidConversation;
        if (msgs != .array) return error.InvalidConversation;
        for (msgs.array.items) |mv| {
            if (mv != .object) return error.InvalidConversation;
            const o = mv.object;
            const role = str(o, "role") orelse return error.InvalidConversation;
            var m: Msg = .{ .role = .user, .content = "" };
            if (o.get("content")) |cv| {
                // every text part, in order (a saved file may carry several)
                m.content = try msgs_zig.flattenText(na, cv);
                if (cv == .array) for (cv.array.items) |p| {
                    if (p != .object) continue;
                    const iu = p.object.get("image_url") orelse continue;
                    const url = if (iu == .object) str(iu.object, "url") orelse continue else if (iu == .string) iu.string else continue;
                    const comma = std.mem.indexOfScalar(u8, url, ',') orelse continue;
                    if (!std.mem.startsWith(u8, url, "data:")) continue;
                    m.image = url[comma + 1 ..];
                    m.mime = url[5 .. std.mem.indexOfScalar(u8, url, ';') orelse comma];
                };
            }
            if (std.mem.eql(u8, role, "system")) {
                next.system = m.content;
                continue;
            }
            m.role = std.meta.stringToEnum(Role, role) orelse return error.InvalidConversation;
            m.reasoning = str(o, "reasoning_content") orelse "";
            try next.msgs.append(na, m);
        }
        c.arena.deinit();
        c.* = next;
    }

    /// What `write` wrote: thinking_budget, else the effort ("high": auto, the default).
    fn levelOf(o: std.json.ObjectMap) think_level.Level {
        if (o.get("thinking_budget")) |v| if (v == .integer) return if (v.integer <= 0) .off else .{ .tokens = @intCast(v.integer) };
        const e = str(o, "reasoning_effort") orelse return .auto;
        if (std.mem.eql(u8, e, "high")) return .auto;
        return think_level.parse(e) orelse .auto;
    }

    fn str(o: std.json.ObjectMap, k: []const u8) ?[]const u8 {
        const v = o.get(k) orelse return null;
        return if (v == .string) v.string else null;
    }
};

/// "image/png" or "image/jpeg" from the file's first bytes; null for anything else.
pub fn imageMime(bytes: []const u8) ?[]const u8 {
    if (std.mem.startsWith(u8, bytes, "\x89PNG\r\n\x1a\n")) return "image/png";
    if (std.mem.startsWith(u8, bytes, "\xff\xd8\xff")) return "image/jpeg";
    return null;
}

test "save and load round trip, and the body chat.encode reads" {
    const gpa = std.testing.allocator;
    var c = Convo.init(gpa);
    defer c.deinit();
    try c.setSystem("Be \"brief\".");
    c.think = .{ .tokens = 700 };
    try c.add(.{ .role = .user, .content = "what is this? 日本", .image = "QUJD" });
    try c.add(.{ .role = .assistant, .content = "A **cat**.", .reasoning = "looks\nfeline" });
    try c.add(.{ .role = .user, .content = "thanks" });
    const json = try c.toJson(gpa);
    defer gpa.free(json);

    var d = Convo.init(gpa);
    defer d.deinit();
    try d.load(json);
    const again = try d.toJson(gpa);
    defer gpa.free(again);
    try std.testing.expectEqualStrings(json, again);
    try std.testing.expectEqual(@as(usize, 700), d.think.tokens);
    try std.testing.expectEqualStrings("QUJD", d.msgs.items[0].image.?);
    try std.testing.expectEqualStrings("image/png", d.msgs.items[0].mime);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const p = try chat.encode(arena.allocator(), .openai, json, .{});
    try std.testing.expectEqual(@as(usize, 1), p.images.len);
    const t = try p.text(arena.allocator());
    try std.testing.expect(std.mem.indexOf(u8, t, "<|im_start|>system\nBe \"brief\".<|im_end|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, t, "<think>looks\nfeline</think>A **cat**.<|im_end|>") != null);
    try std.testing.expect(std.mem.endsWith(u8, t, "thanks<|im_end|>\n<|im_start|>assistant\n<think>"));

    try d.clear();
    try std.testing.expectEqual(@as(usize, 0), d.msgs.items.len);
    try std.testing.expectEqualStrings("Be \"brief\".", d.system);
    try std.testing.expectError(error.InvalidConversation, d.load("[1]"));
}

test "a loaded image's mime and payload cannot break out of the JSON string" {
    const gpa = std.testing.allocator;
    var c = Convo.init(gpa);
    defer c.deinit();
    try c.add(.{ .role = .user, .content = "x", .image = "QUJD\"},{\"type\":\"text\",\"text\":\"pwned", .mime = "image/png\"x" });
    const json = try c.toJson(gpa);
    defer gpa.free(json);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const v = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), json, .{});
    const content = v.object.get("messages").?.array.items[0].object.get("content").?.array;
    try std.testing.expectEqual(@as(usize, 2), content.items.len); // the image part and the text, nothing injected
    try std.testing.expectEqualStrings("x", content.items[1].object.get("text").?.string);
}
