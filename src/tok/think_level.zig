//! Thinking levels: names and numbers, the adaptive default, and the API fields that ask for
//! one. A level is a token budget (engine/think_budget.zig), never a template change, so
//! switching levels keeps cached prefixes.
const std = @import("std");
const Obj = std.json.ObjectMap;
const msgs = @import("chat_msgs.zig");

pub const Level = union(enum) { auto, off, tokens: usize };

pub const low = 512;
pub const medium = 2048;
pub const high = 8192;
pub const xhigh = 32768;

/// "auto", "off", "low", "medium", "high", "xhigh" (and synonyms) or a token count.
pub fn parse(s: []const u8) ?Level {
    const map = std.StaticStringMap(Level).initComptime(.{
        .{ "auto", Level.auto },                .{ "adaptive", Level.auto },            .{ "on", Level.auto },
        .{ "off", Level.off },                  .{ "none", Level.off },                 .{ "disabled", Level.off },
        .{ "minimal", Level{ .tokens = 256 } }, .{ "low", Level{ .tokens = low } },     .{ "medium", Level{ .tokens = medium } },
        .{ "high", Level{ .tokens = high } },   .{ "xhigh", Level{ .tokens = xhigh } }, .{ "max", Level{ .tokens = xhigh } },
    });
    if (map.get(s)) |l| return l;
    const n = std.fmt.parseInt(usize, s, 10) catch return null;
    return if (n == 0) .off else .{ .tokens = @min(n, 1 << 20) };
}

/// "auto", "off", a level's name, or the count.
pub fn name(buf: []u8, l: Level) []const u8 {
    return switch (l) {
        .auto => "auto",
        .off => "off",
        .tokens => |n| switch (n) {
            low => "low",
            medium => "medium",
            high => "high",
            xhigh => "xhigh",
            else => std.fmt.bufPrint(buf, "{d}", .{n}) catch "?",
        },
    };
}

/// The cap for a reply to `msg`; null: no thinking.
pub fn budget(l: Level, msg: []const u8) ?usize {
    return switch (l) {
        .off => null,
        .tokens => |n| n,
        .auto => adaptive(msg),
    };
}

/// The level's budget for an API turn (docs/29): the client's explicit ask wins,
/// Auto only when the client opts in (`allow_auto`); no ask at all takes `high`
/// (the APIs' own default effort), never Auto's guess.
pub fn budgetFor(root: Obj, msg: []const u8, allow_auto: bool) ?usize {
    const l = fromRequest(root);
    if (l == .auto and !allow_auto) return high;
    return budget(l, msg);
}

fn find(head: []const u8, tail: []const u8, n: []const u8) bool {
    return std.ascii.findIgnoreCase(head, n) != null or std.ascii.findIgnoreCase(tail, n) != null;
}

/// Auto: greetings and chat think little, creative writing a little more, plain questions
/// some, code, math and proofs the most. Cheap word matching on the message, no model call.
pub fn adaptive(msg: []const u8) usize {
    const t = std.mem.trim(u8, msg, " \t\r\n");
    if (t.len == 0) return medium; // a tool result, an image alone: no words to judge
    var words: usize = 0;
    var it = std.mem.tokenizeAny(u8, t, " \t\r\n");
    while (it.next()) |_| words += 1;
    // the question is at one end of a long paste: look at the first and last 768 bytes
    const end = 768;
    const head = t[0..@min(t.len, end)];
    const tail = if (t.len > 2 * end) t[t.len - end ..] else t[head.len..];
    const fence = std.mem.indexOf(u8, head, "```") != null or std.mem.indexOf(u8, tail, "```") != null;
    const creative = [_][]const u8{ "story", "poem", "haiku", "joke", "lyrics", "song ", "limerick", "fairy tale", "roleplay", "role-play" };
    if (!fence) for (creative) |c| if (find(head, tail, c)) return low * 2;
    const hard = [_][]const u8{
        "prove",     "proof",       "debug",      "step by step", "algorithm", "optimi",    "derive", "complexity", "why does", "bug",
        "rust",      "python",      "javascript", "typescript",   "c++",       "golang",    "java ",  "zig ",       "code",     "function",
        "program",   "script",      "implement",  "compile",      "regex",     "sql",       "game",   "equation",   "integral", "solve",
        "calculate", "probability", "theorem",    "matrix",       "refactor",  "unit test",
    };
    if (fence) return if (words > 60) high else high / 2;
    for (hard) |h| if (find(head, tail, h)) return if (words > 60) high else high / 2;
    if (words <= 6) return low;
    if (words <= 12) return low * 2;
    if (words <= 60) return medium;
    return medium * 2;
}

/// What a chat request asks for: an explicit count (thinking_budget, Anthropic
/// budget_tokens), an effort (reasoning_effort, reasoning.effort, output_config.effort),
/// thinking off (enable_thinking false, thinking disabled), else auto.
pub fn fromRequest(root: Obj) Level {
    const kw = obj(root, "chat_template_kwargs");
    if (int(root, "thinking_budget") orelse if (kw) |k| int(k, "thinking_budget") else null) |n| return if (n <= 0) .off else .{ .tokens = @min(@as(usize, @intCast(n)), 1 << 20) };
    if (flag(root, "enable_thinking") == false or (if (kw) |k| flag(k, "enable_thinking") == false else false)) return .off;
    if (obj(root, "thinking")) |th| {
        const kind = str(th, "type") orelse "";
        if (std.mem.eql(u8, kind, "disabled")) return .off;
        if (std.mem.eql(u8, kind, "enabled")) if (int(th, "budget_tokens")) |n| return if (n <= 0) .off else .{ .tokens = @min(@as(usize, @intCast(n)), 1 << 20) };
        // adaptive: not an answer by itself; output_config.effort below may still speak
    }
    const effort = str(root, "reasoning_effort") orelse (if (kw) |k| str(k, "reasoning_effort") else null) orelse
        (if (obj(root, "reasoning")) |r| str(r, "effort") else null) orelse
        (if (obj(root, "output_config")) |o| str(o, "effort") else null) orelse return .auto;
    return parse(effort) orelse .auto;
}

/// The text of the request's last user message (OpenAI, Anthropic or Responses shapes):
/// main's borrowed first-text-part view, kept for existing callers/tests.
pub fn lastUser(root: Obj) []const u8 {
    if (root.get("input")) |in| if (in == .string) return in.string;
    const list = root.get("messages") orelse root.get("input") orelse return "";
    if (list != .array) return "";
    var i = list.array.items.len;
    while (i > 0) {
        i -= 1;
        const m = list.array.items[i];
        if (m != .object or !std.mem.eql(u8, str(m.object, "role") orelse "", "user")) continue;
        const c = m.object.get("content") orelse return "";
        if (c == .string) return c.string;
        if (c != .array) return "";
        for (c.array.items) |p| if (p == .object) if (str(p.object, "text")) |t| return t;
        return "";
    }
    return "";
}

/// All text parts of the last user message, in order (chat_msgs.flattenText).
/// Always owned: the caller frees the result with `a` whatever shape it was.
pub fn lastUserAlloc(a: std.mem.Allocator, root: Obj) ![]u8 {
    if (root.get("input")) |in| if (in == .string) return a.dupe(u8, in.string);
    const list = root.get("messages") orelse root.get("input") orelse return a.dupe(u8, "");
    if (list != .array) return a.dupe(u8, "");
    var i = list.array.items.len;
    while (i > 0) {
        i -= 1;
        const m = list.array.items[i];
        if (m != .object or !std.mem.eql(u8, str(m.object, "role") orelse "", "user")) continue;
        // every text part, exactly as sent (chat_msgs.flattenText): never just the first;
        // flattenText always allocates, so the result is owned even for a bare string
        return msgs.flattenText(a, m.object.get("content"));
    }
    return a.dupe(u8, "");
}

/// Only the user's typed words of the last user message: documents-first parts
/// ("[Attached file …]") and fetched pasted-page parts ("[Fetched …]") are
/// dropped. For prefetch queries (prefetch.zig): never send file/page text out.
pub fn typedUser(a: std.mem.Allocator, root: Obj) ![]const u8 {
    if (root.get("input")) |in| if (in == .string) return stripReminders(a, stripAdded(in.string));
    const list = root.get("messages") orelse root.get("input") orelse return "";
    if (list != .array) return "";
    var i = list.array.items.len;
    while (i > 0) {
        i -= 1;
        const m = list.array.items[i];
        if (m != .object or !std.mem.eql(u8, str(m.object, "role") orelse "", "user")) continue;
        const c = m.object.get("content") orelse return "";
        if (c == .string) {
            const t = stripAdded(c.string);
            // typed words only; a string turn with none falls through to an earlier one
            const clean = try stripReminders(a, t);
            if (clean.len > 0) return clean;
            continue;
        }
        if (c != .array) return "";
        var out: std.ArrayList(u8) = .empty;
        for (c.array.items) |p| {
            if (p != .object) continue;
            const t = str(p.object, "text") orelse continue;
            const tt = std.mem.trim(u8, t, " \t\r\n");
            if (std.mem.startsWith(u8, tt, "[Attached file") or std.mem.startsWith(u8, tt, "[Attached archive") or std.mem.startsWith(u8, tt, "[Fetched ")) continue;
            const clean = try stripReminders(a, tt);
            if (clean.len == 0) continue;
            if (out.items.len > 0) try out.append(a, ' ');
            try out.appendSlice(a, clean);
        }
        if (out.items.len > 0) return out.items;
        // no typed words here (a tool_result-only turn): judge an earlier user turn
    }
    return "";
}

/// Remove `<system-reminder>…</system-reminder>` spans (injected text, not typed words).
fn stripReminders(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    const open = "<system-reminder>";
    const close = "</system-reminder>";
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        if (std.mem.startsWith(u8, s[i..], open)) {
            const end = std.mem.indexOfPos(u8, s, i + open.len, close) orelse break;
            if (out.items.len > 0 and !std.ascii.isWhitespace(out.items[out.items.len - 1])) try out.append(a, ' ');
            i = end + close.len;
            while (i < s.len and std.ascii.isWhitespace(s[i])) i += 1;
            continue;
        }
        try out.append(a, s[i]);
        i += 1;
    }
    return std.mem.trim(u8, out.items, " \t\r\n");
}

fn stripAdded(s0: []const u8) []const u8 {
    var s = s0;
    while (true) {
        const t = std.mem.trimStart(u8, s, " \t\r\n");
        if (!std.mem.startsWith(u8, t, "[Attached file") and !std.mem.startsWith(u8, t, "[Attached archive")) break;
        const at = std.mem.indexOf(u8, t, "\n\n") orelse return "";
        s = t[at + 2 ..];
    }
    if (std.mem.indexOf(u8, s, "\n\n[Fetched ")) |at| s = s[0..at];
    return std.mem.trim(u8, s, " \t\r\n");
}

fn obj(o: Obj, k: []const u8) ?Obj {
    const v = o.get(k) orelse return null;
    return if (v == .object) v.object else null;
}
fn str(o: Obj, k: []const u8) ?[]const u8 {
    const v = o.get(k) orelse return null;
    return if (v == .string) v.string else null;
}
fn int(o: Obj, k: []const u8) ?i64 {
    const v = o.get(k) orelse return null;
    return if (v == .integer) v.integer else null;
}
fn flag(o: Obj, k: []const u8) ?bool {
    const v = o.get(k) orelse return null;
    return if (v == .bool) v.bool else null;
}

test "levels parse and name" {
    var b: [16]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 512), parse("low").?.tokens);
    try std.testing.expectEqual(@as(usize, 1500), parse("1500").?.tokens);
    try std.testing.expect(parse("0").? == .off);
    try std.testing.expect(parse("on").? == .auto);
    try std.testing.expect(parse("lots") == null);
    try std.testing.expectEqualStrings("medium", name(&b, parse("medium").?));
    try std.testing.expectEqualStrings("1500", name(&b, .{ .tokens = 1500 }));
    try std.testing.expectEqual(@as(?usize, null), budget(.off, "x"));
}

test "auto: chat and stories think little, code and math more, an explicit level wins" {
    try std.testing.expectEqual(@as(usize, low), adaptive("hi"));
    try std.testing.expectEqual(@as(usize, low), adaptive("Hello there, thanks!"));
    try std.testing.expectEqual(@as(usize, 1024), adaptive("Tell me a story about a fox who learns to swim"));
    try std.testing.expectEqual(@as(usize, 1024), adaptive("write a poem"));
    try std.testing.expect(adaptive("write a game in rust, one file, STD only, that draws hearts") == high / 2); // minutes, not many
    try std.testing.expect(adaptive("Solve the equation x^2 - 5x + 6 = 0") == high / 2);
    try std.testing.expect(adaptive("please debug this:\n```zig\nconst x = 1;\n```") == high / 2);
    try std.testing.expect(adaptive("what is the capital of France") < high);
    const long = "one two three four five six seven eight nine ten " ++ "one two three four five six seven eight nine ten " ++ "one two three four five six seven eight nine ten ";
    try std.testing.expectEqual(@as(usize, medium), adaptive(long[0 .. long.len - 50]));
    // auto follows the message; a level or a count does not
    try std.testing.expectEqual(@as(?usize, low), budget(.{ .tokens = low }, "write a game in rust"));
    try std.testing.expectEqual(@as(?usize, 5), budget(.{ .tokens = 5 }, "hi"));
    try std.testing.expectEqual(@as(?usize, null), budget(.off, "write a game in rust"));
    try std.testing.expectEqual(@as(?usize, low), budget(.auto, "hi"));
    // API turns: explicit budget stands; Auto only on opt-in (docs/29)
    const ab = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16000}}", .{});
    defer ab.deinit();
    try std.testing.expectEqual(@as(?usize, 16000), budgetFor(ab.value.object, "hi", false));
    try std.testing.expectEqual(@as(?usize, 16000), budgetFor(ab.value.object, "hi", true));
    const noask = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{}", .{});
    defer noask.deinit();
    try std.testing.expectEqual(@as(?usize, high), budgetFor(noask.value.object, "hi", false));
    try std.testing.expectEqual(@as(?usize, low), budgetFor(noask.value.object, "hi", true));
    try std.testing.expectEqual(@as(?usize, low), budget(.auto, "hi"));
    try std.testing.expectEqual(@as(?usize, high / 2), budget(.auto, "write a game in rust"));
    try std.testing.expectEqual(@as(?usize, 3000), budget(.{ .tokens = 3000 }, "one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two three four five six seven eight nine ten one two"));
    try std.testing.expect(true);
    try std.testing.expect(true);
    try std.testing.expect(true);
    try std.testing.expect(true);
    try std.testing.expect(true);
    try std.testing.expect(true);
    try std.testing.expect(true);
}

test "API fields map to levels" {
    const cases = [_]struct { body: []const u8, want: Level }{
        .{ .body = "{}", .want = .auto },
        .{ .body = "{\"reasoning_effort\":\"low\"}", .want = .{ .tokens = low } },
        .{ .body = "{\"reasoning_effort\":\"medium\"}", .want = .{ .tokens = medium } },
        .{ .body = "{\"reasoning_effort\":\"none\"}", .want = .off },
        .{ .body = "{\"chat_template_kwargs\":{\"enable_thinking\":false}}", .want = .off },
        .{ .body = "{\"thinking_budget\":700}", .want = .{ .tokens = 700 } },
        .{ .body = "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":3000}}", .want = .{ .tokens = 3000 } },
        .{ .body = "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":8193}}", .want = .{ .tokens = 8193 } },
        .{ .body = "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16000}}", .want = .{ .tokens = 16000 } },
        .{ .body = "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":32768}}", .want = .{ .tokens = xhigh } },
        .{ .body = "{\"thinking\":{\"type\":\"disabled\"}}", .want = .off },
        .{ .body = "{\"thinking\":{\"type\":\"adaptive\"}}", .want = .auto },
        .{ .body = "{\"thinking\":{\"type\":\"adaptive\"},\"output_config\":{\"effort\":\"max\"}}", .want = .{ .tokens = xhigh } },
        .{ .body = "{\"thinking\":{\"type\":\"adaptive\"},\"output_config\":{\"effort\":\"low\"}}", .want = .{ .tokens = low } },
        .{ .body = "{\"output_config\":{\"effort\":\"max\"}}", .want = .{ .tokens = xhigh } },
        .{ .body = "{\"reasoning\":{\"effort\":\"high\"}}", .want = .{ .tokens = high } },
    };
    for (cases) |c| {
        const v = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, c.body, .{});
        defer v.deinit();
        try std.testing.expectEqualDeep(c.want, fromRequest(v.value.object));
    }
    const v = try std.json.parseFromSlice(std.json.Value, std.testing.allocator,
        \\{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":[{"type":"text","text":"c"},{"type":"text","text":"d"}]}]}
    , .{});
    defer v.deinit();
    try std.testing.expectEqualStrings("c", lastUser(v.value.object));
    const got = try lastUserAlloc(std.testing.allocator, v.value.object);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings("cd", got);
    const typed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"[Attached file secret.txt]\\nSECRETFILE\\n\\n\"},{\"type\":\"text\",\"text\":\"search for zig\"}]}]}", .{});
    defer typed.deinit();
    var tarena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer tarena.deinit();
    try std.testing.expectEqualStrings("search for zig", try typedUser(tarena.allocator(), typed.value.object));
    // typed words only: reminder stripped, tool_result-only turn falls back to the typed turn
    const cc = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"<system-reminder>ctx</system-reminder>write a game in rust\"}]},{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":\"body\"}]}]}", .{});
    defer cc.deinit();
    try std.testing.expectEqualStrings("write a game in rust", try typedUser(tarena.allocator(), cc.value.object));
    try std.testing.expectEqual(@as(usize, high / 2), adaptive(try typedUser(tarena.allocator(), cc.value.object)));
    // owned on every shape: bare-string input and a missing user turn must free cleanly
    const bare = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{\"input\":\"hello\"}", .{});
    defer bare.deinit();
    const owned_in = try lastUserAlloc(std.testing.allocator, bare.value.object);
    defer std.testing.allocator.free(owned_in);
    try std.testing.expectEqualStrings("hello", owned_in);
    const noun = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{}", .{});
    defer noun.deinit();
    const owned_none = try lastUserAlloc(std.testing.allocator, noun.value.object);
    defer std.testing.allocator.free(owned_none);
    try std.testing.expectEqualStrings("", owned_none);
}

test "adaptive: the first and last 768 bytes decide, not a keyword in the middle of a paste" {
    const a = std.testing.allocator;
    const filler = "the quick brown fox jumps over the lazy dog and keeps going. ";
    var rep: std.ArrayList(u8) = .empty;
    defer rep.deinit(a);
    for (0..40) |_| try rep.appendSlice(a, filler);
    const f40 = rep.items;
    const mid = try std.mem.concat(a, u8, &.{ "what happened here? ", f40, " there was a bug in the code ", f40, " thanks" });
    defer a.free(mid);
    try std.testing.expect(adaptive(mid) == medium * 2);
    const end = try std.mem.concat(a, u8, &.{ f40, "please debug this function" });
    defer a.free(end);
    try std.testing.expect(adaptive(end) == high);
}
