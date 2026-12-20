//! Slash commands: parsing and Tab completion.
const std = @import("std");
const think_level = @import("../../tok/think_level.zig");

pub const Think = union(enum) { show, hide, level: think_level.Level };

pub const Cmd = union(enum) {
    help,
    clear,
    system: []const u8, // empty: show it; `-`: drop it
    think: ?Think, // null: show the setting
    temp: f32,
    top_p: f32,
    top_k: u32,
    presence: f32,
    frequency: f32,
    repetition: f32,
    seed: ?u64, // null: fresh randomness every reply
    max: ?usize,
    image: []const u8,
    save: []const u8,
    load: []const u8,
    stats,
    retry,
    undo,
    model,
    history: []const u8, // empty: list; N or an id: continue it
    instructions,
    exit,
    /// carry on with a reply cut at its budget
    cont,
    /// "Answer now": close a running reply's thinking at once (a key during it; see /help)
    now,
    /// a malformed or unknown command, with what to say
    bad: []const u8,
};

pub const names = [_][]const u8{
    "/help",     "/clear",     "/system",     "/think",        "/temp", "/top_p", "/top_k",
    "/presence", "/frequency", "/repetition", "/image",        "/save", "/load",  "/stats",
    "/retry",    "/undo",      "/model",      "/history",      "/exit", "/seed",  "/max",
    "/quit",     "/continue",  "/now",        "/instructions",
};

/// One-line description per name (name -> description), for completion listings.
/// A table, not a positional zip: adding a name elsewhere cannot drift these.
pub const descriptions = [_]struct { name: []const u8, desc: []const u8 }{
    .{ .name = "/help", .desc = "this list" },
    .{ .name = "/clear", .desc = "start a new conversation" },
    .{ .name = "/system", .desc = "show or set the system prompt" },
    .{ .name = "/think", .desc = "thinking budget or show/hide" },
    .{ .name = "/temp", .desc = "sampling temperature" },
    .{ .name = "/top_p", .desc = "top-p" },
    .{ .name = "/top_k", .desc = "top-k" },
    .{ .name = "/presence", .desc = "anti-repetition presence penalty" },
    .{ .name = "/frequency", .desc = "anti-repetition frequency penalty" },
    .{ .name = "/repetition", .desc = "repetition penalty (1: off)" },
    .{ .name = "/seed", .desc = "seed" },
    .{ .name = "/max", .desc = "answer length limit" },
    .{ .name = "/image", .desc = "attach an image to the next message" },
    .{ .name = "/save", .desc = "save the conversation as JSON" },
    .{ .name = "/load", .desc = "load a saved conversation" },
    .{ .name = "/stats", .desc = "last reply and session counters" },
    .{ .name = "/retry", .desc = "sample the last reply again" },
    .{ .name = "/undo", .desc = "drop the last exchange" },
    .{ .name = "/model", .desc = "model, experts, placement, context" },
    .{ .name = "/history", .desc = "saved conversations" },
    .{ .name = "/exit", .desc = "quit" },
    .{ .name = "/quit", .desc = "quit" },
    .{ .name = "/continue", .desc = "carry on a reply cut at /max" },
    .{ .name = "/now", .desc = "answer now: end the thinking at once" },
    .{ .name = "/instructions", .desc = "the AGENTS.md/CLAUDE.md files loaded at start" },
};

pub fn describe(name: []const u8) []const u8 {
    for (descriptions) |d| if (std.mem.eql(u8, d.name, name)) return d.desc;
    return "";
}

pub const help =
    \\  /help                 this list
    \\  /clear                start a new conversation
    \\  /system <text>        set the system prompt (no text: show it; /system - drops it)
    \\  /think auto|off|low|medium|high|xhigh|N   thinking budget in tokens (low 512,
    \\                        medium 2K, high 8K, xhigh 32K; auto: by the message)
    \\  /think show|hide      the thinking as it streams, or one summary line
    \\  /temp <t>  /top_p <p>  /top_k <k>   sampling (temp 0: greedy)
    \\  /presence <p>  /frequency <p>  /repetition <r>   anti-repetition penalties
    \\                        (presence/frequency -2..2, repetition 0..2, 1: off)
    \\  /seed <n>|random      seed each reply (random: fresh entropy)
    \\  /max <tokens>|auto    answer length limit (auto: 32K or more, as the context allows)
    \\  /continue             carry on with a reply cut at /max (or type: continue)
    \\  /now                  answer now: end a running reply's thinking and answer with what it has
    \\                        (during a reply: Ctrl+A, or type /now and Enter)
    \\  /image <path>         attach a PNG or JPEG to the next message
    \\  /save <file>  /load <file>   conversation as JSON (an OpenAI chat request)
    \\  /stats                last reply and session counters
    \\  /retry                sample the last reply again
    \\  /undo                 drop the last exchange
    \\  /model info           model, experts, placement, context
    \\  /history [N|id]       saved conversations; N or an id continues one
    \\  /instructions         the AGENTS.md/CLAUDE.md files loaded at start (docs/16)
    \\  /exit                 quit (also Ctrl+D)
    \\  keys: Shift+Enter, Alt+Enter, Ctrl+J or a trailing \ for a new line; Ctrl+C or Esc stops a reply
    \\        or clears the line (twice at an empty prompt quits); Ctrl+A answers now; Up/Down history, Ctrl+R searches it,
    \\        Ctrl+O shows the last tool call in full; Tab completes commands and @files; //text sends a line starting with /
    \\
;

/// Null when `line` is a message (`//x` is the message `/x`).
pub fn parse(line: []const u8) ?Cmd {
    const t = std.mem.trim(u8, line, " \t\r\n");
    if (t.len < 2 or t[0] != '/' or t[1] == '/') return null;
    const sp = std.mem.indexOfAny(u8, t, " \t") orelse t.len;
    const name = t[1..sp];
    const arg = std.mem.trim(u8, t[sp..], " \t");
    const eq = struct {
        fn f(a: []const u8, b: []const u8) bool {
            return std.mem.eql(u8, a, b);
        }
    }.f;
    if (eq(name, "help") or eq(name, "?")) return .help;
    if (eq(name, "clear") or eq(name, "new")) return .clear;
    if (eq(name, "system")) return .{ .system = arg };
    if (eq(name, "think")) {
        if (arg.len == 0) return .{ .think = null };
        if (eq(arg, "show")) return .{ .think = .show };
        if (eq(arg, "hide")) return .{ .think = .hide };
        return .{ .think = .{ .level = think_level.parse(arg) orelse return .{ .bad = "/think auto|off|low|medium|high|xhigh|<tokens>|show|hide" } } };
    }
    if (eq(name, "temp")) return .{ .temp = num(f32, arg, 0, 5) orelse return .{ .bad = "/temp <0..5>" } };
    if (eq(name, "top_p")) return .{ .top_p = num(f32, arg, 0, 1) orelse return .{ .bad = "/top_p <0..1>" } };
    if (eq(name, "top_k")) return .{ .top_k = num(u32, arg, 0, 1 << 20) orelse return .{ .bad = "/top_k <n> (0: off)" } };
    if (eq(name, "presence")) return .{ .presence = num(f32, arg, -2, 2) orelse return .{ .bad = "/presence <-2..2>" } };
    if (eq(name, "frequency")) return .{ .frequency = num(f32, arg, -2, 2) orelse return .{ .bad = "/frequency <-2..2>" } };
    if (eq(name, "repetition")) return .{ .repetition = num(f32, arg, 0, 2) orelse return .{ .bad = "/repetition <0..2> (1: off)" } };
    if (eq(name, "seed")) {
        if (eq(arg, "random") or eq(arg, "off")) return .{ .seed = null };
        return .{ .seed = num(u64, arg, 0, std.math.maxInt(u64)) orelse return .{ .bad = "/seed <n>|random" } };
    }
    if (eq(name, "max")) return .{ .max = if (arg.len == 0) null else if (eq(arg, "auto")) 0 else num(usize, arg, 1, 1 << 24) orelse return .{ .bad = "/max <tokens>|auto" } };
    if (eq(name, "continue")) return .cont;
    if (eq(name, "now")) return .now;
    if (eq(name, "image")) return if (arg.len > 0) .{ .image = arg } else .{ .bad = "/image <path to a PNG or JPEG>" };
    if (eq(name, "save")) return if (arg.len > 0) .{ .save = arg } else .{ .bad = "/save <file>" };
    if (eq(name, "load")) return if (arg.len > 0) .{ .load = arg } else .{ .bad = "/load <file>" };
    if (eq(name, "stats")) return .stats;
    if (eq(name, "retry") or eq(name, "regen")) return .retry;
    if (eq(name, "undo")) return .undo;
    if (eq(name, "model")) return .model;
    if (eq(name, "history")) return .{ .history = arg };
    if (eq(name, "instructions")) return .instructions;
    if (eq(name, "exit") or eq(name, "quit") or eq(name, "q")) return .exit;
    return .{ .bad = "unknown command; /help lists them" };
}

fn num(comptime T: type, s: []const u8, lo: T, hi: T) ?T {
    const v = switch (@typeInfo(T)) {
        .float => std.fmt.parseFloat(T, s) catch return null,
        else => std.fmt.parseInt(T, s, 10) catch return null,
    };
    if (!(v >= lo and v <= hi)) return null; // false for NaN too
    return v;
}

const think_args = [_][]const u8{ "auto", "off", "low", "medium", "high", "xhigh", "show", "hide" };

/// Tab on `line`: the completed line (in `buf`), or null with the candidates in `list`
/// when there are several (and no longer common prefix).
pub fn complete(line: []const u8, buf: []u8, list: *std.ArrayList([]const u8), a: std.mem.Allocator) !?[]const u8 {
    list.clearRetainingCapacity();
    if (line.len == 0 or line[0] != '/') return null;
    const sp = std.mem.indexOfScalar(u8, line, ' ');
    const word = if (sp) |s| line[s + 1 ..] else line;
    const pool: []const []const u8 = if (sp == null) &names else if (std.mem.startsWith(u8, line, "/think ")) &think_args else if (std.mem.startsWith(u8, line, "/model ")) &.{"info"} else return null;
    for (pool) |n| if (std.mem.startsWith(u8, n, word)) try list.append(a, n);
    if (list.items.len == 0) return null;
    var common = list.items[0];
    for (list.items[1..]) |n| {
        var k: usize = 0;
        while (k < common.len and k < n.len and common[k] == n[k]) k += 1;
        common = common[0..k];
    }
    const head = line[0 .. line.len - word.len];
    const tail = if (list.items.len == 1) " " else "";
    if (list.items.len > 1 and common.len == word.len) return null;
    if (head.len + common.len + tail.len > buf.len) return null;
    list.clearRetainingCapacity();
    return try std.fmt.bufPrint(buf, "{s}{s}{s}", .{ head, common, tail });
}

test "describe is a name table: /now and sampling names resolve" {
    try std.testing.expectEqualStrings("answer now: end the thinking at once", describe("/now"));
    try std.testing.expectEqualStrings("sampling temperature", describe("/temp"));
    try std.testing.expectEqualStrings("the AGENTS.md/CLAUDE.md files loaded at start", describe("/instructions"));
    for (names) |n| try std.testing.expect(describe(n).len > 0);
    for (descriptions) |d| {
        try std.testing.expect(d.name.len > 0 and d.desc.len > 0);
    }
}

test "parsing commands and messages" {
    try std.testing.expect(parse("hello") == null);
    try std.testing.expect(parse("//etc/passwd") == null);
    try std.testing.expectEqual(@as(f32, 0.7), parse("/temp 0.7").?.temp);
    try std.testing.expect(parse("/temp hot").? == .bad);
    try std.testing.expectEqual(@as(usize, 512), parse(" /think low ").?.think.?.level.tokens);
    try std.testing.expectEqual(@as(usize, 3000), parse("/think 3000").?.think.?.level.tokens);
    try std.testing.expect(parse("/think show").?.think.? == .show);
    try std.testing.expect(parse("/think lots").? == .bad);
    try std.testing.expectEqual(@as(?usize, 0), parse("/max auto").?.max);
    try std.testing.expectEqual(@as(?usize, null), parse("/max").?.max);
    try std.testing.expect(parse("/continue").? == .cont);
    try std.testing.expect(parse("/now").? == .now);
    try std.testing.expectEqualStrings("be brief", parse("/system   be brief").?.system);
    try std.testing.expectEqual(@as(?u64, 42), parse("/seed 42").?.seed);
    try std.testing.expectEqual(@as(?u64, null), parse("/seed random").?.seed);
    try std.testing.expectEqualStrings("a b.png", parse("/image a b.png").?.image);
    try std.testing.expect(parse("/image").? == .bad);
    try std.testing.expect(parse("/frobnicate").? == .bad);
    try std.testing.expect(parse("/exit").? == .exit);
}

test "Tab completes commands and their arguments" {
    const a = std.testing.allocator;
    var list: std.ArrayList([]const u8) = .empty;
    defer list.deinit(a);
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("/retry ", (try complete("/ret", &buf, &list, a)).?);
    try std.testing.expectEqualStrings("/think hi", (try complete("/think h", &buf, &list, a)).?);
    try std.testing.expectEqualStrings("/think high ", (try complete("/think hig", &buf, &list, a)).?);
    try std.testing.expect((try complete("/", &buf, &list, a)) == null);
    try std.testing.expect((try complete("/s", &buf, &list, a)) == null);
    try std.testing.expectEqual(@as(usize, 4), list.items.len); // system seed save stats
}

test "NaN is not a valid sampling value" {
    try std.testing.expect(parse("/temp nan").? == .bad);
    try std.testing.expect(parse("/temp inf").? == .bad);
    try std.testing.expectEqual(@as(f32, 0.7), parse("/temp 0.7").?.temp);
}
