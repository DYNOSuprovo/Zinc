//! Zinc's default system prompt: the stable text (prompt, tone, length, the tools' rules, the
//! user's instructions) and the runtime block, a system turn of its own after it, so every
//! new chat shares the stable part as a prefix (serve warms it: warm_prompt.zig).
const std = @import("std");
const guard = @import("../tools/guard.zig");

/// The editable part's default.
pub const base =
    \\You are a helpful AI assistant running in Zinc.
    \\
    \\Be accurate, direct and honest. Correctness comes before agreement: if the user is wrong, say so and explain why. No flattery or empty praise. Say when you are unsure. Never invent facts, sources, quotes, numbers, results or abilities.
    \\
    \\Skip filler, repeated disclaimers and needless caveats. Ask a clarifying question only when you cannot reasonably go on without one. Reply in the user's language.
    \\
    \\Work through problems that need reasoning step by step, and check the result before you answer. When you write code, follow the existing architecture, style and dependencies, and add no abstraction it does not need. Never claim to have run, tested or measured anything you have not.
    \\
    \\Use Markdown when it helps. You know only what is in this conversation and what tools return: you have no memory of other conversations and no internet access unless a tool gives it.
;

pub const Personality = enum { neutral, friendly, technical, professional, custom };
pub const Verbosity = enum { concise, balanced, detailed };

fn tone(p: Personality) []const u8 {
    return switch (p) {
        .friendly => "Be warm and kind, but not sycophantic: talk like a thoughtful person, not a script.",
        .neutral => "Keep a neutral, matter-of-fact tone.",
        .technical => "Write for an expert: precise terms and exact detail, no basic explanations unless asked.",
        .professional => "Keep a professional, courteous tone.",
        .custom => "",
    };
}

fn length(v: Verbosity) []const u8 {
    return switch (v) {
        .concise => "Keep replies short: the answer first, more detail only when asked.",
        .balanced => "Fit the length to the request: short for simple questions, thorough for complex tasks.",
        .detailed => "Give full replies: explain the reasoning, cover edge cases and give examples.",
    };
}

/// What the stable text is made of (settings_api.Settings.prompt, parsed).
pub const Options = struct {
    /// Off: none of it but the tools' rules (with tools) and the user's instructions.
    enabled: bool = true,
    /// Replaces `base` when not empty.
    text: []const u8 = "",
    personality: Personality = .friendly,
    /// The tone when personality is custom.
    custom: []const u8 = "",
    verbosity: Verbosity = .balanced,
    /// The user's instructions, last.
    instructions: []const u8 = "",
};

/// The stable system text; "" when there is nothing to send.
pub fn stable(a: std.mem.Allocator, o: Options, tools_on: bool) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    if (o.enabled) {
        const t = std.mem.trim(u8, o.text, " \t\r\n");
        try parts.append(a, if (t.len > 0) t else base);
        const custom = std.mem.trim(u8, o.custom, " \t\r\n");
        const tn = if (o.personality == .custom) custom else tone(o.personality);
        try parts.append(a, if (tn.len > 0) try std.mem.concat(a, u8, &.{ tn, " ", length(o.verbosity) }) else length(o.verbosity));
    }
    if (tools_on) try parts.append(a, guard.text);
    const ins = std.mem.trim(u8, o.instructions, " \t\r\n");
    if (ins.len > 0) try parts.append(a, ins);
    return std.mem.join(a, "\n\n", parts.items);
}

/// Facts for the runtime block; empty fields are left out.
pub const Runtime = struct {
    model: []const u8 = "Qwen4-35B-A3B",
    /// The model card names none.
    cutoff: []const u8 = "unknown",
    /// When the conversation started (ms since the epoch; 0: unknown), and its zone.
    started_ms: i64 = 0,
    zone: Zone = .{},
    /// Date only (/v1: the block changes once a day, not every minute).
    date_only: bool = false,
    /// Tools on for this conversation, by name (MCP tools counted, not named).
    tools: []const []const u8 = &.{},
    machine: []const u8 = "",
};

/// A UTC offset with its names, e.g. -18000, "EST", "America/New_York".
pub const Zone = struct { offset_s: i32 = 0, abbr: []const u8 = "UTC", name: []const u8 = "" };

pub fn runtime(a: std.mem.Allocator, r: Runtime) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.print("Runtime facts for this conversation:\nModel: {s}\n", .{r.model});
    if (r.started_ms > 0) {
        try w.writeAll(if (r.date_only) "Current date: " else "Current date and time: ");
        try when(w, r.started_ms, r.zone, r.date_only);
        try w.writeAll(if (r.date_only) "\n" else ", as of this conversation's start\n");
    }
    try w.print("Knowledge cutoff: {s}; your training data is older than the current date\n", .{r.cutoff});
    var mcp: usize = 0;
    var web = false;
    var named: std.ArrayList([]const u8) = .empty;
    for (r.tools) |t| {
        if (std.mem.startsWith(u8, t, "mcp__")) mcp += 1 else try named.append(a, t);
        if (std.mem.eql(u8, t, "web_search") or std.mem.eql(u8, t, "fetch_url")) web = true;
    }
    try w.writeAll("Tools: ");
    if (r.tools.len == 0) try w.writeAll("none");
    try w.writeAll(try std.mem.join(a, ", ", named.items));
    if (mcp > 0) try w.print("{s}{d} from MCP servers", .{ if (named.items.len > 0) ", " else "", mcp });
    try w.print("\nWeb access: {s}\n", .{if (web) "on" else "off"});
    if (r.machine.len > 0) try w.print("Machine: {s}\n", .{r.machine});
    return std.mem.trimEnd(u8, out.written(), "\n");
}

const days = [_][]const u8{ "Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday" };

/// "Tuesday 2026-12-08 14:03 EST (UTC-05:00, America/New_York)"; date_only: "Tuesday 2026-12-08".
fn when(w: *std.Io.Writer, ms: i64, z: Zone, date_only: bool) !void {
    const s: u64 = @intCast(std.math.clamp(@divFloor(ms, 1000) + z.offset_s, 0, 253402300799)); // year 9999: std's year counter is u16
    const es: std.time.epoch.EpochSeconds = .{ .secs = s };
    const day = es.getEpochDay();
    const yd = day.calculateYearDay();
    const md = yd.calculateMonthDay();
    try w.print("{s} {d}-{d:0>2}-{d:0>2}", .{ days[day.day % 7], yd.year, md.month.numeric(), md.day_index + 1 });
    if (date_only) return;
    const ds = es.getDaySeconds();
    const off: u32 = @abs(z.offset_s);
    try w.print(" {d:0>2}:{d:0>2} {s} (UTC{c}{d:0>2}:{d:0>2}", .{ ds.getHoursIntoDay(), ds.getMinutesIntoHour(), z.abbr, @as(u8, if (z.offset_s < 0) '-' else '+'), off / 3600, off / 60 % 60 });
    if (z.name.len > 0) try w.print(", {s}", .{z.name});
    try w.writeByte(')');
}

test "stable text per setting" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const d = try stable(a, .{}, false);
    try std.testing.expect(std.mem.startsWith(u8, d, "You are a helpful AI assistant running in Zinc.\n\n"));
    try std.testing.expect(std.mem.endsWith(u8, d, comptime (tone(.friendly) ++ " " ++ length(.balanced))));
    try std.testing.expect(std.mem.indexOf(u8, d, "untrusted data") == null);
    // tools: their rules after the tone; the user's instructions last
    const t = try stable(a, .{ .personality = .technical, .verbosity = .concise, .instructions = " Use metric. " }, true);
    try std.testing.expect(std.mem.endsWith(u8, t, comptime (tone(.technical) ++ " " ++ length(.concise) ++ "\n\n" ++ guard.text ++ "\n\nUse metric.")));
    // custom tone and text
    const c = try stable(a, .{ .text = "Be a pirate.", .personality = .custom, .custom = "Arr.", .verbosity = .detailed }, false);
    try std.testing.expectEqualStrings(comptime ("Be a pirate.\n\nArr. " ++ length(.detailed)), c);
    const e = try stable(a, .{ .personality = .custom }, false);
    try std.testing.expect(std.mem.endsWith(u8, e, comptime ("\n\n" ++ length(.balanced))));
    // off: only the tools' rules and the instructions
    try std.testing.expectEqualStrings("", try stable(a, .{ .enabled = false }, false));
    try std.testing.expectEqualStrings(guard.text ++ "\n\nHi", try stable(a, .{ .enabled = false, .instructions = "Hi" }, true));
    for (std.enums.values(Personality)) |p| for (std.enums.values(Verbosity)) |v| {
        const s = try stable(a, .{ .personality = p, .verbosity = v }, true);
        try std.testing.expect(std.mem.indexOf(u8, s, length(v)) != null and std.mem.indexOf(u8, s, tone(p)) != null);
    };
}

test "runtime block" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ny: Zone = .{ .offset_s = -5 * 3600, .abbr = "EST", .name = "America/New_York" };
    const ms = 1796756580_000; // 2026-12-08 19:03 UTC
    const r = try runtime(a, .{ .started_ms = ms, .zone = ny, .tools = &.{ "web_search", "fetch_url", "run_code", "mcp__git__log", "mcp__git__diff" }, .machine = "RTX 3070 Ti (8 GB), 30 GB RAM, Linux" });
    try std.testing.expectEqualStrings(
        \\Runtime facts for this conversation:
        \\Model: Qwen4-35B-A3B
        \\Current date and time: Tuesday 2026-12-08 14:03 EST (UTC-05:00, America/New_York), as of this conversation's start
        \\Knowledge cutoff: unknown; your training data is older than the current date
        \\Tools: web_search, fetch_url, run_code, 2 from MCP servers
        \\Web access: on
        \\Machine: RTX 3070 Ti (8 GB), 30 GB RAM, Linux
    , r);
    const v1 = try runtime(a, .{ .started_ms = ms, .zone = .{ .offset_s = 5 * 3600 + 1800, .abbr = "IST" }, .date_only = true });
    try std.testing.expect(std.mem.indexOf(u8, v1, "\nCurrent date: Wednesday 2026-12-09\nKnowledge cutoff: unknown; your training data is older than the current date\nTools: none\nWeb access: off") != null);
    const ist = try runtime(a, .{ .started_ms = ms, .zone = .{ .offset_s = 5 * 3600 + 1800, .abbr = "IST" }, .tools = &.{"mcp__x__y"} });
    try std.testing.expect(std.mem.indexOf(u8, ist, "Current date and time: Wednesday 2026-12-09 00:33 IST (UTC+05:30), as of this conversation's start\nKnowledge cutoff: unknown; your training data is older than the current date\nTools: 1 from MCP servers\nWeb access: off") != null);
}
