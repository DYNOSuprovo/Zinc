//! Live headlines: one clean line on what the model is working on, read off its thinking
//! stream as it comes (no model pass). A heading or a label line ("**Check the ending**",
//! "3. Characters:") wins; else the sentence just finished, "Let me check the ending" as
//! "Checking the ending". The web UI's headline.ts is the same rules (shared vectors).
const std = @import("std");

pub const max_len = 64;

/// `s` as one plain line: whitespace and newlines as one space, no controls, box and block
/// art (U+2500-U+259F), braille, backticks or markdown marks; at most `out.len` bytes, ending
/// on a codepoint.
pub fn clean(out: []u8, s: []const u8) []const u8 {
    var n: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const len = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        const cp: u21 = if (len > 1 and i + len <= s.len) (std.unicode.utf8Decode(s[i..][0..len]) catch 0xfffd) else if (s[i] < 0x80) s[i] else 0xfffd;
        const step = if (cp == 0xfffd) 1 else len;
        defer i += step;
        const space = cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0xa0 or cp == 0x2028 or cp == 0x2029;
        const junk = cp < 0x20 or cp == 0x7f or (cp >= 0x80 and cp < 0xa0) or cp == 0xfffd or cp == '`' or cp == '*' or
            cp == '#' or cp == '|' or cp == '~' or (cp >= 0x2500 and cp <= 0x259f) or (cp >= 0x2800 and cp <= 0x28ff) or
            (cp >= 0x200b and cp <= 0x200f) or cp == 0xfeff or
            (cp >= 0x202a and cp <= 0x202e) or (cp >= 0x2066 and cp <= 0x2069) or cp == 0x061c; // bidi controls
        if (junk and !space) continue;
        if (space) {
            if (n == 0 or out[n - 1] == ' ') continue;
            if (n + 1 > out.len) break;
            out[n] = ' ';
            n += 1;
            continue;
        }
        if (n + step > out.len) break;
        @memcpy(out[n..][0..step], s[i..][0..step]);
        n += step;
    }
    while (n > 0 and out[n - 1] == ' ') n -= 1;
    return out[0..n];
}

/// How much of `s` is text: letters, digits, spaces, ' , . and any non-ASCII codepoint,
/// by codepoint (percent). Box-drawing and braille art do not count.
fn texty(s: []const u8) usize {
    var good: usize = 0;
    var all: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        // a line cut mid-character: the stray bytes are one non-good codepoint each
        const len = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        const dec: ?u21 = if (len > 1 and i + len <= s.len) std.unicode.utf8Decode(s[i..][0..len]) catch null else null;
        const cp: u21 = dec orelse if (s[i] < 0x80) s[i] else 0xfffd;
        i += if (dec != null) len else 1;
        all += 1;
        const art = (cp >= 0x2500 and cp <= 0x259f) or (cp >= 0x2800 and cp <= 0x28ff);
        if (!art and (cp >= 0x80 or std.ascii.isAlphanumeric(@intCast(cp)) or cp == ' ' or cp == '\'' or cp == ',' or cp == '.')) good += 1;
    }
    return if (all == 0) 0 else good * 100 / all;
}

fn lower(buf: []u8, s: []const u8) []const u8 {
    return std.ascii.lowerString(buf, s[0..@min(s.len, buf.len)]);
}

fn startsWith(s: []const u8, p: []const u8) bool {
    return std.ascii.startsWithIgnoreCase(s, p);
}

/// "check" as "checking", "make" as "making", "run" as "running", "try" as "trying".
fn gerund(out: []u8, v: []const u8) []const u8 {
    const irregular = [_][2][]const u8{ .{ "be", "being" }, .{ "see", "seeing" }, .{ "die", "dying" }, .{ "lie", "lying" }, .{ "tie", "tying" } };
    for (irregular) |p| if (std.ascii.eqlIgnoreCase(v, p[0])) return std.fmt.bufPrint(out, "{s}", .{p[1]}) catch v;
    const vowels = "aeiou";
    const drop = v.len > 2 and v[v.len - 1] == 'e' and !std.mem.endsWith(u8, v, "ee") and !std.mem.endsWith(u8, v, "ye");
    const double = v.len >= 3 and v.len <= 4 and std.mem.indexOfScalar(u8, vowels, v[v.len - 1]) == null and
        std.mem.indexOfScalar(u8, "wxy", v[v.len - 1]) == null and std.mem.indexOfScalar(u8, vowels, v[v.len - 2]) != null and
        std.mem.indexOfScalar(u8, vowels, v[v.len - 3]) == null;
    const stem = if (drop) v[0 .. v.len - 1] else v;
    return std.fmt.bufPrint(out, "{s}{s}ing", .{ stem, if (double) v[v.len - 1 .. v.len] else "" }) catch v;
}

const fillers = [_][]const u8{ "okay", "ok", "alright", "so", "hmm", "wait", "now", "first", "then", "next", "actually", "well", "right", "but", "and", "also", "yes", "oh" };
const starters = [_][]const u8{ "let me ", "let's ", "let us ", "i need to ", "i should ", "i'll ", "i will ", "i want to ", "i must ", "i have to ", "we need to ", "we should ", "need to ", "i'm going to ", "i am going to " };

pub const Headliner = struct {
    line: [320]u8 = undefined,
    n: usize = 0,
    fence: bool = false,
    head: [max_len + 8]u8 = undefined,
    hn: usize = 0,
    /// bumped each time the headline changes
    version: usize = 0,

    pub fn reset(h: *Headliner) void {
        h.* = .{};
    }

    pub fn current(h: *const Headliner) []const u8 {
        return h.head[0..h.hn];
    }

    /// Takes the next piece of thinking; true when the headline changed.
    pub fn feed(h: *Headliner, bytes: []const u8) bool {
        const v0 = h.version;
        for (bytes) |b| {
            if (b == '\n') {
                h.endLine();
                continue;
            }
            if (h.n < h.line.len) {
                h.line[h.n] = b;
                h.n += 1;
            }
            // a sentence ends at ". ", "? " or "! ": judge it now, not at the line's end
            if (b == ' ' and h.n >= 28 and std.mem.indexOfScalar(u8, ".?!", h.line[h.n - 2]) != null) h.endLine();
        }
        // a line that never ends: judge what there is
        if (h.n == h.line.len) h.endLine();
        return h.version != v0;
    }

    fn endLine(h: *Headliner) void {
        defer h.n = 0;
        const t = std.mem.trim(u8, h.line[0..h.n], " \t\r");
        if (t.len == 0) return;
        if (std.mem.startsWith(u8, t, "```") or std.mem.startsWith(u8, t, "~~~")) {
            // a fence line, not an inline ```x```
            if (std.mem.indexOfAny(u8, std.mem.trimStart(u8, t, &.{t[0]}), "`~") == null) h.fence = !h.fence; // ```` too
            return;
        }
        if (h.fence or t.len < 12) return;
        h.judge(t);
    }

    fn set(h: *Headliner, s: []const u8, more: bool) void {
        var buf: [2 * max_len]u8 = undefined;
        var t = clean(&buf, s);
        if (t.len < 3) return;
        var cut = more;
        if (t.len > max_len - 3) { // at a word, else at a codepoint
            var k: usize = max_len - 3;
            while (k > 0 and t[k] & 0xc0 == 0x80) k -= 1;
            t = t[0..k];
            if (std.mem.lastIndexOfScalar(u8, t, ' ')) |sp| if (sp > 16) {
                t = t[0..sp];
            };
            cut = true;
        }
        var out: [max_len + 8]u8 = undefined;
        const text = std.fmt.bufPrint(&out, "{c}{s}{s}", .{ std.ascii.toUpper(t[0]), t[1..], if (cut) "…" else "" }) catch return;
        if (std.mem.eql(u8, text, h.head[0..h.hn])) return;
        @memcpy(h.head[0..text.len], text);
        h.hn = text.len;
        h.version += 1;
    }

    fn judge(h: *Headliner, t: []const u8) void {
        // **Heading**, anywhere in the first 80 bytes
        if (std.mem.indexOf(u8, t[0..@min(t.len, 80)], "**")) |a| if (std.mem.indexOfPos(u8, t, a + 2, "**")) |b| {
            const inner = std.mem.trim(u8, t[a + 2 .. b], " :.");
            if (inner.len >= 4 and inner.len <= 60 and texty(inner) >= 80) return h.set(inner, false);
        };
        // "# Title", "3. Characters:", "Step 2: Plan the ending"
        var body = std.mem.trimStart(u8, t, "#-*> ");
        var k: usize = 0;
        while (k < body.len and std.ascii.isDigit(body[k])) k += 1;
        if (k > 0 and k < 3 and k + 1 < body.len and (body[k] == '.' or body[k] == ')') and body[k + 1] == ' ') body = std.mem.trimStart(u8, body[k + 1 ..], " ");
        var lo: [96]u8 = undefined;
        const lb = lower(&lo, body);
        if (startsWith(lb, "step ")) {
            if (std.mem.indexOfScalar(u8, body[0..@min(body.len, 12)], ':')) |c| body = std.mem.trimStart(u8, body[c + 1 ..], " ");
        }
        if (body.len >= 4 and body.len <= 60 and body[body.len - 1] == ':' and texty(body) >= 80)
            return h.set(std.mem.trimEnd(u8, body, ": "), false);
        if (texty(t) < 60) return; // code, art, tables
        // detail bullets under a heading do not replace it
        if (std.mem.startsWith(u8, t, "* ") or std.mem.startsWith(u8, t, "- ") or std.mem.startsWith(u8, t, "• ")) return;
        h.sentence(body);
    }

    fn sentence(h: *Headliner, s0: []const u8) void {
        var s = std.mem.trim(u8, s0, " ");
        // leading filler: "Okay, so", "Wait,", "Hmm."
        var again = true;
        while (again) {
            again = false;
            var lo: [24]u8 = undefined;
            const lb = lower(&lo, s);
            for (fillers) |f| {
                if (startsWith(lb, f) and s.len > f.len and std.mem.indexOfScalar(u8, ", .:-", s[f.len]) != null) {
                    s = std.mem.trimStart(u8, s[f.len + 1 ..], ", .:-");
                    again = true;
                    break;
                }
            }
        }
        if (s.len < 10) return;
        // the first clause
        var end: usize = s.len;
        for ([_][]const u8{ ". ", "? ", "! ", "; ", ": ", ", ", " - ", " — ", " (" }) |sep| {
            if (std.mem.indexOf(u8, s, sep)) |p| if (p >= 10 and p < end) {
                end = p;
            };
        }
        var clause = std.mem.trimEnd(u8, s[0..end], ".,;:!? ");
        var gbuf: [16 + 320]u8 = undefined;
        var lo: [24]u8 = undefined;
        const lb = lower(&lo, clause);
        for (starters) |st| if (startsWith(lb, st) and clause.len > st.len + 2) {
            const rest = clause[st.len..];
            const sp = std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len;
            const verb = rest[0..sp];
            if (verb.len < 2 or verb.len > 14 or !std.ascii.isAlphabetic(verb[0]) or isStop(verb)) break;
            var g: [24]u8 = undefined;
            clause = std.fmt.bufPrint(&gbuf, "{s}{s}", .{ gerund(&g, verb), rest[sp..] }) catch clause;
            break;
        };
        h.set(clause, false);
    }
};

fn isStop(w: []const u8) bool {
    for ([_][]const u8{ "the", "a", "an", "it", "this", "that", "not", "my", "to" }) |s| if (std.ascii.eqlIgnoreCase(w, s)) return true;
    return false;
}

/// The text a vector produces after all of it is fed (in `buf`).
fn run(buf: []u8, src: []const u8, chunk: usize) []const u8 {
    var h: Headliner = .{};
    var i: usize = 0;
    while (i < src.len) : (i += chunk) _ = h.feed(src[i..@min(src.len, i + chunk)]);
    h.endLine();
    const c = h.current();
    @memcpy(buf[0..c.len], c);
    return buf[0..c.len];
}

pub const vectors = [_][2][]const u8{
    .{ "Okay, so the user wants a story about a fox. Let me check the ending of the second paragraph carefully.\n", "Checking the ending of the second paragraph carefully" },
    .{ "1. **Analyze the Request:**\n   * Goal: a game\n", "Analyze the Request" },
    .{ "Hmm, I need to sketch the characters first, then plot.\n", "Sketching the characters first" },
    .{ "Wait, I should double-check the rules of the game before writing.\n", "Double-checking the rules of the game before writing" },
    .{ "```rust\nfn main() { println!(\"hi\"); }\n```\nNow let me write the main loop for the renderer.\n", "Writing the main loop for the renderer" },
    .{ "████████████████████████████████████\n", "" },
    .{ "### Plan the ending\n", "Plan the ending" },
    .{ "Step 3: Build the heart shape from points\n", "Build the heart shape from points" },
};

test "headlines from sample thinking, at any chunking" {
    var buf: [128]u8 = undefined;
    for (vectors) |v| for ([_]usize{ 1, 3, 7, 4096 }) |chunk|
        try std.testing.expectEqualStrings(v[1], run(&buf, v[0], chunk));
}

test "a headline is one clean line: no art, fences, markup, controls or half codepoints" {
    var buf: [64]u8 = undefined;
    const c = clean(&buf, "  ```rust\n███ **bold** 思考は\x1b[31m日本語\t\x00で #1 | x ▓▒░ end  ");
    try std.testing.expectEqualStrings("rust bold 思考は[31m日本語 で 1 x end", c);
    var small: [9]u8 = undefined; // cuts on a codepoint
    try std.testing.expectEqualStrings("思考は", clean(&small, "思考は日本語"));
    try std.testing.expect(std.unicode.utf8ValidateSlice(clean(&small, "ab思考は日本語")));
    // a stream of block art and code never becomes a headline
    var h: Headliner = .{};
    _ = h.feed("█████ ████ ███████ █████ ████\n▓▓▒▒░░ ▓▓▒▒░░ ▓▓▒▒░░ ▓▓▒▒░░\n```\nlet x = 1; let y = 2; let z = 3;\n```\n");
    try std.testing.expectEqualStrings("", h.current());
    // a long sentence is cut at a word, with an ellipsis, under max_len
    _ = h.feed("I should consider every single one of the many possible ways the story could end for the fox in the forest tonight.\n");
    try std.testing.expect(h.current().len <= max_len + 3 and std.mem.endsWith(u8, h.current(), "…"));
    try std.testing.expect(std.unicode.utf8ValidateSlice(h.current()));
}

test "feed reports a change once" {
    var h: Headliner = .{};
    try std.testing.expect(!h.feed("Okay"));
    try std.testing.expect(h.feed(", so let me check the plan for the story.\n"));
    try std.testing.expect(!h.feed("```\n"));
}

test "four-backtick and tilde fences toggle fence mode; an inline fence does not" {
    for ([_][]const u8{ "````", "~~~~", "````zig", "~~~~~" }) |f| {
        var h: Headliner = .{};
        _ = h.feed(f);
        _ = h.feed("\nlet x = 1; let y = 2; let z = 3;\n");
        _ = h.feed(f);
        _ = h.feed("\n");
        try std.testing.expectEqualStrings("", h.current());
    }
    var h: Headliner = .{};
    _ = h.feed("```x```\n");
    _ = h.feed("I should consider every single one of the many possible ways this ends.\n");
    try std.testing.expect(h.current().len > 0);
}
