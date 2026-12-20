//! Input history, capped, persisted one entry a line (newlines and backslashes escaped).
const std = @import("std");

pub const History = struct {
    gpa: std.mem.Allocator,
    items: std.ArrayList([]u8) = .empty,
    cap: usize,

    pub fn init(gpa: std.mem.Allocator, cap: usize) History {
        return .{ .gpa = gpa, .cap = @max(cap, 1) };
    }

    pub fn deinit(h: *History) void {
        for (h.items.items) |s| h.gpa.free(s);
        h.items.deinit(h.gpa);
    }

    /// Skips blanks and a repeat of the last entry; drops the oldest past the cap.
    pub fn add(h: *History, s: []const u8) !void {
        if (std.mem.trim(u8, s, " \t\n").len == 0) return;
        if (h.items.items.len > 0 and std.mem.eql(u8, h.items.getLast(), s)) return;
        const d = try h.gpa.dupe(u8, s);
        errdefer h.gpa.free(d);
        try h.items.append(h.gpa, d);
        while (h.items.items.len > h.cap) h.gpa.free(h.items.orderedRemove(0));
    }

    pub fn encode(h: *const History, w: *std.Io.Writer) !void {
        for (h.items.items) |s| {
            for (s) |c| switch (c) {
                '\n' => try w.writeAll("\\n"),
                '\\' => try w.writeAll("\\\\"),
                else => try w.writeByte(c),
            };
            try w.writeByte('\n');
        }
    }

    pub fn decode(h: *History, data: []const u8) !void {
        var it = std.mem.splitScalar(u8, data, '\n');
        var tmp: std.ArrayList(u8) = .empty;
        defer tmp.deinit(h.gpa);
        while (it.next()) |l| {
            tmp.clearRetainingCapacity();
            var i: usize = 0;
            while (i < l.len) : (i += 1) {
                if (l[i] == '\\' and i + 1 < l.len) {
                    i += 1;
                    try tmp.append(h.gpa, if (l[i] == 'n') '\n' else l[i]);
                } else try tmp.append(h.gpa, l[i]);
            }
            try h.add(tmp.items);
        }
    }

    pub fn load(h: *History, io: std.Io, path: []const u8) void {
        const data = std.Io.Dir.cwd().readFileAlloc(io, path, h.gpa, .limited(16 << 20)) catch return;
        defer h.gpa.free(data);
        h.decode(data) catch {};
    }

    pub fn save(h: *const History, io: std.Io, path: []const u8) !void {
        var out: std.Io.Writer.Allocating = .init(h.gpa);
        defer out.deinit();
        try h.encode(&out.writer);
        if (std.fs.path.dirname(path)) |d| std.Io.Dir.cwd().createDirPath(io, d) catch {};
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = out.written() });
    }
};

test "history round trip keeps newlines and the cap" {
    const a = std.testing.allocator;
    var h = History.init(a, 2);
    defer h.deinit();
    try h.add("one");
    try h.add("two\nlines \\ here");
    try h.add("two\nlines \\ here");
    try h.add("three");
    try std.testing.expectEqual(@as(usize, 2), h.items.items.len);
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    try h.encode(&out.writer);
    var g = History.init(a, 10);
    defer g.deinit();
    try g.decode(out.written());
    try std.testing.expectEqual(@as(usize, 2), g.items.items.len);
    try std.testing.expectEqualStrings("two\nlines \\ here", g.items.items[0]);
    try std.testing.expectEqualStrings("three", g.items.items[1]);
}
