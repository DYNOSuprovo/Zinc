//! Public SearXNG instances, a fallback tier after the primary engines: the list from
//! searx.space, fetched at most daily into a cache file and kept to healthy instances;
//! one that refuses JSON or rate-limits is skipped for a day. Most do: of 13 well-rated
//! instances asked for JSON by a non-browser client on 2026-12-08, none answered.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

pub const list_url = "https://searx.space/data/instances.json";
pub const day_s: i64 = 24 * 3600;

pub const Inst = struct { url: []const u8, bad_until: i64 = 0 };
pub const Cache = struct { fetched: i64 = 0, instances: []Inst = &.{} };

/// searx.space's instances: clear-web https ones without an error, whose searches mostly
/// work (>= 90 %) and that were up this week (>= 95 %).
pub fn filter(a: std.mem.Allocator, json: []const u8) ![]Inst {
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
    const all = if (v == .object) v.object.get("instances") orelse return &.{} else return &.{};
    if (all != .object) return &.{};
    var out: std.ArrayList(Inst) = .empty;
    var it = all.object.iterator();
    while (it.next()) |e| {
        const url = e.key_ptr.*;
        const i = e.value_ptr.*;
        if (i != .object or !std.mem.startsWith(u8, url, "https://")) continue;
        if (!std.mem.eql(u8, str(i, "network_type"), "normal")) continue;
        if (i.object.get("error")) |x| if (x != .null) continue;
        if (num(get(get(get(i, "timing"), "search"), "success_percentage")) < 90) continue;
        if (num(get(get(i, "uptime"), "uptimeWeek")) < 95) continue;
        try out.append(a, .{ .url = try a.dupe(u8, std.mem.trimEnd(u8, url, "/")) });
    }
    return out.items;
}

fn get(v: std.json.Value, k: []const u8) std.json.Value {
    if (v != .object) return .null;
    return v.object.get(k) orelse .null;
}

fn str(v: std.json.Value, k: []const u8) []const u8 {
    const x = get(v, k);
    return if (x == .string) x.string else "";
}

fn num(v: std.json.Value) f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => 0,
    };
}

pub fn load(a: std.mem.Allocator, io: std.Io, path: []const u8) Cache {
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return .{};
    return std.json.parseFromSliceLeaky(Cache, a, raw, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch .{};
}

/// Best effort: the cache is only a cache.
pub fn save(a: std.mem.Allocator, io: std.Io, path: []const u8, c: Cache) void {
    const data = std.json.Stringify.valueAlloc(a, c, .{}) catch return;
    if (std.fs.path.dirname(path)) |d| std.Io.Dir.cwd().createDirPath(io, d) catch {};
    const tmp = std.fmt.allocPrint(a, "{s}.tmp", .{path}) catch return;
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp, .data = data }) catch return;
    std.Io.Dir.cwd().rename(tmp, std.Io.Dir.cwd(), path, io) catch {};
}

pub fn stale(c: Cache, t: i64) bool {
    return t - c.fetched >= day_s;
}

/// Up to `max` instances not resting, in an order of `seed`'s choosing (spread the load).
pub fn pick(a: std.mem.Allocator, c: Cache, t: i64, seed: u64, max: usize) ![]const []const u8 {
    var ok: std.ArrayList([]const u8) = .empty;
    for (c.instances) |i| if (i.bad_until <= t) try ok.append(a, i.url);
    var r = std.Random.DefaultPrng.init(seed);
    r.random().shuffle([]const u8, ok.items);
    return ok.items[0..@min(max, ok.items.len)];
}

/// `url` refused: rest it a day.
pub fn mark(c: *Cache, url: []const u8, t: i64) void {
    for (c.instances) |*i| if (std.mem.eql(u8, i.url, url)) {
        i.bad_until = t + day_s;
    };
}

/// Wall-clock seconds (the cache outlives the process).
pub fn now() i64 {
    var ts: libc.timespec = undefined;
    _ = libc.clock_gettime(.REALTIME, &ts);
    return @intCast(ts.sec);
}

test "searx.space's list kept to healthy clear-web instances; the cache rests refusers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const list = try filter(a,
        \\{"metadata":{},"instances":{
        \\"https://good.example/":{"network_type":"normal","error":null,"timing":{"search":{"success_percentage":100.0}},"uptime":{"uptimeWeek":99.5}},
        \\"https://slow.example/":{"network_type":"normal","error":null,"timing":{"search":{"success_percentage":40.0}},"uptime":{"uptimeWeek":99.5}},
        \\"https://down.example/":{"network_type":"normal","error":null,"timing":{"search":{"success_percentage":100}},"uptime":{"uptimeWeek":60}},
        \\"http://onion.example/":{"network_type":"tor","error":null,"timing":{"search":{"success_percentage":100}},"uptime":{"uptimeWeek":100}},
        \\"https://broken.example/":{"network_type":"normal","error":"Connection refused","timing":{},"uptime":{}}}}
    );
    try std.testing.expectEqual(@as(usize, 1), list.len);
    try std.testing.expectEqualStrings("https://good.example", list[0].url);
    var c: Cache = .{ .fetched = 1000, .instances = try a.dupe(Inst, &.{ .{ .url = "https://a.org" }, .{ .url = "https://b.org" } }) };
    try std.testing.expect(!stale(c, 1000 + day_s - 1) and stale(c, 1000 + day_s));
    mark(&c, "https://a.org", 5000);
    const p = try pick(a, c, 5001, 7, 2);
    try std.testing.expectEqual(@as(usize, 1), p.len);
    try std.testing.expectEqualStrings("https://b.org", p[0]);
    try std.testing.expectEqual(@as(usize, 2), (try pick(a, c, 5000 + day_s, 7, 5)).len);
    // the cache round-trips through its file
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.allocPrint(a, "{s}/c/searx.json", .{buf[0..try tmp.dir.realPath(std.testing.io, &buf)]});
    save(a, std.testing.io, path, c);
    const back = load(a, std.testing.io, path);
    try std.testing.expectEqual(@as(i64, 1000), back.fetched);
    try std.testing.expectEqual(5000 + day_s, back.instances[0].bad_until);
}
