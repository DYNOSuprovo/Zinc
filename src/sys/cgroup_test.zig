const std = @import("std");
const t = std.testing;
const cgroup = @import("cgroup.zig");
const resid = @import("resid.zig");

const leaf = "/user.slice/user-1000.slice/user@1000.service/app.slice/zn.scope";

/// A fake /proc and /sys/fs/cgroup: every level of `leaf` gets min and low files.
fn fake(tmp: *std.testing.TmpDir, mins: [5]u64) !void {
    const io = t.io;
    try tmp.dir.createDirPath(io, "proc/self");
    try tmp.dir.writeFile(io, .{ .sub_path = "proc/self/cgroup", .data = "0::" ++ leaf ++ "\n" });
    var i: usize = 1;
    var lvl: usize = 0;
    var pb: [256]u8 = undefined;
    var b: [32]u8 = undefined;
    while (lvl < mins.len) : (lvl += 1) {
        const end = std.mem.indexOfScalarPos(u8, leaf, i, '/') orelse leaf.len;
        const d = try std.fmt.bufPrint(&pb, "sys/fs/cgroup{s}", .{leaf[0..end]});
        try tmp.dir.createDirPath(io, d);
        const v = try std.fmt.bufPrint(&b, "{d}\n", .{mins[lvl]});
        for ([_][]const u8{ "memory.min", "memory.low" }) |n| {
            var fb: [300]u8 = undefined;
            try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&fb, "{s}/{s}", .{ d, n }), .data = if (std.mem.eql(u8, n, "memory.low")) "0\n" else v });
        }
        i = end + 1;
    }
}

fn rootOf(buf: []u8, tmp: *std.testing.TmpDir) ![]const u8 {
    return std.fmt.bufPrint(buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

test "cgroup: ancestors' floor, ours, writes" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const g16: u64 = 16 << 30;
    try fake(&tmp, .{ g16, g16, 0, g16, 0 }); // user@1000.service grants nothing
    var rb: [128]u8 = undefined;
    const g = cgroup.Cg.self(try rootOf(&rb, &tmp)).?;
    try t.expectEqualStrings(leaf, g.path());
    try t.expectEqual(@as(u64, 0), g.ancestorFloor(g.path()));
    try t.expectEqual(@as(u64, 0), resid.scopeFloor(&g, 1000));
    var sb: [128]u8 = undefined;
    try t.expectEqualStrings("user@1000.service", resid.shortLevels(&g, 1000, g16, &sb));
    try t.expect(g.writable());
    try t.expect(g.setFloor(g16 + 1));
    try t.expectEqual(g16 + 1, g.floor());
    try t.expectEqual(g16 + 1, g.num(g.path(), "memory.low").?);
}

test "cgroup: a granted chain, sole occupancy, file charge" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const g8: u64 = 8 << 30;
    try fake(&tmp, .{ 4 * g8, 3 * g8, 2 * g8, g8, 0 });
    var rb: [128]u8 = undefined;
    const g = cgroup.Cg.self(try rootOf(&rb, &tmp)).?;
    try t.expectEqual(g8, g.ancestorFloor(g.path()));
    try t.expectEqual(g8, resid.scopeFloor(&g, 1000));
    try t.expectEqual(@as(u64, std.math.maxInt(u64)), g.ancestorFloor("/top.slice"));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "sys/fs/cgroup" ++ leaf ++ "/cgroup.procs", .data = "42\n" });
    try t.expect(g.sole(42));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "sys/fs/cgroup" ++ leaf ++ "/cgroup.procs", .data = "42\n43\n" });
    try t.expect(!g.sole(42));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "sys/fs/cgroup" ++ leaf ++ "/memory.stat", .data = "anon 5\nfile 12345\nkernel 1\n" });
    try t.expectEqual(@as(u64, 12345), g.fileCharge().?);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "sys/fs/cgroup" ++ leaf ++ "/memory.min", .data = "max\n" });
    try t.expectEqual(@as(u64, std.math.maxInt(u64)), g.floor());
}

test "cgroup: no cgroup v2 line, no files" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "proc/self");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "proc/self/cgroup", .data = "1:name=systemd:/x\n" });
    var rb: [128]u8 = undefined;
    const root = try rootOf(&rb, &tmp);
    try t.expect(cgroup.Cg.self(root) == null);
    const g = cgroup.Cg.at(root, "/a/b").?;
    try t.expect(!g.writable());
    try t.expect(!g.sole(1));
    try t.expectEqual(@as(u64, 0), g.ancestorFloor(g.path()));
}

test "cgroup: headroom is memory.max - memory.current, none under max" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fake(&tmp, .{ 0, 0, 0, 0, 0 });
    var rb: [128]u8 = undefined;
    const root = try rootOf(&rb, &tmp);
    const g = cgroup.Cg.self(root).?;
    try t.expectEqual(@as(?u64, null), g.headroom()); // no memory.max file
    const d = "sys/fs/cgroup" ++ leaf;
    try tmp.dir.writeFile(t.io, .{ .sub_path = d ++ "/memory.max", .data = "max\n" });
    try t.expectEqual(@as(?u64, null), g.headroom());
    try tmp.dir.writeFile(t.io, .{ .sub_path = d ++ "/memory.max", .data = "3000\n" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = d ++ "/memory.current", .data = "1000\n" });
    try t.expectEqual(@as(?u64, 2000), g.headroom());
    try t.expectEqual(@as(u64, 2000), @import("../engine/kv_room.zig").capped(30 << 30, root));
    // mapped experts fill memory.current up to the limit with page cache: that is room
    // (mlocked pages, on the unevictable list, and tmpfs ones are not)
    try tmp.dir.writeFile(t.io, .{ .sub_path = d ++ "/memory.current", .data = "2900\n" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = d ++ "/memory.stat", .data = "anon 600\nfile 2300\nactive_file 1500\ninactive_file 500\nfile_mapped 2000\nshmem 100\nunevictable 200\n" });
    try t.expectEqual(@as(?u64, 2100), g.headroom()); // 3000 - (2900 - (1500 + 500))
}

test "cgroup: headroom takes the tightest limit up the tree" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fake(&tmp, .{ 0, 0, 0, 0, 0 });
    var rb: [128]u8 = undefined;
    const root = try rootOf(&rb, &tmp);
    const g = cgroup.Cg.self(root).?;
    const slice = "sys/fs/cgroup/user.slice";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "sys/fs/cgroup" ++ leaf ++ "/memory.max", .data = "max\n" });
    try t.expectEqual(@as(?u64, null), g.headroom()); // no limit anywhere
    try tmp.dir.writeFile(t.io, .{ .sub_path = slice ++ "/memory.max", .data = "5000\n" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = slice ++ "/memory.current", .data = "1200\n" });
    try t.expectEqual(@as(?u64, 3800), g.headroom()); // the leaf says max, the slice binds
    try t.expectEqual(@as(u64, 3800), @import("../engine/kv_room.zig").capped(30 << 30, root));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "sys/fs/cgroup" ++ leaf ++ "/memory.max", .data = "2000\n" });
    try t.expectEqual(@as(?u64, 2000), g.headroom()); // a tighter leaf wins
}
