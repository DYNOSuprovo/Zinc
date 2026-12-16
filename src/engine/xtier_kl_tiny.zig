//! The widened tiny model for the cold-copy KL probe (cli/xtier_kl.zig): rot_test's
//! widening (hidden 48->128, experts x128/20, fresh BF16 values) without its test-only
//! allocator, so the probe can run in zn. Same seed, same bytes.
const std = @import("std");
const mz = @import("model.zig");
const safetensors = @import("../pack/safetensors.zig");

pub fn widen(a: std.mem.Allocator, gpa: std.mem.Allocator) ![]u8 {
    var ck = mz.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(mz.testdata.model);
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(a);
    var it = ck.map.keyIterator();
    while (it.next()) |k| try names.append(a, k.*);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn f(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.f);
    var hdr: std.Io.Writer.Allocating = .init(a);
    defer hdr.deinit();
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(a);
    var prng = std.Random.DefaultPrng.init(0x407);
    try hdr.writer.writeByte('{');
    for (names.items, 0..) |n, i| {
        const t = ck.get(n).?;
        const ex = std.mem.indexOf(u8, n, ".mlp.experts.") != null;
        const shape = try a.dupe(usize, t.shape);
        for (shape) |*d| d.* = switch (d.*) {
            48 => 128,
            192 => 512,
            20, 40 => if (ex) d.* * 128 / 20 else d.*,
            else => d.*,
        };
        const start = data.items.len;
        if (t.dtype == .i64) try data.appendSlice(a, t.data) else {
            var count: usize = 1;
            for (shape) |d| count *= d;
            const last = shape[shape.len - 1];
            for (0..count) |k| {
                const big = ex and (k % last) % 37 == 5;
                const v = safetensors.f32ToBf16(prng.random().floatNorm(f32) * @as(f32, if (big) 0.8 else 0.1));
                try data.appendSlice(a, std.mem.asBytes(&v));
            }
        }
        if (i > 0) try hdr.writer.writeByte(',');
        try hdr.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ n, if (t.dtype == .i64) "I64" else "BF16" });
        try std.json.Stringify.value(shape, .{}, &hdr.writer);
        try hdr.writer.print(",\"data_offsets\":[{d},{d}]}}", .{ start, data.items.len });
    }
    try hdr.writer.writeByte('}');
    const h = hdr.written();
    const out = try a.alloc(u8, 8 + h.len + data.items.len);
    std.mem.writeInt(u64, out[0..8], h.len, .little);
    @memcpy(out[8..][0..h.len], h);
    @memcpy(out[8 + h.len ..], data.items);
    return out;
}

pub fn wideConfig(a: std.mem.Allocator) ![]u8 {
    var cfg = try a.dupe(u8, mz.testdata.config);
    cfg = try std.mem.replaceOwned(u8, a, cfg, "\"hidden_size\": 48", "\"hidden_size\": 128");
    return std.mem.replaceOwned(u8, a, cfg, "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 128");
}
