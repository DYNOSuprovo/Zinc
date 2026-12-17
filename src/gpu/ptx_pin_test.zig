const std = @import("std");
const pin = @import("ptx_pin.zig");

fn declared(src: []const u8) ![]const u8 {
    var it = std.mem.splitScalar(u8, src[0..@min(src.len, 4096)], '\n');
    while (it.next()) |l| if (std.mem.startsWith(u8, l, ".version ")) return std.mem.trim(u8, l[9..], " \r");
    return error.NoVersion;
}

fn atMost(have: []const u8, cap: []const u8) !bool {
    const h = std.mem.indexOfScalar(u8, have, '.') orelse return error.BadVersion;
    const c = std.mem.indexOfScalar(u8, cap, '.') orelse return error.BadVersion;
    const hm = try std.fmt.parseInt(u32, have[0..h], 10);
    const cm = try std.fmt.parseInt(u32, cap[0..c], 10);
    if (hm != cm) return hm < cm;
    return try std.fmt.parseInt(u32, have[h + 1 ..], 10) <= try std.fmt.parseInt(u32, cap[c + 1 ..], 10);
}

test "no committed PTX declares a .version above its pin (ptx_pin.zig)" {
    const srcs = .{ @embedFile("matvec.ptx"), @embedFile("matvec_sm80.ptx"), @embedFile("matvec_sm120.ptx"), @embedFile("matvec_sm61.ptx") };
    inline for (srcs, 0..) |s, i| {
        const have = try declared(s);
        if (!try atMost(have, pin.pins[i].isa)) {
            std.debug.print("{s} declares .version {s}, above its pin {s}: `zig build ptx` lowers it\n", .{ pin.pins[i].file, have, pin.pins[i].isa });
            return error.PtxVersionAbovePin;
        }
    }
}

test "atMost" {
    try std.testing.expect(try atMost("6.5", "6.5"));
    try std.testing.expect(try atMost("6.5", "7.0"));
    try std.testing.expect(!try atMost("9.5", "6.5"));
    try std.testing.expect(!try atMost("7.0", "6.5"));
    try std.testing.expect(!try atMost("6.10", "6.5"));
}
