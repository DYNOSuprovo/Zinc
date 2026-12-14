//! ZINC_TTFT_PROF=1: where the time to the first token goes, printed to stderr once it is
//! out. Phases are host wall time; GPU work shows up where the host waits for it ("GPU
//! waits"). Prefill's inner parts come from State.prof and Gpu.busy_ns deltas.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
pub const now = @import("gpu.zig").Gpu.now;

pub const Phase = enum { parse, tokenize, lookup, setup, chunks, finish, head, snapshot, push };
pub const Inner = enum { gpu_wait, experts, attn, attn_prep, gdn, ple, hyper };

pub var enabled: ?bool = null; // (tests set it)
var t0: u64 = 0;
var acc: [std.enums.values(Phase).len]u64 = @splat(0);
var inner: [std.enums.values(Inner).len]u64 = @splat(0);
var routed: [3]u64 = @splat(0); // streamed experts with tokens, of all streamed; bytes copied
var info: struct { new: usize = 0, reused: usize = 0, chunks: usize = 0, path: []const u8 = "" } = .{};

pub fn on() bool {
    if (enabled) |e| return e;
    return libc.getenv("ZINC_TTFT_PROF") != null;
}

/// A request starts (its bytes are in): the clock starts, the phases are cleared.
pub fn begin() void {
    if (!on()) return;
    t0 = now();
    acc = @splat(0);
    inner = @splat(0);
    routed = @splat(0);
    info = .{};
}

/// Started unless a caller already did (requests that come in without begin).
pub fn ensure() void {
    if (on() and t0 == 0) begin();
}

pub fn add(p: Phase, since: u64) void {
    if (on() and t0 != 0) acc[@backingInt(p)] += now() - since;
}

pub fn addInner(p: Inner, ns: u64) void {
    if (on() and t0 != 0) inner[@backingInt(p)] += ns;
}

/// A streamed layer: `used` of its `of` streamed experts had tokens.
pub fn experts(used: usize, of: usize, copied: u64) void {
    if (!on() or t0 == 0) return;
    routed[0] += used;
    routed[1] += of;
    routed[2] += copied;
}

pub fn note(new: usize, reused: usize, chunks: usize, path: []const u8) void {
    if (!on()) return;
    info.new += new;
    if (reused > 0) info.reused = reused;
    info.chunks += chunks;
    info.path = path;
}

/// The first token is out: print the breakdown and stop the clock.
pub fn report() void {
    if (!on() or t0 == 0) return;
    const total = now() - t0;
    var sum: u64 = 0;
    for (acc) |a| sum += a;
    std.debug.print("ttft {d:.1} ms ({d} new, {d} reused, {d} chunks, {s}):", .{ ms(total), info.new, info.reused, info.chunks, info.path });
    for (std.enums.values(Phase), acc) |p, a| if (a > 0) std.debug.print(" {s} {d:.1}", .{ @tagName(p), ms(a) });
    std.debug.print(" other {d:.1}\n  in chunks:", .{ms(total -| sum)});
    for (std.enums.values(Inner), inner) |p, a| std.debug.print(" {s} {d:.1}", .{ @tagName(p), ms(a) });
    if (routed[1] > 0) std.debug.print(" (streamed experts routed {d} of {d}, {d:.2} GB copied)", .{ routed[0], routed[1], @as(f64, @floatFromInt(routed[2])) / 1e9 });
    std.debug.print("\n", .{});
    t0 = 0;
}

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}
