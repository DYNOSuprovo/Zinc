//! How far a model's next-token distributions are from a reference's (issue #4's gate).
const std = @import("std");

/// KL(P || Q) in nats, P = softmax(ref), Q = softmax(got).
pub fn kl(ref: []const f32, got: []const f32) f64 {
    const lp = logSumExp(ref);
    const lq = logSumExp(got);
    var sum: f64 = 0;
    for (ref, got) |r, g| {
        const a = @as(f64, r) - lp;
        sum += @exp(a) * (a - (@as(f64, g) - lq));
    }
    return @max(sum, 0);
}

/// -log softmax(logits)[token]
pub fn nll(logits: []const f32, token: u32) f64 {
    return logSumExp(logits) - logits[token];
}

fn logSumExp(x: []const f32) f64 {
    var m: f32 = -std.math.inf(f32);
    for (x) |v| m = @max(m, v);
    var s: f64 = 0;
    for (x) |v| s += @exp(@as(f64, v) - @as(f64, m));
    return @as(f64, m) + @log(s);
}

fn argmax(x: []const f32) usize {
    var best: usize = 0;
    for (x, 0..) |v, i| {
        if (v > x[best]) best = i;
    }
    return best;
}

pub const Report = struct {
    kls: std.ArrayList(f64) = .empty,
    top1_same: usize = 0,
    nll_ref: f64 = 0,
    nll_got: f64 = 0,

    /// One position: both models' logits and the token that actually came next.
    pub fn add(r: *Report, gpa: std.mem.Allocator, ref: []const f32, got: []const f32, next: u32) !void {
        _ = try r.addKl(gpa, ref, got, next);
    }

    /// `add`, returning this position's KL.
    pub fn addKl(r: *Report, gpa: std.mem.Allocator, ref: []const f32, got: []const f32, next: u32) !f64 {
        const v = kl(ref, got);
        try r.kls.append(gpa, v);
        if (argmax(ref) == argmax(got)) r.top1_same += 1;
        r.nll_ref += nll(ref, next);
        r.nll_got += nll(got, next);
        return v;
    }

    pub fn deinit(r: *Report, gpa: std.mem.Allocator) void {
        r.kls.deinit(gpa);
    }

    pub fn mean(r: *const Report) f64 {
        var s: f64 = 0;
        for (r.kls.items) |v| s += v;
        return s / @as(f64, @floatFromInt(@max(1, r.kls.items.len)));
    }

    pub fn print(r: *Report, w: *std.Io.Writer) !void {
        const n = r.kls.items.len;
        if (n == 0) return;
        std.mem.sort(f64, r.kls.items, {}, std.sort.asc(f64));
        const nf: f64 = @floatFromInt(n);
        try w.print("{d} positions: KL mean {d:.5}, median {d:.5}, p99 {d:.5}, max {d:.5} nats; same top token {d:.1}%\n", .{
            n,                           r.mean(),           r.kls.items[n / 2],
            r.kls.items[(n * 99) / 100], r.kls.items[n - 1], 100.0 * @as(f64, @floatFromInt(r.top1_same)) / nf,
        });
        try w.print("perplexity on the text: reference {d:.3}, this model {d:.3}\n", .{ @exp(r.nll_ref / nf), @exp(r.nll_got / nf) });
    }
};

test "KL is zero for identical logits and grows with the difference" {
    const a = [_]f32{ 1, 2, 3, 0.5 };
    const b = [_]f32{ 1, 2, 2.5, 0.5 };
    const c = [_]f32{ 3, 2, 1, 0.5 };
    try std.testing.expectApproxEqAbs(@as(f64, 0), kl(&a, &a), 1e-12);
    // shifting all logits changes nothing
    const a2 = [_]f32{ 11, 12, 13, 10.5 };
    try std.testing.expectApproxEqAbs(@as(f64, 0), kl(&a, &a2), 1e-9);
    try std.testing.expect(kl(&a, &b) > 0 and kl(&a, &b) < kl(&a, &c));
}
