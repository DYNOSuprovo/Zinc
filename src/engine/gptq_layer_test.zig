const std = @import("std");
const testing = std.testing;
const gl = @import("gptq_layer.zig");
const rot = @import("rot.zig");
const rott = @import("rot_test.zig");
const gptq = @import("gptq.zig");
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const quantize = @import("quantize.zig");
const Mat = @import("mat.zig").Mat;
const mz = @import("model.zig");
const xfile = @import("xfile.zig");
const xwrite = @import("xwrite.zig");
const kld = @import("kld.zig");

test "GPTQ bitplane tiles: H = I gives quantExpert's bytes; codes, scales and kernels round-trip" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(21);
    const rnd = prng.random();
    const rows = 32;
    const d = 256;
    const w = try a.alloc(f32, rows * d);
    defer a.free(w);
    for (w) |*v| v.* = rnd.floatNorm(f32);
    // correlated samples, so GPTQ moves codes away from plain rounding
    const n = 300;
    const x = try a.alloc(f32, n * d);
    defer a.free(x);
    for (0..n) |t| {
        const z = rnd.floatNorm(f32);
        for (0..d) |j| x[t * d + j] = z * @as(f32, @floatFromInt(j % 5)) + rnd.floatNorm(f32);
    }
    const e = try a.alloc(f32, rows * d);
    defer a.free(e);
    const codes = try a.alloc(u8, rows * d);
    defer a.free(codes);
    const scales = try a.alloc(f16, rows * d / 128);
    defer a.free(scales);
    const m: Mat = .{ .enc = .f32, .rows = rows, .cols = d, .data = std.mem.sliceAsBytes(w) };
    inline for ([_]u8{ 3, 4 }) |bits| {
        const fmt: quantize.Options = .{};
        _ = fmt;
        const f: @import("qmat.zig").Format = .{ .bits = bits, .levels = 1 << bits, .group = 128 };
        const tb = if (bits == 3) bp3.tile_bytes else q4.tile_bytes;
        const nbytes = rows / 8 * d / 128 * tb;
        const data = try a.alloc(u8, 2 * nbytes);
        defer a.free(data);
        const sc = try a.alloc(u16, 2 * rows * d / 128);
        defer a.free(sc);
        // identity Hessian, no damping: exactly the existing quantizer
        const h = try a.alloc(f32, d * d + 128 * d + d + rows * 128);
        defer a.free(h);
        @memset(h[0 .. d * d], 0);
        for (0..d) |i| h[i * d + i] = 1;
        const v = h[d * d + 128 * d ..][0..d];
        try gptq.prepare(h[0 .. d * d], d, 0, h[d * d ..][0 .. 128 * d], v);
        _ = gptq.solve(f, rows, d, w, h[0 .. d * d], v, e, h[d * d + 128 * d + d ..], codes, scales);
        gl.packBpx(bpx.Kind.ofBits(bits).?, rows, d, codes, scales, data[0..nbytes], sc[0 .. rows * d / 128]);
        _ = bpx.quantExpert(null, m, 0, rows, bits, null, data[nbytes..], sc[rows * d / 128 ..]);
        try testing.expectEqualSlices(u8, data[nbytes..], data[0..nbytes]);
        try testing.expectEqualSlices(u16, sc[rows * d / 128 ..], sc[0 .. rows * d / 128]);

        // real Hessian (and refined): unpack what was packed, kernel against oracle and float dot
        for ([_]u8{ 0, 2 }) |rf| {
            _ = try gl.quantW(a, .gptq, f, rows, d, w, x, n, null, .{ .refine = rf }, e, codes, scales);
            gl.packBpx(bpx.Kind.ofBits(bits).?, rows, d, codes, scales, data[0..nbytes], sc[0 .. rows * d / 128]);
            var got: [d]u8 = undefined;
            const ng = d / 128;
            var y: [rows]f32 = undefined;
            var yo: [rows]f32 = undefined;
            var xa: [d]f32 = undefined;
            for (&xa) |*vv| vv.* = rnd.floatNorm(f32);
            var aq: [d]i8 align(64) = undefined;
            var sum: [2 * ng]i32 = undefined;
            var s: [2 * ng]f32 = undefined;
            bpx.quantAct(&xa, &aq, &sum, &s);
            if (bits == 3) {
                const bm: bp3.Bp3Matrix = .{ .rows = rows, .cols = d, .n_groups = ng, .n_row_tiles = rows / 8, .planes = data.ptr, .scales_f16 = sc.ptr, .zeros_f16 = null };
                for (0..rows) |r| {
                    bpx.bp3Row(&bm, r, &got);
                    try testing.expectEqualSlices(u8, codes[r * d ..][0..d], &got);
                }
                bpx.gemvGateUp(&bm, &aq, &sum, &s, &y);
                bp3.quarry_gemv_bp3_oracle(&bm, &aq, &sum, &s, &yo);
            } else {
                const qm: q4.Q4Matrix = .{ .rows = rows, .cols = d, .n_groups = ng, .n_row_tiles = rows / 8, .nibbles = data.ptr, .scales_f16 = sc.ptr, .zeros_f16 = null };
                for (0..rows) |r| {
                    bpx.q4Row(&qm, r, &got);
                    try testing.expectEqualSlices(u8, codes[r * d ..][0..d], &got);
                }
                bpx.gemvDown(&qm, &aq, &sum, &s, &y);
                q4.zinc_gemv_q4_oracle(&qm, &aq, &sum, &s, &yo);
            }
            for (0..rows) |r| {
                for (0..ng) |g| {
                    const want: f16 = @floatCast(2.0 * @as(f32, scales[r * ng + g]));
                    try testing.expectEqual(@as(u16, @bitCast(want)), bpx.scaleAt(sc.ptr, r, g, ng));
                }
                var ref: f64 = 0;
                for (0..d) |j| ref += @as(f64, w[r * d + j] - e[r * d + j]) * @as(f64, @as(f32, @floatFromInt(aq[j])) * s[j / bpx.ag]);
                try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), yo[r], 2e-3 * (1 + @abs(yo[r])));
            }
            try testing.expectEqualSlices(f32, &yo, &y);
        }
    }
}

fn meanKl(gpa: std.mem.Allocator, model: *const mz.Model) !f64 {
    var ref = try mz.State.init(gpa, model);
    defer ref.deinit();
    ref.bf16_experts = true;
    var got = try mz.State.init(gpa, model);
    defer got.deinit();
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, mz.testdata.golden, .{});
    defer parsed.deinit();
    const tokens = parsed.value.object.get("tokens").?.array.items;
    var r: kld.Report = .{};
    defer r.deinit(gpa);
    for (tokens[0 .. tokens.len - 1], tokens[1..]) |t, next| {
        const p = (try model.step(&ref, @intCast(t.integer), true)).?;
        const q = (try model.step(&got, @intCast(t.integer), true)).?;
        try r.add(gpa, p, q, @intCast(next.integer));
    }
    return r.mean();
}

test "tiny model: GPTQ experts load and beat imatrix RTN on KL" {
    const gpa = testing.allocator;
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    const c = &model.cfg;
    // calibration: seeded random ids, never the golden (KL) tokens
    var prng = std.Random.DefaultPrng.init(31);
    const ids = try gpa.alloc(u32, 1024);
    defer gpa.free(ids);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(c.vocab_size));
    const window = 256;
    var st = try mz.State.init(gpa, &model);
    defer st.deinit();
    st.bf16_experts = true;

    var cal = try mz.calib.Calib.init(gpa, c.numLayers(), c.num_experts, c.hidden_size, c.moe_inter);
    defer cal.deinit();
    st.calib = &cal;
    var w0: usize = 0;
    while (w0 < ids.len) : (w0 += window) {
        st.reset(&model);
        _ = try model.prefill(&st, ids[w0..][0..window], false, null);
    }
    st.calib = null;

    const fmt: @import("qmat.zig").Format = .{ .bits = 3, .levels = 8 };
    const l = xfile.Layout.forModel(&model, fmt, fmt);
    const rtn = try gpa.alloc(u8, l.fileBytes());
    defer gpa.free(rtn);
    var s1: xwrite.MemSink = .{ .bytes = rtn };
    _ = try xwrite.fill(gpa, null, &model, l, .{}, &cal, false, &s1, null);
    const gq = try gpa.alloc(u8, l.fileBytes());
    defer gpa.free(gq);
    @memset(gq, 0);
    var s2: xwrite.MemSink = .{ .bytes = gq };
    const tot = try gl.fill(gpa, null, &model, &st, ids, .{ .window = window, .chunk = 100 }, .{ .xfile = l }, &s2, null);
    try testing.expect(tot.rtn == 0 and tot.gate_up.rel() > 0 and tot.gate_up.rel() < 0.1);

    _ = try xfile.attach(&model, rtn);
    const kl_rtn = try meanKl(gpa, &model);
    _ = try xfile.attach(&model, gq);
    const kl_gptq = try meanKl(gpa, &model);
    try testing.expect(kl_gptq > 0 and kl_gptq < kl_rtn);

    // two chunks into one file are the same bytes as a single run, but no chunk writes the
    // header: without it the loader refuses the file (layers not written yet would read as zero)
    const gc = try gpa.alloc(u8, l.fileBytes());
    defer gpa.free(gc);
    @memset(gc, 0);
    var s5: xwrite.MemSink = .{ .bytes = gc };
    _ = try gl.fill(gpa, null, &model, &st, ids, .{ .window = window, .chunk = 100, .layers = .{ 0, 2 } }, .{ .xfile = l }, &s5, null);
    const hs = @sizeOf(xfile.Header);
    try testing.expect(std.mem.allEqual(u8, gc[0..hs], 0));
    try testing.expectError(error.BadExpertsFile, xfile.attach(&model, gc));
    // a chunk with a stream dir set still writes no header (it keeps the in-memory walk)
    var s5b: xwrite.MemSink = .{ .bytes = gc };
    _ = try gl.fill(gpa, null, &model, &st, ids, .{ .window = window, .chunk = 100, .layers = .{ 0, 2 }, .stream_dir = "/nonexistent/zinc-stream" }, .{ .xfile = l }, &s5b, null);
    try testing.expect(std.mem.allEqual(u8, gc[0..hs], 0));
    var s6: xwrite.MemSink = .{ .bytes = gc };
    _ = try gl.fill(gpa, null, &model, &st, ids, .{ .window = window, .chunk = 100, .layers = .{ 2, c.numLayers() } }, .{ .xfile = l }, &s6, null);
    try testing.expectError(error.BadExpertsFile, xfile.attach(&model, gc)); // every layer is in, the header is not
    var hb: [gl.header_max]u8 = undefined;
    const fp = xfile.fingerprint(&model);
    // what the caller writes once its record lists every layer
    @memcpy(gc[0..hs], gl.header(.{}, .{ .xfile = l }, fp, &hb));
    _ = try xfile.attach(&model, gc);
    try testing.expectEqualSlices(u8, gq, gc);
    try testing.expectError(error.BadLayerRange, gl.fill(gpa, null, &model, &st, ids, .{ .window = window, .chunk = 100, .layers = .{ 0, c.numLayers() + 1 } }, .{ .xfile = l }, &s5, null));
    try testing.expectError(error.BadLayerRange, gl.fill(gpa, null, &model, &st, ids, .{ .window = window, .chunk = 100, .layers = .{ 3, 2 } }, .{ .xfile = l }, &s5, null));

    // a chunk with nothing left to do writes nothing: neither a layer nor the header
    @memset(gc, 0);
    var s7: xwrite.MemSink = .{ .bytes = gc };
    _ = try gl.fill(gpa, null, &model, &st, ids, .{ .window = window, .chunk = 100, .layers = .{ c.numLayers(), c.numLayers() } }, .{ .xfile = l }, &s7, null);
    try testing.expect(std.mem.indexOfNone(u8, gc, &.{0}) == null);
    // the header tells the plan: another format's is not the same bytes (what a resume compares)
    try testing.expectEqualSlices(u8, gq[0..hs], gl.header(.{}, .{ .xfile = l }, fp, &hb));
    const l2 = xfile.Layout.forModel(&model, fmt, .{ .bits = 4, .levels = 16 });
    try testing.expect(!std.mem.eql(u8, gq[0..hs], gl.header(.{}, .{ .xfile = l2 }, fp, &hb)));

    @memset(gq, 0);
    var s3: xwrite.MemSink = .{ .bytes = gq };
    const rt = try gl.fill(gpa, null, &model, &st, ids, .{ .window = window, .chunk = 100, .refine = 2 }, .{ .xfile = l }, &s3, null);
    try testing.expect(rt.gate_up.rel() < tot.gate_up.rel() and rt.down.rel() < tot.down.rel());
    _ = try xfile.attach(&model, gq);
    const kl_ref = try meanKl(gpa, &model);
    try testing.expect(kl_ref > 0 and kl_ref < kl_rtn);

    // every quality option at once: loads and stays well under RTN (tiny: a smoke test)
    @memset(gq, 0);
    var s4: xwrite.MemSink = .{ .bytes = gq };
    _ = try gl.fill(gpa, null, &model, &st, ids, .{ .window = window, .chunk = 100, .refine = 2, .scale_tune = true, .gptaq = true, .cap = 400 }, .{ .xfile = l }, &s4, null);
    _ = try xfile.attach(&model, gq);
    const kl_all = try meanKl(gpa, &model);
    std.debug.print("tiny KL: rtn {d:.4} gptq {d:.4} refine {d:.4} all options {d:.4}\n", .{ kl_rtn, kl_gptq, kl_ref, kl_all });
    try testing.expect(kl_all > 0 and kl_all < kl_rtn);
}

test "putBpx places each expert where attach reads it" {
    const a = testing.allocator;
    const l: bpx.Layout = .{ .layers = 2, .experts = 2, .hidden = 256, .inter = 128 };
    const file = try a.alignedAlloc(u8, .@"64", l.fileBytes());
    defer a.free(file);
    @memset(file, 0);
    const li = 1;
    var prng = std.Random.DefaultPrng.init(41);
    const rnd = prng.random();
    const gu_codes = try a.alloc(u8, l.experts * 2 * l.inter * l.hidden);
    defer a.free(gu_codes);
    const dn_codes = try a.alloc(u8, l.experts * l.hidden * l.inter);
    defer a.free(dn_codes);
    const gu_sc = try a.alloc(f16, gu_codes.len / 128);
    defer a.free(gu_sc);
    const dn_sc = try a.alloc(f16, dn_codes.len / 128);
    defer a.free(dn_sc);
    for (gu_codes) |*c| c.* = rnd.int(u3);
    for (dn_codes) |*c| c.* = rnd.int(u4);
    for (gu_sc) |*s| s.* = @floatCast(rnd.float(f32));
    for (dn_sc) |*s| s.* = @floatCast(rnd.float(f32));
    const layer = file[l.layerOffset(li)..][0..l.layerBytes(li)];
    const ngu = gu_codes.len / l.experts;
    const ndn = dn_codes.len / l.experts;
    for (0..l.experts) |e| {
        gl.putBpx(l, li, e, false, gu_codes[e * ngu ..][0..ngu], gu_sc[e * ngu / 128 ..][0 .. ngu / 128], layer);
        gl.putBpx(l, li, e, true, dn_codes[e * ndn ..][0..ndn], dn_sc[e * ndn / 128 ..][0 .. ndn / 128], layer);
    }
    var got: [256]u8 = undefined;
    for (0..l.experts) |e| {
        const gm: bp3.Bp3Matrix = .{ .rows = 2 * l.inter, .cols = l.hidden, .n_groups = l.hidden / 128, .n_row_tiles = 2 * l.inter / 8, .planes = file.ptr + l.guPlanesAt(li, e), .scales_f16 = @ptrCast(@alignCast(file.ptr + l.guScalesAt(li, e))), .zeros_f16 = null };
        for (0..gm.rows) |r| {
            bpx.bp3Row(&gm, r, got[0..l.hidden]);
            try testing.expectEqualSlices(u8, gu_codes[e * ngu + r * l.hidden ..][0..l.hidden], got[0..l.hidden]);
            for (0..gm.n_groups) |g| {
                const want: f16 = @floatCast(2.0 * @as(f32, gu_sc[e * ngu / 128 + r * gm.n_groups + g]));
                try testing.expectEqual(@as(u16, @bitCast(want)), bpx.scaleAt(gm.scales_f16, r, g, gm.n_groups));
            }
        }
        const dm: q4.Q4Matrix = .{ .rows = l.hidden, .cols = l.inter, .n_groups = l.inter / 128, .n_row_tiles = l.hidden / 8, .nibbles = file.ptr + l.dnDataAt(li, e), .scales_f16 = @ptrCast(@alignCast(file.ptr + l.dnScalesAt(li, e))), .zeros_f16 = null };
        for (0..dm.rows) |r| {
            bpx.q4Row(&dm, r, got[0..l.inter]);
            try testing.expectEqualSlices(u8, dn_codes[e * ndn + r * l.inter ..][0..l.inter], got[0..l.inter]);
            const want: f16 = @floatCast(2.0 * @as(f32, dn_sc[e * ndn / 128 + r]));
            try testing.expectEqual(@as(u16, @bitCast(want)), bpx.scaleAt(dm.scales_f16, r, 0, 1));
        }
    }
    // layer 0 untouched
    try testing.expect(std.mem.allEqual(u8, file[0..l.layerOffset(li)], 0));
}

test "streamed Hessian matches in-memory: Gram and codes bit-identical; spilled walk streams" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(77);
    const rows: usize = 32;
    const d: usize = 256;
    const n: usize = 700;
    const w = try a.alloc(f32, rows * d);
    defer a.free(w);
    for (w) |*v| v.* = prng.random().floatNorm(f32) * 0.1;
    const x = try a.alloc(f32, n * d);
    defer a.free(x);
    for (0..n) |t| {
        const z = prng.random().floatNorm(f32);
        for (0..d) |j| x[t * d + j] = z * @as(f32, @floatFromInt(j % 5)) + prng.random().floatNorm(f32);
    }
    const f: @import("qmat.zig").Format = .{ .bits = 3, .levels = 8, .group = 128 };
    var e1: [rows * d]f32 = undefined;
    var c1: [rows * d]u8 = undefined;
    var s1: [rows * d / 128]f16 = undefined;
    const st1 = try gl.quantW(a, .gptq, f, rows, d, w, x, n, null, .{}, &e1, &c1, &s1);
    // streamed: flush every 256 rows through gramAdd
    const hsum = try a.alloc(f32, d * d);
    defer a.free(hsum);
    @memset(hsum, 0);
    const xt = try a.alloc(f32, d * 256);
    defer a.free(xt);
    var consumed: usize = 0;
    while (consumed < n) {
        const k = @min(256, n - consumed);
        gptq.gramAdd(x[consumed * d ..][0 .. k * d], k, d, xt, hsum, 1);
        consumed += k;
    }
    const href = try a.alloc(f32, d * d);
    defer a.free(href);
    const xt2 = try a.alloc(f32, d * n);
    defer a.free(xt2);
    gptq.gram(x, n, d, xt2, href);
    try testing.expectEqualSlices(f32, href, hsum);
    var e2: [rows * d]f32 = undefined;
    var c2: [rows * d]u8 = undefined;
    var s2: [rows * d / 128]f16 = undefined;
    const st2 = try gl.quantWH(a, f, rows, d, w, n, null, .{}, hsum, &e2, &c2, &s2);
    try testing.expectEqualSlices(u8, &c1, &c2);
    try testing.expectEqualSlices(f16, &s1, &s2);
    try testing.expectApproxEqAbs(st1[1], st2[1], 1e-6 * (1 + @abs(st1[1]))); // outErrH vs outErr: ulps
    // StreamH through its hook, tiny model (H=48, I=64 there): counts and Grams match Collector
    var ckpt = mz.Checkpoint.init(a);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(a, &ckpt, mz.testdata.config);
    defer model.deinit();
    const c = &model.cfg;
    var sh = try gl.StreamH.init(a, &model, 0);
    defer sh.deinit();
    var base: usize = 0;
    var col = try gl.Collector.init(a, &model, &base);
    defer col.deinit();
    const hh = sh.hook();
    const ch = col.hook();
    const hn = 600;
    for (0..hn) |t| {
        var xs: [4096]f32 = undefined;
        var act: [4096]f32 = undefined;
        const e: usize = t % c.num_experts;
        for (xs[0..c.hidden_size]) |*v| v.* = prng.random().floatNorm(f32);
        for (act[0..c.moe_inter]) |*v| v.* = prng.random().floatNorm(f32);
        const slot = [1]u32{@intCast(t * c.top_k)};
        hh.expert(hh.ctx, e, &slot, xs[0..c.hidden_size], act[0..c.moe_inter]);
        ch.expert(ch.ctx, e, &slot, xs[0..c.hidden_size], act[0..c.moe_inter]);
        hh.tokens(hh.ctx, xs[0..c.hidden_size]);
        ch.tokens(ch.ctx, xs[0..c.hidden_size]);
    }
    try sh.flushAll();
    try testing.expect(!sh.failed and !col.failed);
    for (0..c.num_experts) |e| {
        try testing.expectEqual(col.count(e), sh.counts[e]);
        const xh = try a.alloc(f32, c.hidden_size * c.hidden_size);
        defer a.free(xh);
        const xxt = try a.alloc(f32, c.hidden_size * @max(1, col.count(e)));
        defer a.free(xxt);
        gptq.gram(col.xs[e].items, col.count(e), c.hidden_size, xxt, xh);
        try testing.expectEqualSlices(f32, xh, sh.hgu[e * c.hidden_size * c.hidden_size ..][0 .. c.hidden_size * c.hidden_size]);
        const ah = try a.alloc(f32, c.moe_inter * c.moe_inter);
        defer a.free(ah);
        const axt = try a.alloc(f32, c.moe_inter * @max(1, col.count(e)));
        defer a.free(axt);
        gptq.gram(col.act[e].items, col.count(e), c.moe_inter, axt, ah);
        try testing.expectEqualSlices(f32, ah, sh.hdn[e * c.moe_inter * c.moe_inter ..][0 .. c.moe_inter * c.moe_inter]);
    }
    const iall_ref = try gl.avgRows(a, null, col.all.items, c.hidden_size);
    defer a.free(iall_ref);
    const iall_got = try a.alloc(f32, c.hidden_size * c.hidden_size);
    defer a.free(iall_got);
    for (sh.iall, iall_got) |v, *o| o.* = v / @as(f32, @floatFromInt(hn));
    // avgRows sums 256-row block Grams in order; sh.iall accumulated the same blocks
    // one gramAdd at a time and is scaled by 1/hn here while avgGram scales by mean:
    // both are the block sums / hn, bit-identical when hn is a power of two -- 600 is
    // not, so they agree within ulps (the Grams themselves are bit-identical).
    for (iall_ref, iall_got) |r, g| try testing.expectApproxEqAbs(r, g, 1e-6 * (1 + @abs(r)));
    // spilled Walk: cap below token count, streams read back equal
    var st = try mz.State.init(a, &model);
    defer st.deinit();
    st.bf16_experts = true;
    const ids = try a.alloc(u32, 300);
    defer a.free(ids);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(c.vocab_size));
    var wk = try @import("walk.zig").Walk.initCap(a, &model, &st, ids, 128, 50, 37, null);
    defer wk.deinit();
    try testing.expect(wk.spill != null);
    for (0..model.layers.len) |li| try wk.layer(li);
    const row = try a.alloc(f32, wk.streamsDim());
    defer a.free(row);
    try wk.streamRow(200, row);
    try testing.expect(row[0] != 0);
}

test "quantW below min_tokens falls back to diag-weighted rounding" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    const rows = 8;
    const d = 128;
    var w: [rows * d]f32 = undefined;
    for (&w) |*v| v.* = prng.random().floatNorm(f32);
    var x: [3 * d]f32 = undefined;
    for (&x) |*v| v.* = prng.random().floatNorm(f32);
    const f: @import("qmat.zig").Format = .{ .bits = 3, .levels = 8, .group = 128 };
    var e1: [rows * d]f32 = undefined;
    var c1: [rows * d]u8 = undefined;
    var s1: [rows]f16 = undefined;
    var e2 = e1;
    var c2 = c1;
    var s2 = s1;
    _ = try gl.quantW(a, .gptq, f, rows, d, &w, &x, 3, null, .{ .min_tokens = 4 }, &e1, &c1, &s1);
    _ = try gl.quantW(a, .rtn, f, rows, d, &w, &x, 3, null, .{}, &e2, &c2, &s2);
    try testing.expectEqualSlices(u8, &c2, &c1);
    _ = try gl.quantW(a, .gptq, f, rows, d, &w, &x, 3, null, .{ .min_tokens = 3 }, &e1, &c1, &s1);
    try testing.expect(!std.mem.eql(u8, &c2, &c1));
}

test "ZINC_BF16_DOWN keeps down BF16 under a qmat experts file" {
    const gpa = testing.allocator;
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    const fmt: @import("qmat.zig").Format = .{ .bits = 2, .levels = 3 };
    const l = xfile.Layout.forModel(&model, fmt, fmt);
    const bytes = try gpa.alloc(u8, l.fileBytes());
    defer gpa.free(bytes);
    var s: xwrite.MemSink = .{ .bytes = bytes };
    _ = try xwrite.fill(gpa, null, &model, l, .{}, null, false, &s, null);
    _ = try xfile.attach(&model, bytes);
    const moe = @import("moe.zig");
    defer moe.bf16_down = null;
    moe.bf16_down = false;
    const both = try meanKl(gpa, &model);
    moe.bf16_down = true;
    const gu_only = try meanKl(gpa, &model);
    try testing.expect(gu_only > 0 and gu_only < both);
}

test "probe runs on the tiny model and reports every matrix" {
    const gpa = testing.allocator;
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    var prng = std.Random.DefaultPrng.init(32);
    const ids = try gpa.alloc(u32, 600);
    defer gpa.free(ids);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    var st = try mz.State.init(gpa, &model);
    defer st.deinit();
    st.bf16_experts = true;
    var buf: std.Io.Writer.Allocating = .init(gpa);
    defer buf.deinit();
    try @import("gptq_probe.zig").run(gpa, null, &model, &st, ids, 2, .{ .window = 200, .chunk = 64 }, false, 4, &.{ 4, 8 }, &buf.writer);
    const s = buf.written();
    try testing.expect(std.mem.indexOf(u8, s, "all held out") != null and std.mem.indexOf(u8, s, "down 8-bit") != null);
    buf.clearRetainingCapacity();
    try @import("gptq_probe.zig").run(gpa, null, &model, &st, ids, 2, .{ .window = 200, .chunk = 64, .refine = 2 }, false, 4, &.{4}, &buf.writer);
    try testing.expect(std.mem.indexOf(u8, buf.written(), "GPTQ + refinement") != null);
}

test "expert-balanced calibration: twice the tokens with a cap raises the rarest expert's count" {
    const gpa = testing.allocator;
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    const c = &model.cfg;
    const E = c.num_experts;
    const base_tokens = 600;
    var counts: [2][]usize = undefined;
    var kept: [2]usize = .{ 0, 0 };
    for (0..2) |m| {
        var base: usize = 0;
        var col = try gl.Collector.init(gpa, &model, &base);
        defer col.deinit();
        const h = col.hook();
        var prng = std.Random.DefaultPrng.init(4);
        const x = try gpa.alloc(f32, c.hidden_size);
        defer gpa.free(x);
        @memset(x, 1);
        const act = try gpa.alloc(f32, c.moe_inter);
        defer gpa.free(act);
        @memset(act, 1);
        // skewed routing: expert e with weight 1 / (e + 1)^2, one slot a token
        for (0..base_tokens * (m + 1)) |t| {
            var u = prng.random().float(f32) * 1.5498;
            var e: usize = 0;
            while (e + 1 < E) : (e += 1) {
                const p = 1 / @as(f32, @floatFromInt((e + 1) * (e + 1)));
                if (u < p) break;
                u -= p;
            }
            const slot = [1]u32{@intCast(t * c.top_k)};
            h.expert(h.ctx, e, &slot, x, act);
        }
        if (m == 1) col.capTo(2 * base_tokens / E);
        counts[m] = try gpa.alloc(usize, E);
        for (counts[m], 0..) |*n, e| {
            n.* = col.count(e);
            kept[m] += n.*;
            try testing.expectEqual(n.* * c.hidden_size, col.xs[e].items.len);
            try testing.expectEqual(n.* * c.moe_inter, col.act[e].items.len);
        }
    }
    defer for (counts) |n| gpa.free(n);
    const lo = [2]usize{ std.mem.min(usize, counts[0]), std.mem.min(usize, counts[1]) };
    try testing.expect(lo[1] > lo[0]);
    try testing.expect(kept[1] < 2 * kept[0]); // the common experts stay capped
    for (counts[1]) |n| try testing.expect(n <= 2 * base_tokens / E);
}

test "StreamH flushes exactly 256 rows regardless of hook chunk sizes" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(99);
    var ckpt = mz.Checkpoint.init(a);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(a, &ckpt, mz.testdata.config);
    defer model.deinit();
    const c = &model.cfg;
    var sh = try gl.StreamH.init(a, &model, 0);
    defer sh.deinit();
    // feed expert 0 in unaligned bites (1, then 300, then 200): 501 rows total
    const total: usize = 501;
    const xs_all = try a.alloc(f32, total * c.hidden_size);
    defer a.free(xs_all);
    const act_all = try a.alloc(f32, total * c.moe_inter);
    defer a.free(act_all);
    for (xs_all) |*v| v.* = prng.random().floatNorm(f32);
    for (act_all) |*v| v.* = prng.random().floatNorm(f32);
    var fed: usize = 0;
    for ([_]usize{ 1, 300, 200 }) |bite| {
        try sh.add(0, xs_all[fed * c.hidden_size ..][0 .. bite * c.hidden_size], act_all[fed * c.moe_inter ..][0 .. bite * c.moe_inter]);
        fed += bite;
        // after each bite the buffered remainder is < 256 rows (exact-256 flushes)
        try testing.expect(sh.bp[0].items.len / c.hidden_size < 256);
        try testing.expect(sh.ba[0].items.len / c.moe_inter < 256);
    }
    try sh.flushAll();
    // reference: one Gram over all rows, and 256-block sums -- must agree bit for bit
    const xt = try a.alloc(f32, c.hidden_size * total);
    defer a.free(xt);
    const href = try a.alloc(f32, c.hidden_size * c.hidden_size);
    defer a.free(href);
    gptq.gram(xs_all, total, c.hidden_size, xt, href);
    try testing.expectEqualSlices(f32, href, sh.hgu[0 .. c.hidden_size * c.hidden_size]);
    // iall: tokens fed in unaligned bites through the hook
    var sh2 = try gl.StreamH.init(a, &model, 0);
    defer sh2.deinit();
    const hh = sh2.hook();
    fed = 0;
    for ([_]usize{ 37, 333, 131 }) |bite| {
        hh.tokens(hh.ctx, xs_all[fed * c.hidden_size ..][0 .. bite * c.hidden_size]);
        fed += bite;
        try testing.expect(sh2.iall_buf.items.len / c.hidden_size < 256);
    }
    try sh2.flushAll();
    const n2 = fed;
    const xt2 = try a.alloc(f32, c.hidden_size * n2);
    defer a.free(xt2);
    const href2 = try a.alloc(f32, c.hidden_size * c.hidden_size);
    defer a.free(href2);
    gptq.gram(xs_all[0 .. n2 * c.hidden_size], n2, c.hidden_size, xt2, href2);
    try testing.expectEqualSlices(f32, href2, sh2.iall);
}

test "streamed averages are in the rotated basis (StreamH rotates rows on arrival)" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    var prng = std.Random.DefaultPrng.init(7);
    var ckpt = mz.Checkpoint.init(al);
    defer ckpt.deinit();
    try ckpt.addSafetensors(try rott.widen(al));
    var model = try mz.Model.init(al, &ckpt, try rott.wideConfig(al));
    defer model.deinit();
    const c = &model.cfg;
    // tiny dims are not powers of two; the widened model is (128/128), rot needs both
    try testing.expect(rot.ok(c.hidden_size) and rot.ok(c.moe_inter));
    const r = try rot.Rot.init(a, rot.default_seed, 0, c.hidden_size, c.moe_inter);
    defer r.deinit(a);
    var sh = try gl.StreamH.init(a, &model, 0);
    defer sh.deinit();
    sh.rot_gu = r.gu;
    sh.rot_dn = r.dn;
    const hh = sh.hook();
    const n: usize = 300;
    const xs = try a.alloc(f32, n * c.hidden_size);
    defer a.free(xs);
    const act = try a.alloc(f32, n * c.moe_inter);
    defer a.free(act);
    for (xs) |*v| v.* = prng.random().floatNorm(f32);
    for (act) |*v| v.* = prng.random().floatNorm(f32);
    // expert 0 gets an outlier row late in the feed; tokens see the same rows
    for (0..n) |t| {
        const slot = [1]u32{@intCast(t * c.top_k)};
        hh.expert(hh.ctx, 0, &slot, xs[t * c.hidden_size ..][0..c.hidden_size], act[t * c.moe_inter ..][0..c.moe_inter]);
        hh.tokens(hh.ctx, xs[t * c.hidden_size ..][0..c.hidden_size]);
    }
    try sh.flushAll();
    // reference: rotate the rows, then Gram (what rotateInputs + avgRows do in memory)
    const rx = try a.dupe(f32, xs);
    defer a.free(rx);
    rot.rotateRows(r.gu, rx);
    const ract = try a.dupe(f32, act);
    defer a.free(ract);
    rot.rotateRows(r.dn, ract);
    const xt = try a.alloc(f32, c.hidden_size * n);
    defer a.free(xt);
    const hue = try a.alloc(f32, c.hidden_size * c.hidden_size);
    defer a.free(hue);
    gptq.gram(rx, n, c.hidden_size, xt, hue);
    try testing.expectEqualSlices(f32, hue, sh.hgu[0 .. c.hidden_size * c.hidden_size]);
    try testing.expectEqualSlices(f32, hue, sh.iall); // avg basis == expert basis
    const xt2 = try a.alloc(f32, c.moe_inter * n);
    defer a.free(xt2);
    const hdn = try a.alloc(f32, c.moe_inter * c.moe_inter);
    defer a.free(hdn);
    gptq.gram(ract, n, c.moe_inter, xt2, hdn);
    try testing.expectEqualSlices(f32, hdn, sh.hdn[0 .. c.moe_inter * c.moe_inter]);
    // and avgRows over the rotated rows equals the streamed iall (order included)
    const avg = try gl.avgRows(a, null, rx, c.hidden_size);
    defer a.free(avg);
    for (avg, sh.iall) |av, iv| try testing.expectApproxEqAbs(av, iv / @as(f32, @floatFromInt(n)), 1e-6 * (1 + @abs(av)));
}

fn wideModel(a: std.mem.Allocator) !struct { ck: mz.Checkpoint, model: mz.Model } {
    var ck = mz.Checkpoint.init(a);
    errdefer ck.deinit();
    try ck.addSafetensors(try rott.widen(a));
    var m = try mz.Model.init(a, &ck, try rott.wideConfig(a));
    errdefer m.deinit();
    return .{ .ck = ck, .model = m };
}

test "error table counts are routed counts before capTo (item 6)" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const al = arena.allocator();
    var w = try wideModel(al);
    defer w.model.deinit();
    defer w.ck.deinit();
    const model = &w.model;
    const L = model.layers.len;
    const E = model.cfg.num_experts;
    var prng = std.Random.DefaultPrng.init(9);
    const ids = try al.alloc(u32, 512);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    var st = try mz.State.init(gpa, model);
    defer st.deinit();
    st.bf16_experts = true;
    var t: @import("xerr.zig").Table = .{ .layers = L, .experts = E, .hidden = model.cfg.hidden_size, .inter = model.cfg.moe_inter, .rotated = false, .samples = 2, .per_expert = try al.alloc(@import("xerr.zig").PerExpert, L * E), .rows = try al.alloc(@import("xerr.zig").Row, L) };
    const l = bpx.Layout.forModel(model);
    var dead: xwrite.MemSink = .{ .bytes = &.{} };
    _ = try gl.fill(gpa, null, model, &st, ids, .{ .window = 256, .chunk = 100, .cap = 1, .errors = &t, .err_samples = 2, .write = false }, .{ .bpx = l }, &dead, null);
    var total: usize = 0;
    var over_cap: usize = 0;
    for (t.per_expert.?) |pe| {
        total += pe.count;
        if (pe.count > 1) over_cap += 1;
    }
    // with cap=1 the stored rows hold 1 token/expert, but the counts are traffic:
    // some expert routed more than once in 512 tokens x top_k, in some layer
    try testing.expect(total > @as(usize, L) * E); // > 1 per (layer,expert) on average is wrong; total routed >> kept
    try testing.expect(over_cap > 0);
}

test "streamed per-expert plan quantizes each expert on its own grid; header+table from every path; seed hashes per-expert kinds (item 3)" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    var w = try wideModel(al);
    defer w.model.deinit();
    defer w.ck.deinit();
    const model = &w.model;
    const L = model.layers.len;
    const E = model.cfg.num_experts;
    var lay = bpx.Layout.forModel(model);
    const gu_e = try al.alloc(bpx.Kind, L * E);
    const dn_e = try al.alloc(bpx.Kind, L * E);
    for (0..L) |li| {
        for (0..E) |e| {
            gu_e[li * E + e] = if (e % 2 == 0) .bp2 else .q4;
            dn_e[li * E + e] = if (e % 2 == 0) .bp3 else .q4;
            if (e == 0) {
                lay.plan.gu[li] = gu_e[li * E + e];
                lay.plan.dn[li] = dn_e[li * E + e];
            }
        }
    }
    lay.plan.gu_e = gu_e;
    lay.plan.dn_e = dn_e;
    var prng = std.Random.DefaultPrng.init(77);
    const ids = try al.alloc(u32, 512);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    var st = try mz.State.init(a, model);
    defer st.deinit();
    st.bf16_experts = true;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dirbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try al.dupe(u8, dirbuf[0..try tmp.dir.realPath(testing.io, &dirbuf)]);
    const o_str: gl.Options = .{ .window = 256, .chunk = 100, .min_tokens = 4, .stream_dir = try std.fmt.allocPrint(al, "{s}/s", .{dir}) };
    const bytes = try al.alignedAlloc(u8, .@"64", lay.fileBytes());
    @memset(bytes, 0);
    var sink: xwrite.MemSink = .{ .bytes = bytes };
    _ = try gl.fill(a, null, model, &st, ids, o_str, .{ .bpx = lay }, &sink, null);
    const h = std.mem.bytesToValue(bpx.Header, bytes[0..@sizeOf(bpx.Header)]);
    try testing.expectEqual(@as(u32, 4), h.version);
    try bpx.attach(model, bytes);
    for (model.layers, 0..) |layer, li| {
        for (0..E) |e| {
            try testing.expectEqual(gu_e[li * E + e], layer.moe.bp.?.gu[e].kind);
            try testing.expectEqual(dn_e[li * E + e], layer.moe.bp.?.dn[e].kind);
        }
    }
    // header() emits header + padded kind table identically on every path, and
    // two plans differing only in a non-zero expert's kind hash differently
    var hb1: [gl.header_max]u8 = undefined;
    var hb2: [gl.header_max]u8 = undefined;
    const head1 = gl.header(.{}, .{ .bpx = lay }, xfile.fingerprint(model), &hb1);
    try testing.expectEqualSlices(u8, bytes[0..head1.len], head1);
    try testing.expectEqual(@as(usize, 4096), lay.kindTableBytes());
    var lay2 = lay;
    const gu2 = try al.dupe(bpx.Kind, gu_e);
    gu2[1] = .bp3;
    lay2.plan.gu_e = gu2;
    const head2 = gl.header(.{}, .{ .bpx = lay2 }, xfile.fingerprint(model), &hb2);
    try testing.expect(!std.mem.eql(u8, head1, head2));
    const s1 = gl.ckptSeedForTest(model, ids, .{}, .{ .bpx = lay });
    const s2 = gl.ckptSeedForTest(model, ids, .{}, .{ .bpx = lay2 });
    try testing.expect(s1 != s2);
}

test "end-to-end: fill vs fillStreamed with --rotate, multi-row chunks, unaligned feeds, avg on" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    var w = try wideModel(al);
    defer w.model.deinit();
    defer w.ck.deinit();
    const model = &w.model;
    const l = bpx.Layout.forModel(model);
    try testing.expect(l.ok() and rot.ok(l.hidden) and rot.ok(l.inter));
    var prng = std.Random.DefaultPrng.init(1234);
    const ids = try al.alloc(u32, 900);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    var st = try mz.State.init(a, model);
    defer st.deinit();
    st.bf16_experts = true;
    // chunk does not divide the feeds: hook calls arrive multi-row and unaligned
    const chunk: usize = 77;
    const o_mem: gl.Options = .{ .window = 256, .chunk = chunk, .rot_seed = rot.default_seed };
    var o_str = o_mem;
    var dirbuf: [std.fs.max_path_bytes]u8 = undefined;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try al.dupe(u8, dirbuf[0..try tmp.dir.realPath(testing.io, &dirbuf)]);
    o_str.stream_dir = try std.fmt.allocPrint(al, "{s}/stream", .{dir});
    const want = try al.alignedAlloc(u8, .@"64", l.fileBytes());
    const got = try al.alignedAlloc(u8, .@"64", l.fileBytes());
    @memset(want, 0);
    @memset(got, 0);
    var s1: xwrite.MemSink = .{ .bytes = want };
    _ = try gl.fill(a, null, model, &st, ids, o_mem, .{ .bpx = l }, &s1, null);
    var s2: xwrite.MemSink = .{ .bytes = got };
    _ = try gl.fill(a, null, model, &st, ids, o_str, .{ .bpx = l }, &s2, null);
    // bit-identical: stated tolerance is zero (same 256-row block order, rotated rows)
    try testing.expectEqualSlices(u8, want, got);
}

test "resume equals an uninterrupted streamed run (checkpointed layers walked, collect off)" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    var w = try wideModel(al);
    defer w.model.deinit();
    defer w.ck.deinit();
    const model = &w.model;
    const l = bpx.Layout.forModel(model);
    var prng = std.Random.DefaultPrng.init(555);
    const ids = try al.alloc(u32, 700);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    var st = try mz.State.init(a, model);
    defer st.deinit();
    st.bf16_experts = true;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dirbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try al.dupe(u8, dirbuf[0..try tmp.dir.realPath(testing.io, &dirbuf)]);
    const sdir = try std.fmt.allocPrint(al, "{s}/stream", .{dir});
    const o: gl.Options = .{ .window = 256, .chunk = 100, .rot_seed = rot.default_seed, .stream_dir = sdir };
    const full = try al.alignedAlloc(u8, .@"64", l.fileBytes());
    const resumed = try al.alignedAlloc(u8, .@"64", l.fileBytes());
    @memset(full, 0);
    @memset(resumed, 0);
    // uninterrupted run in its own fresh stream dir
    var o_full = o;
    o_full.stream_dir = try std.fmt.allocPrint(al, "{s}/full", .{dir});
    var sf: xwrite.MemSink = .{ .bytes = full };
    _ = try gl.fill(a, null, model, &st, ids, o_full, .{ .bpx = l }, &sf, null);
    // seed sdir with the first two layers' checkpoints from the full run's dir
    {
        const io = testing.io;
        try std.Io.Dir.cwd().createDirPath(io, sdir);
        var dit = (try std.Io.Dir.cwd().openDir(io, o_full.stream_dir.?, .{ .iterate = true })).iterate();
        var copied: usize = 0;
        while (try dit.next(io)) |ent| {
            if (std.mem.startsWith(u8, ent.name, "layer0-") or std.mem.startsWith(u8, ent.name, "layer1-")) {
                const bytes = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(al, "{s}/{s}", .{ o_full.stream_dir.?, ent.name }), al, .limited(1 << 30));
                try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(al, "{s}/{s}", .{ sdir, ent.name }), .data = bytes });
                copied += 1;
            }
        }
        try testing.expect(copied >= 2);
    }
    var sr: xwrite.MemSink = .{ .bytes = resumed };
    _ = try gl.fill(a, null, model, &st, ids, o, .{ .bpx = l }, &sr, null);
    try testing.expectEqualSlices(u8, full, resumed);
}

test "a per-expert plan whose kind table outgrows the header buffer is refused, not written past it" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const al = arena.allocator();
    var w = try wideModel(al);
    defer w.model.deinit();
    defer w.ck.deinit();
    var lay = bpx.Layout.forModel(&w.model);
    lay.layers = 64;
    lay.experts = 64; // 2 * 4096 table bytes
    lay.plan.gu_e = try al.alloc(bpx.Kind, 1);
    try testing.expect(!gl.tableFits(.{ .bpx = lay }));
    var st = try mz.State.init(a, &w.model);
    defer st.deinit();
    var sink: xwrite.MemSink = .{ .bytes = &.{} };
    try testing.expectError(error.KindTableTooLarge, gl.fill(a, null, &w.model, &st, &.{}, .{}, .{ .bpx = lay }, &sink, null));
}

test "the probes refuse --rotate on sizes that are not powers of two (hidden 48 here)" {
    const a = testing.allocator;
    var ck = mz.Checkpoint.init(a);
    defer ck.deinit();
    try ck.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(a, &ck, mz.testdata.config);
    defer model.deinit();
    var st = try mz.State.init(a, &model);
    defer st.deinit();
    var sink: std.Io.Writer.Allocating = .init(a);
    defer sink.deinit();
    const o: gl.Options = .{ .rot_seed = 1 };
    try testing.expect(!@import("rot.zig").ok(model.cfg.hidden_size) or !@import("rot.zig").ok(model.cfg.moe_inter));
    try testing.expectError(error.RotateNeedsPowerOfTwo, @import("gptq_probe.zig").run(a, null, &model, &st, &.{}, 0, o, false, 1, &.{}, &sink.writer));
    try testing.expectError(error.RotateNeedsPowerOfTwo, @import("xtune_probe.zig").run(a, null, &model, &st, &.{}, 0, o, &.{}, 1, &sink.writer));
}

test "GPTQ q6 and q8s: H = I gives quantExpertKind's bytes; every code survives pack and unpack; the gemv matches the float dot" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(468);
    const rnd = prng.random();
    const rows = 16;
    const d = 256;
    const ng = d / 128;
    const w = try a.alloc(f32, rows * d);
    defer a.free(w);
    for (w) |*v| v.* = rnd.floatNorm(f32);
    const e = try a.alloc(f32, rows * d);
    defer a.free(e);
    const codes = try a.alloc(u8, rows * d);
    defer a.free(codes);
    const scales = try a.alloc(f16, rows * ng);
    defer a.free(scales);
    const m: Mat = .{ .enc = .f32, .rows = rows, .cols = d, .data = std.mem.sliceAsBytes(w) };
    const h = try a.alloc(f32, d * d + 128 * d + d + rows * 128);
    defer a.free(h);
    for ([_]bpx.Kind{ .q6, .q8s }) |kind| {
        const f = kind.format();
        try testing.expectEqual(kind.levels(), f.levels);
        const nbytes = rows / 8 * ng * kind.tileBytes();
        const data = try a.alloc(u8, 2 * nbytes);
        defer a.free(data);
        const sc = try a.alloc(u16, 2 * rows * ng);
        defer a.free(sc);
        @memset(h[0 .. d * d], 0);
        for (0..d) |i| h[i * d + i] = 1;
        const v = h[d * d + 128 * d ..][0..d];
        try gptq.prepare(h[0 .. d * d], d, 0, h[d * d ..][0 .. 128 * d], v);
        _ = gptq.solve(f, rows, d, w, h[0 .. d * d], v, e, h[d * d + 128 * d + d ..], codes, scales);
        gl.packBpx(kind, rows, d, codes, scales, data[0..nbytes], sc[0 .. rows * ng]);
        _ = bpx.quantExpertKind(null, m, 0, rows, kind, null, null, data[nbytes..], sc[rows * ng ..]);
        try testing.expectEqualSlices(u8, data[nbytes..], data[0..nbytes]);
        try testing.expectEqualSlices(u16, sc[rows * ng ..], sc[0 .. rows * ng]);
        var top: u8 = 0;
        for (codes) |c| top = @max(top, c);
        try testing.expect(top >= 16 and top < kind.levels()); // the high part carries codes
        const xm = bpx.XMat.init(kind, rows, d, data.ptr, sc.ptr);
        var got: [d]u8 = undefined;
        for (0..rows) |r| for (0..ng) |g| {
            bpx.xmat.unpack(kind, data[((r / 8) * ng + g) * kind.tileBytes() ..][0..kind.tileBytes()], r % 8, got[0..128]);
            try testing.expectEqualSlices(u8, codes[r * d + g * 128 ..][0..128], got[0..128]);
        };
        var xa: [d]f32 = undefined;
        for (&xa) |*vv| vv.* = rnd.floatNorm(f32);
        var aq: [d]i8 align(64) = undefined;
        var sum: [2 * ng]i32 = undefined;
        var s: [2 * ng]f32 = undefined;
        bpx.quantAct(&xa, &aq, &sum, &s);
        var y: [rows]f32 = undefined;
        bpx.xmat.gemv(&xm, &aq, &sum, &s, &y);
        for (0..rows) |r| {
            var ref: f64 = 0;
            for (0..d) |j| ref += @as(f64, w[r * d + j] - e[r * d + j]) * @as(f64, @as(f32, @floatFromInt(aq[j])) * s[j / bpx.ag]);
            try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), y[r], 2e-3 * (1 + @abs(y[r])));
        }
    }
}
