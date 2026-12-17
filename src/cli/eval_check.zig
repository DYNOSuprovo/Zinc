//! `zn eval check`: the scorers on reference answers, no model. HumanEval+ canonical
//! solutions must pass in the sandbox, BFCL ground truths must match, GSM8K answers must
//! parse, LiveCodeBench tests must decode, RULER samples must hold their answers.
const std = @import("std");
const ev = @import("eval.zig");
const man = @import("../eval/manifest.zig");
const math = @import("../eval/math.zig");
const gsm8k = @import("../eval/gsm8k.zig");
const heplus = @import("../eval/heplus.zig");
const lcb = @import("../eval/lcb.zig");
const bfcl = @import("../eval/bfcl.zig");
const ruler = @import("../eval/ruler.zig");
const bench = @import("../eval/bench.zig");
const judge = @import("../eval/judge.zig");
const Value = std.json.Value;

pub fn run(io: std.Io, a: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var only: []const u8 = "";
    var src_arg: []const u8 = "evals";
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--only")) only = args[i + 1] else if (std.mem.eql(u8, args[i], "--data")) src_arg = args[i + 1] else return badFlag(out, args[i]);
    }
    if (i != args.len) return usage(out);
    const dir = try ev.evalsDir(io, a);
    const m = try man.load(io, a, try std.fs.path.join(a, &.{ ev.findData(io, a, src_arg), "manifest.json" }));
    const o: bench.Opts = .{ .only = only };
    var bad: usize = 0;
    const file = struct {
        fn f(io_: std.Io, al: std.mem.Allocator, mm: man.Manifest, d: []const u8, name: []const u8) ![]const u8 {
            return std.Io.Dir.cwd().readFileAlloc(io_, try man.path(al, d, mm.dataset(name) orelse return error.NotInManifest), al, .limited(1 << 30));
        }
    }.f;
    if (o.wants("gsm8k")) if (try suiteOf(out, m, "gsm8k", &bad)) |su| {
        const items = try gsm8k.load(a, try file(io, a, m, dir, "gsm8k_test"), su.ids);
        for (items) |it| if (!math.same(it.a, it.a)) {
            bad += 1;
            try out.print("  gsm8k {s}: answer '{s}' is not a number\n", .{ it.id, it.a });
        };
        try out.print("gsm8k: {d} answers\n", .{items.len});
    };
    if (o.wants("humanevalplus")) if (try suiteOf(out, m, "humanevalplus", &bad)) |su| {
        if (judge.unavailable(a, io)) |why| { // no sandbox here: skip, the other suites still run
            try out.print("humanevalplus: skipped: {s}\n", .{why});
        } else {
            const work = try std.fs.path.join(a, &.{ dir, "work" });
            const tasks = try heplus.load(a, try file(io, a, m, dir, "humanevalplus"), su.ids);
            for (tasks) |x| {
                // as a model would reply: one fenced block, through the same program() a reply takes
                const reply = try std.mem.concat(a, u8, &.{ "```python\n", x.prompt, x.canonical_solution, "```\n" });
                const v = try heplus.score(io, a, work, x, try heplus.program(a, x, reply));
                // EvalPlus's own Newton find_zero leaves |poly| 2.3e-3 > atol 1e-4 on plus input 219
                if (!v.ok and std.mem.eql(u8, x.task_id, "HumanEval/32")) {
                    try out.print("  humanevalplus {s}: fails as upstream does ({s}): known\n", .{ x.task_id, v.why });
                } else if (!v.ok) {
                    bad += 1;
                    try out.print("  humanevalplus {s}: the canonical solution fails: {s}\n", .{ x.task_id, v.why });
                }
            }
            try out.print("humanevalplus: {d} canonical solutions run\n", .{tasks.len});
        }
    };
    if (o.wants("livecodebench")) if (try suiteOf(out, m, "livecodebench", &bad)) |su| {
        const items = try std.fs.path.join(a, &.{ dir, "data", "lcb", "items" });
        var tests: usize = 0;
        for (su.ids) |id| {
            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            const p = lcb.load(io, arena.allocator(), items, id) catch |e| {
                bad += 1;
                try out.print("  livecodebench {s}: {s}\n", .{ id, @errorName(e) });
                continue;
            };
            const f = lcb.files(arena.allocator(), p, "pass") catch |e| {
                bad += 1;
                try out.print("  livecodebench {s}: {s}\n", .{ id, @errorName(e) });
                continue;
            };
            tests += std.mem.count(u8, f[1].data, "\"input\":");
        }
        try out.print("livecodebench: {d} problems, {d} tests decode\n", .{ su.ids.len, tests });
    };
    for ([_]bfcl.Kind{ .simple, .multiple, .parallel }) |k| {
        const name = try std.fmt.allocPrint(a, "bfcl_{s}", .{@tagName(k)});
        if (!o.wants(name)) continue;
        const su = try suiteOf(out, m, name, &bad) orelse continue;
        const items = try bench.loadJsonl(bfcl.Item, a, try file(io, a, m, dir, name));
        const answers = try bench.loadJsonl(bfcl.Answer, a, try file(io, a, m, dir, try std.fmt.allocPrint(a, "{s}_answers", .{name})));
        const ids = su.ids;
        for (ids) |id| {
            const it = for (items) |x| {
                if (std.mem.eql(u8, x.id, id)) break x;
            } else return error.BadId;
            const ans = for (answers) |x| {
                if (std.mem.eql(u8, x.id, id)) break x;
            } else return error.BadId;
            var names: std.ArrayList([]const u8) = .empty;
            var argss: std.ArrayList([]const u8) = .empty;
            for (ans.ground_truth) |g| {
                const fname = g.object.keys()[0];
                const n = try a.dupe(u8, fname);
                std.mem.replaceScalar(u8, n, '.', '_');
                try names.append(a, n);
                try argss.append(a, try firstArgs(a, g.object.get(fname).?));
            }
            if (!bfcl.score(a, k, it, ans, names.items, argss.items)) {
                bad += 1;
                try out.print("  {s} {s}: the ground truth does not match: {s}\n", .{ name, id, argss.items[0] });
            }
        }
        try out.print("{s}: {d} ground truths\n", .{ name, ids.len });
    }
    if (o.wants("ruler")) if (try suiteOf(out, m, "ruler", &bad)) |su| {
        for (su.lengths) |len| for ([_]ruler.Task{ .niah_single, .niah_multikey, .vt }) |k| {
            const s = try ruler.generate(a, m.seed, k, len, 0, len * 3);
            if (!ruler.score(try std.mem.join(a, "\n", s.answers), s.answers)) bad += 1;
        };
        try out.print("ruler: samples generated\n", .{});
    };
    try out.print("zn eval check: {d} problems\n", .{bad});
    try out.flush();
    return if (bad == 0) 0 else 2;
}

/// The suite, or null (counted as a problem) when the manifest lacks it.
fn suiteOf(out: *std.Io.Writer, m: man.Manifest, name: []const u8, bad: *usize) !?man.Suite {
    if (m.suite(name)) |su| return su;
    bad.* += 1;
    try out.print("  {s}: not in the manifest\n", .{name});
    return null;
}

test "eval check: a suite missing from the manifest is a problem, not a panic" {
    var buf: [128]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    var bad: usize = 0;
    const m = try man.parse(std.testing.allocator, "{}");
    try std.testing.expect(try suiteOf(&w, m, "ruler", &bad) == null);
    try std.testing.expectEqual(@as(usize, 1), bad);
}

/// The first possible value of each parameter ("" = leave it out).
fn firstArgs(a: std.mem.Allocator, params: Value) ![]const u8 {
    var o: std.json.ObjectMap = .empty;
    var it = params.object.iterator();
    while (it.next()) |e| {
        const poss = e.value_ptr.*;
        if (poss != .array or poss.array.items.len == 0) continue;
        const v = poss.array.items[0];
        if (v == .string and v.string.len == 0) continue;
        try o.put(a, e.key_ptr.*, try strip(a, v));
    }
    return std.json.Stringify.valueAlloc(a, Value{ .object = o }, .{});
}

/// Nested dicts in answers hold lists of possibilities too: take the first of each.
fn strip(a: std.mem.Allocator, v: Value) !Value {
    // 1.0 must stay a float in the JSON text (Stringify writes it as 1)
    if (v == .float and v.float == @trunc(v.float) and @abs(v.float) < 1e15) return .{ .number_string = try std.fmt.allocPrint(a, "{d}.0", .{v.float}) };
    if (v == .array) {
        var l = std.json.Array.init(a);
        for (v.array.items) |x| try l.append(try strip(a, x));
        return .{ .array = l };
    }
    if (v != .object) return v;
    var o: std.json.ObjectMap = .empty;
    var it = v.object.iterator();
    while (it.next()) |e| {
        const p = e.value_ptr.*;
        if (p == .array and p.array.items.len > 0) {
            const x = p.array.items[0];
            if (x == .string and x.string.len == 0) continue;
            try o.put(a, e.key_ptr.*, try strip(a, x));
        } else try o.put(a, e.key_ptr.*, p);
    }
    return .{ .object = o };
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn eval check [--only gsm8k,humanevalplus,livecodebench,bfcl,ruler] [--data DIR]\n");
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "eval check", flag, "usage: zn eval check [--only gsm8k,humanevalplus,livecodebench,bfcl,ruler] [--data DIR]\n");
}
