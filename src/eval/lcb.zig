//! LiveCodeBench release_v6: the reply's program on the public and private tests in the
//! sandbox, LiveCodeBench's rules (lcb_runner/evaluation/testing_util.py): 6 s a test,
//! stdin problems compared by stripped lines (then as decimals), call-based ones by ==
//! on Solution().func_name(*args); the first failure ends it.
const std = @import("std");
const coding = @import("coding.zig");
const judge = @import("judge.zig");
const zipr = @import("../tools/zipr.zig");

pub const Problem = struct {
    question_id: []const u8,
    question_title: []const u8 = "",
    question_content: []const u8,
    starter_code: []const u8 = "",
    public_test_cases: []const u8,
    private_test_cases: []const u8,
    metadata: []const u8 = "{}",
};

pub const Test = struct { input: []const u8, output: []const u8, testtype: []const u8 = "stdin" };

/// A problem from its file (DIR/data/lcb/items/ID.json, written by fetch).
pub fn load(io: std.Io, a: std.mem.Allocator, items: []const u8, id: []const u8) !Problem {
    const p = try std.fmt.allocPrint(a, "{s}/{s}.json", .{ items, id });
    const body = try std.Io.Dir.cwd().readFileAlloc(io, p, a, .limited(64 << 20));
    return std.json.parseFromSliceLeaky(Problem, a, body, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
}

pub fn callBased(p: Problem) bool {
    return p.starter_code.len > 0;
}

/// LiveCodeBench's own prompt wording (no thinking-specific parts).
pub fn prompt(a: std.mem.Allocator, p: Problem) ![]u8 {
    const head = "You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.\n\nQuestion: ";
    if (callBased(p)) return std.fmt.allocPrint(a, "{s}{s}\n\nYou will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n```python\n{s}\n```\n", .{ head, p.question_content, p.starter_code });
    return std.fmt.allocPrint(a, "{s}{s}\n\nRead the inputs from stdin, solve the problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n", .{ head, p.question_content });
}

/// The private tests: base64, then zlib, then a pickle of one JSON string.
pub fn private(a: std.mem.Allocator, b64: []const u8) ![]const u8 {
    const dec = std.base64.standard.Decoder;
    const raw = try a.alloc(u8, try dec.calcSizeForSlice(b64));
    try dec.decode(raw, b64);
    return unpickleStr(try zipr.inflate(a, raw, .zlib, 512 << 20));
}

/// The one string of a protocol 2-5 pickle (PROTO, FRAME, a unicode opcode, ...).
/// Anything else is refused: the bytes are never handed to a real unpickler.
pub fn unpickleStr(p: []const u8) ![]const u8 {
    var i: usize = 0;
    if (p.len < 2 or p[0] != 0x80) return error.BadPickle;
    i = 2;
    if (i < p.len and p[i] == 0x95) i += 9; // FRAME, 8-byte length
    if (i >= p.len) return error.BadPickle;
    const op = p[i];
    i += 1;
    const n: usize = switch (op) {
        0x8c => if (i < p.len) blk: {
            i += 1;
            break :blk p[i - 1];
        } else return error.BadPickle, // SHORT_BINUNICODE
        'X' => if (i + 4 <= p.len) blk: {
            i += 4;
            break :blk std.mem.readInt(u32, p[i - 4 ..][0..4], .little);
        } else return error.BadPickle,
        0x8d => if (i + 8 <= p.len) blk: {
            i += 8;
            break :blk std.math.cast(usize, std.mem.readInt(u64, p[i - 8 ..][0..8], .little)) orelse return error.BadPickle;
        } else return error.BadPickle,
        else => return error.BadPickle,
    };
    if (n > p.len - i) return error.BadPickle;
    return p[i..][0..n];
}

/// The workspace files: sol.py (the reply's code) and tests.json.
pub fn files(a: std.mem.Allocator, p: Problem, reply: []const u8) ![]judge.File {
    const public = try std.json.parseFromSliceLeaky([]const Test, a, p.public_test_cases, .{ .ignore_unknown_fields = true });
    const priv = try std.json.parseFromSliceLeaky([]const Test, a, try private(a, p.private_test_cases), .{ .ignore_unknown_fields = true });
    const meta = std.json.parseFromSliceLeaky(struct { func_name: []const u8 = "" }, a, p.metadata, .{ .ignore_unknown_fields = true }) catch |e| return if (e == error.OutOfMemory) e else error.BadDataset;
    const tests = try std.mem.concat(a, Test, &.{ public, priv });
    const spec = try std.json.Stringify.valueAlloc(a, .{ .mode = if (callBased(p)) "call" else "stdin", .func = meta.func_name, .timeout = 6, .tests = tests }, .{});
    const code = coding.extract(reply, "");
    return a.dupe(judge.File, &.{ .{ .name = "sol.py", .data = try std.mem.concat(a, u8, &.{ prelude, code }) }, .{ .name = "tests.json", .data = spec } });
}

pub fn score(io: std.Io, a: std.mem.Allocator, root: []const u8, p: Problem, reply: []const u8) !judge.Verdict {
    const f = try files(a, p, reply);
    // 6 s a test, as LiveCodeBench, not one budget for all (up to 20 min a problem)
    var l = judge.limits;
    const n: u32 = @intCast(@min(160, std.mem.count(u8, f[1].data, "\"input\":")));
    l.wall_ms = 60_000 + 7_000 * n;
    l.cpu_s = l.wall_ms / 1000;
    return judge.run(io, a, root, f, driver, l);
}

/// LiveCodeBench's import_string, before every solution.
pub const prelude = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n";

pub const driver =
    \\import json, subprocess, sys, signal, io, contextlib
    \\from decimal import Decimal
    \\D = json.load(open('/work/tests.json'))
    \\def lines(s): return [l.strip() for l in s.strip().split('\n')]
    \\def dec(l):
    \\    try: return [Decimal(x) for x in l.split()]
    \\    except Exception: return None
    \\def same(got, want):
    \\    g, w = lines(got), lines(want)
    \\    if len(g) != len(w): return False
    \\    for p, q in zip(g, w):
    \\        if p == q: continue
    \\        dp, dq = dec(p), dec(q)
    \\        if dp is None or dq is None or dp != dq: return False
    \\    return True
    \\T = D['tests']
    \\if D['mode'] == 'stdin':
    \\    for i, t in enumerate(T):
    \\        try:
    \\            r = subprocess.run([sys.executable, '/work/sol.py'], input=t['input'], capture_output=True, text=True, timeout=D['timeout'])
    \\        except subprocess.TimeoutExpired:
    \\            print('ZN_FAIL', i, 'timeout'); sys.exit(0)
    \\        if r.returncode != 0:
    \\            print('ZN_FAIL', i, 'exit', r.returncode, r.stderr[-200:].replace('\n', ' ')); sys.exit(0)
    \\        if not same(r.stdout, t['output']):
    \\            print('ZN_FAIL', i, 'wrong answer'); sys.exit(0)
    \\else:
    \\    class TO(Exception): pass
    \\    def _alarm(s, f): raise TO()
    \\    signal.signal(signal.SIGALRM, _alarm)
    \\    try:
    \\        signal.alarm(D['timeout'])
    \\        g = {'__name__': 'sol'}
    \\        exec(compile(open('/work/sol.py').read(), 'sol.py', 'exec'), g)
    \\        m = getattr(g['Solution'](), D['func'])
    \\        signal.alarm(0)
    \\    except BaseException as e:
    \\        print('ZN_FAIL load', repr(e)[:200]); sys.exit(0)
    \\    for i, t in enumerate(T):
    \\        args = [json.loads(l) for l in t['input'].split('\n')]
    \\        want = json.loads(t['output'])
    \\        signal.alarm(D['timeout'])
    \\        try:
    \\            with contextlib.redirect_stdout(io.StringIO()):
    \\                got = m(*args)
    \\        except BaseException as e:
    \\            print('ZN_FAIL', i, repr(e)[:200]); sys.exit(0)
    \\        finally:
    \\            signal.alarm(0)
    \\        if isinstance(got, tuple): got = list(got)
    \\        if got != want:
    \\            print('ZN_FAIL', i, 'wrong answer'); sys.exit(0)
    \\print('ZN_PASS', len(T))
    \\
;

const t = std.testing;

fn pickled(a: std.mem.Allocator, s: []const u8) ![]u8 {
    // protocol 4: PROTO 4, FRAME n, BINUNICODE len s, MEMOIZE, STOP
    var b: std.ArrayList(u8) = .empty;
    try b.appendSlice(a, &.{ 0x80, 4, 0x95 });
    try b.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u64, s.len + 7)));
    try b.append(a, 'X');
    try b.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u32, @intCast(s.len))));
    try b.appendSlice(a, s);
    try b.appendSlice(a, &.{ 0x94, '.' });
    return b.items;
}

test "lcb: pickled strings only" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqualStrings("[1]", try unpickleStr(try pickled(a, "[1]")));
    try t.expectEqualStrings("hi", try unpickleStr(&.{ 0x80, 4, 0x8c, 2, 'h', 'i', 0x94, '.' }));
    try t.expectError(error.BadPickle, unpickleStr(&.{ 0x80, 4, 'c', 'o', 's' })); // GLOBAL: refused
    try t.expectError(error.BadPickle, unpickleStr(&.{ 0x80, 4, 'X', 0xff, 0xff, 0, 0, 'a' }));
}

/// zlib-compress (stored blocks: a valid stream without a compressor) and base64.
fn packTests(a: std.mem.Allocator, json: []const u8) ![]const u8 {
    const p = try pickled(a, json);
    var z: std.ArrayList(u8) = .empty;
    try z.appendSlice(a, &.{ 0x78, 0x01, 1 }); // header; one final stored block
    try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u16, @intCast(p.len))));
    try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u16, ~@as(u16, @intCast(p.len)))));
    try z.appendSlice(a, p);
    try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u32, std.hash.Adler32.hash(p))));
    const out = try a.alloc(u8, std.base64.standard.Encoder.calcSize(z.items.len));
    return std.base64.standard.Encoder.encode(out, z.items);
}

test "lcb: stdin and call-based problems judged in the sandbox" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqualStrings("[]", try private(a, try packTests(a, "[]")));
    if (judge.unavailable(a, t.io) != null) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    const sum: Problem = .{ .question_id = "s", .question_content = "Sum A and B.", .public_test_cases = "[{\"input\":\"1 2\\n\",\"output\":\"3\\n\",\"testtype\":\"stdin\"}]", .private_test_cases = try packTests(a, "[{\"input\":\"2.5 2\",\"output\":\"4.50\",\"testtype\":\"stdin\"}]") };
    try t.expect((try score(t.io, a, root, sum, "```python\na, b = map(float, input().split())\nr = a + b\nprint(int(r) if r == int(r) else r)\n```")).ok);
    try t.expect(!(try score(t.io, a, root, sum, "```python\nprint(input())\n```")).ok);
    try t.expectEqualStrings("0 timeout", (try score(t.io, a, root, sum, "```python\nwhile True: pass\n```")).why);
    const call: Problem = .{ .question_id = "c", .question_content = "Pairs.", .starter_code = "class Solution:\n    def pairs(self, nums: List[int], k: int) -> List[int]:\n        ", .public_test_cases = "[{\"input\":\"[1, 2]\\n3\",\"output\":\"[1, 2, 3]\",\"testtype\":\"functional\"}]", .private_test_cases = try packTests(a, "[]"), .metadata = "{\"func_name\": \"pairs\"}" };
    try t.expect((try score(t.io, a, root, call, "```python\nclass Solution:\n    def pairs(self, nums: List[int], k: int) -> List[int]:\n        return tuple(nums + [k])\n```")).ok);
    try t.expect(!(try score(t.io, a, root, call, "```python\nclass Solution:\n    def pairs(self, nums, k):\n        return nums\n```")).ok);
}
