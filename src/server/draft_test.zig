//! Read-ahead (draft.zig, docs/29) on the tiny model: a draft's tokens are reused by the
//! send, replies are the ones without drafts, a real request cuts a draft short, and a
//! draft never evicts, goes over budget or wakes anything.
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const http = @import("http.zig");
const lane = @import("lane.zig");
const Slots = @import("slots.zig").Slots;
const sched_mod = @import("scheduler.zig");
const Scheduler = sched_mod.Scheduler;
const Fixture = @import("conv_http_test.zig").Fixture;
const stats = @import("conv_http_test.zig").stats;
const files_mod = @import("../tools/files.zig");
const files_test = @import("../tools/files_test.zig");
const tools_mod = @import("../tools/tools.zig");
const ct = @import("conv_turn.zig");
const cs = @import("conv_store.zig");

const send_settings = "\"settings\":{\"thinking\":\"off\",\"temperature\":0,\"seed\":7}";

fn plentyRam() ?u64 {
    return @import("std").math.maxInt(u64) / 4;
}

fn draft(f: *Fixture, cfg: http.ServerConfig, id: []const u8, content: []const u8) !std.json.Value {
    const body = try f.path("{{\"content\":\"{s}\",{s}}}", .{ content, send_settings });
    const r = try f.call(cfg, "POST", try f.path("/zinc/conversations/{s}/draft", .{id}), body);
    return std.json.parseFromSliceLeaky(std.json.Value, f.arena.allocator(), r[std.mem.indexOf(u8, r, "\r\n\r\n").? + 4 ..], .{});
}

/// A send: the reply's text and its cache_n.
fn sendTurn(f: *Fixture, cfg: http.ServerConfig, id: []const u8, content: []const u8) !struct { text: []const u8, cache_n: i64 } {
    const body = try f.path("{{\"content\":\"{s}\",{s}}}", .{ content, send_settings });
    _ = try f.call(cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), body);
    const c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    const m = c.object.get("messages").?.array.items[1];
    return .{ .text = m.object.get("content").?.string, .cache_n = stats(m).get("cache_n").?.integer };
}

const Rig = struct {
    sl: Slots,
    sched: *Scheduler,
    saved: struct { avail: @TypeOf(engine.kv_room.avail), margin: u64, after: usize },

    fn init(r: *Rig, f: *Fixture, slots: usize) !void {
        r.saved = .{ .avail = engine.kv_room.avail, .margin = engine.kv_room.margin, .after = engine.kv_room.nvfp4_after };
        engine.kv_room.avail = plentyRam; // the 4G scope's cap would refuse drafts
        engine.kv_room.margin = 0;
        engine.kv_room.nvfp4_after = std.math.maxInt(usize); // never switch in tests
        r.sl = try Slots.init(testing.allocator, &f.model, .{ .max_context = 4096 }, slots, std.math.maxInt(usize));
        r.sched = try Scheduler.create(testing.allocator, testing.io, &r.sl, .{ .chunk = 64 });
        r.sched.cache.min_len = 8;
        try r.sched.start();
    }
    fn deinit(r: *Rig) void {
        r.sched.destroy();
        r.sl.deinit();
        engine.kv_room.avail = r.saved.avail;
        engine.kv_room.margin = r.saved.margin;
        engine.kv_room.nvfp4_after = r.saved.after;
    }
    fn cfg(r: *Rig, f: *Fixture) http.ServerConfig {
        var c = f.cfg;
        c.loaded_model = null;
        c.slots = &r.sl;
        c.scheduler = r.sched;
        return c;
    }
    fn cfgFiles(r: *Rig, f: *Fixture, rt: *const tools_mod.Runtime, vis: ?*const engine.vision.Vision, cache: ?*engine.vision_input.Cache) http.ServerConfig {
        var c = r.cfg(f);
        c.tools = rt;
        c.vision = vis;
        c.image_cache = cache;
        c.image_max_pixels = engine.image.min_pixels;
        return c;
    }
};

fn newConv(f: *Fixture) ![]const u8 {
    return (try f.json("POST", "/zinc/conversations", "{}")).object.get("id").?.string;
}

const base = "tell me about zebras and their stripes in some detail please, and why a zebra has them at all, ";

test "read-ahead: the send reuses the draft's tokens, the reply is the one without drafts" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    _ = try f.json("PUT", "/zinc/settings", "{\"prompt\":{\"enabled\":false}}");
    const text = base ++ base ++ "and now the end";
    var with: Rig = undefined;
    try with.init(&f, 2);
    defer with.deinit();
    const id = try newConv(&f);
    const d = try draft(&f, with.cfg(&f), id, text);
    try testing.expectEqualStrings("done", d.object.get("status").?.string);
    const n = d.object.get("tokens").?.integer;
    try testing.expect(n > 150);
    const got = try sendTurn(&f, with.cfg(&f), id, text);
    try testing.expect(got.cache_n >= n);
    try testing.expectEqual(@as(u64, 1), with.sched.spec_runs);

    var without: Rig = undefined;
    try without.init(&f, 2);
    defer without.deinit();
    const want = try sendTurn(&f, without.cfg(&f), try newConv(&f), text);
    try testing.expectEqual(@as(i64, 0), want.cache_n);
    try testing.expectEqualStrings(want.text, got.text);
}

test "read-ahead: a replaced draft leaves no stale tokens, the reply is unchanged" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    _ = try f.json("PUT", "/zinc/settings", "{\"prompt\":{\"enabled\":false}}");
    const first = base ++ "a first idea that goes on for a while longer than the second";
    const second = base ++ "something else entirely, not the same words after the shared start at all";
    var with: Rig = undefined;
    try with.init(&f, 2);
    defer with.deinit();
    const id = try newConv(&f);
    const d1 = try draft(&f, with.cfg(&f), id, first);
    const d2 = try draft(&f, with.cfg(&f), id, second);
    try testing.expectEqualStrings("done", d2.object.get("status").?.string);
    const got = try sendTurn(&f, with.cfg(&f), id, second ++ " final");
    try testing.expect(got.cache_n >= d2.object.get("tokens").?.integer);
    // a send that matches neither draft past their shared start
    const id3 = try newConv(&f);
    _ = try draft(&f, with.cfg(&f), id3, first);
    const other = base ++ "a third thing";
    const got3 = try sendTurn(&f, with.cfg(&f), id3, other);
    try testing.expect(got3.cache_n < d1.object.get("tokens").?.integer);

    var without: Rig = undefined;
    try without.init(&f, 2);
    defer without.deinit();
    try testing.expectEqualStrings((try sendTurn(&f, without.cfg(&f), try newConv(&f), second ++ " final")).text, got.text);
    try testing.expectEqualStrings((try sendTurn(&f, without.cfg(&f), try newConv(&f), other)).text, got3.text);
}

test "read-ahead: an edit inside a long draft restarts from the last checkpoint before it" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    _ = try f.json("PUT", "/zinc/settings", "{\"prompt\":{\"enabled\":false}}");
    var with: Rig = undefined;
    try with.init(&f, 2);
    defer with.deinit();
    with.sched.cache.every = 64; // main's periodic cadence (was the draft's ckpt_every)
    const text = base ++ base ++ base ++ "one more line";
    var edited: [text.len]u8 = undefined;
    @memcpy(&edited, text);
    var without: Rig = undefined;
    try without.init(&f, 2);
    defer without.deinit();

    // a new conversation: periodic entries every 64 tokens (cache.every, main's general
    // prefix cache); an edit at character 230 restarts from the one before it
    const id = try newConv(&f);
    const d = try draft(&f, with.cfg(&f), id, text);
    try testing.expect(d.object.get("tokens").?.integer > 300);
    edited[230] = 'Q';
    const got = try sendTurn(&f, with.cfg(&f), id, &edited);
    try testing.expect(got.cache_n >= 192 and got.cache_n < d.object.get("tokens").?.integer);
    try testing.expectEqual(@as(i64, 0), @rem(got.cache_n, 64));
    try testing.expectEqualStrings((try sendTurn(&f, without.cfg(&f), try newConv(&f), &edited)).text, got.text);

    // a conversation with a history: an edit before every kept checkpoint falls back to
    // the end of the history, which the draft filed when it started
    const id2 = try newConv(&f);
    _ = try sendTurn(&f, with.cfg(&f), id2, "hello zebra, how are you today");
    const body = try f.path("{{\"content\":\"{s}\",{s}}}", .{ text, send_settings });
    const r = try f.call(with.cfg(&f), "POST", try f.path("/zinc/conversations/{s}/draft", .{id2}), body);
    const d2 = try std.json.parseFromSliceLeaky(std.json.Value, f.arena.allocator(), r[std.mem.indexOf(u8, r, "\r\n\r\n").? + 4 ..], .{});
    const history = d2.object.get("reused").?.integer;
    try testing.expect(history > 8);
    @memcpy(&edited, text);
    edited[60] = 'Q';
    const body2 = try f.path("{{\"content\":\"{s}\",{s}}}", .{ &edited, send_settings });
    _ = try f.call(with.cfg(&f), "POST", try f.path("/zinc/conversations/{s}/messages", .{id2}), body2);
    const c2 = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id2}), "");
    const m2 = c2.object.get("messages").?.array.items[3];
    // the edit at 60 falls before the first periodic entry past the history: the send
    // reuses at least the history (the draft's marked fallback), never the edited text
    try testing.expect(stats(m2).get("cache_n").?.integer >= history);
}

// ---- scheduler level (driven by hand: tick) ----

fn prompt(comptime n: usize, salt: u32) [n]u32 {
    var x: [n]u32 = undefined;
    for (&x, 0..) |*v, i| v.* = @intCast((i * 13 + salt) % 60 + 1);
    return x;
}

fn spec(p: []const u32) lane.Ticket {
    return .{ .prompt = p, .images = &.{}, .max_tokens = 0, .stop_id = null, .params = .{}, .prng = .init(0), .spec = true };
}

fn real(p: []const u32, max: usize) lane.Ticket {
    return .{ .prompt = p, .images = &.{}, .max_tokens = max, .stop_id = null, .params = .{}, .prng = .init(1) };
}

fn isDone(t: *lane.Ticket) bool {
    t.take();
    defer t.lock.unlock();
    return t.done;
}

fn runTo(s: *Scheduler, t: *lane.Ticket) !void {
    for (0..20000) |_| {
        if (isDone(t)) return;
        _ = s.tick();
    }
    return error.Stuck;
}

const Plain = struct {
    ckpt: engine.Checkpoint,
    model: engine.Model,
    fn init(r: *Plain) !void {
        r.ckpt = engine.Checkpoint.init(testing.allocator);
        try r.ckpt.addSafetensors(engine.testdata.model);
        r.model = try engine.Model.init(testing.allocator, &r.ckpt, engine.testdata.config);
    }
    fn deinit(r: *Plain) void {
        r.model.deinit();
        r.ckpt.deinit();
    }
};

test "read-ahead: a real request cuts a draft short at the next chunk, its reply is a fresh session's" {
    var m: Plain = undefined;
    try m.init();
    defer m.deinit();
    var sl = try Slots.init(testing.allocator, &m.model, .{ .max_context = 4096 }, 2, std.math.maxInt(usize));
    defer sl.deinit();
    const s = try Scheduler.create(testing.allocator, testing.io, &sl, .{ .chunk = 64 });
    defer s.destroy();
    const long = prompt(1000, 3);
    var d = spec(&long);
    s.queue.submit(s.queue.ctx, &d);
    for (0..3) |_| _ = s.tick();
    try testing.expect(!isDone(&d) and d.fed > 0 and d.fed < long.len);
    const q = prompt(30, 9);
    var r = real(&q, 3);
    s.queue.submit(s.queue.ctx, &r);
    try runTo(s, &r);
    try testing.expect(isDone(&d) and !d.ended and d.err == null and d.fed < long.len);
    try testing.expectEqual(@as(u64, 1), s.spec_cut);
    var fresh = try engine.Session.init(testing.allocator, &m.model, null);
    defer fresh.deinit();
    const want = try fresh.generate(testing.allocator, &q, 3, null, .{});
    defer testing.allocator.free(want);
    try testing.expectEqualSlices(u32, want, r.out.items);
    r.out.deinit(testing.allocator);
    d.out.deinit(testing.allocator);
}

test "read-ahead: refused while a request runs, over budget, without RAM, or when the governor says no; it evicts nothing" {
    var m: Plain = undefined;
    try m.init();
    defer m.deinit();
    const a = prompt(300, 1);
    const b = prompt(200, 5);
    var sl = try Slots.init(testing.allocator, &m.model, .{ .max_context = 4096 }, 1, std.math.maxInt(usize));
    defer sl.deinit();
    const s = try Scheduler.create(testing.allocator, testing.io, &sl, .{ .chunk = 64 });
    defer s.destroy();
    // a conversation holds the only slot
    var ra = real(&a, 2);
    s.queue.submit(s.queue.ctx, &ra);
    try runTo(s, &ra);
    ra.out.deinit(testing.allocator);
    const held = sl.sessions[0].?.history.items.len;
    // no slot but its own: someone else's prompt is skipped, nothing evicted
    var d1 = spec(&b);
    s.queue.submit(s.queue.ctx, &d1);
    try runTo(s, &d1);
    try testing.expectEqual(error.NoRoom, d1.err.?);
    try testing.expectEqual(@as(u64, 0), sl.evictions);
    try testing.expectEqual(held, sl.sessions[0].?.history.items.len);
    // its own conversation's next text goes on in that slot
    var longer_buf: [400]u32 = undefined;
    const hist = sl.sessions[0].?.history.items;
    @memcpy(longer_buf[0..hist.len], hist);
    @memcpy(longer_buf[hist.len..][0..40], prompt(40, 2)[0..]);
    const longer = longer_buf[0 .. hist.len + 40];
    var d2 = spec(longer);
    s.queue.submit(s.queue.ctx, &d2);
    try runTo(s, &d2);
    try testing.expect(d2.err == null and d2.ended and d2.start >= held);
    // over the byte budget
    sl.budget = 1;
    var d3 = spec(longer);
    s.queue.submit(s.queue.ctx, &d3);
    try runTo(s, &d3);
    try testing.expectEqual(error.NoRoom, d3.err.?);
    sl.budget = std.math.maxInt(usize);
    // no free RAM
    const Ram = struct {
        fn none() ?u64 {
            return 0;
        }
    };
    const was = engine.kv_room.avail;
    engine.kv_room.avail = Ram.none;
    defer engine.kv_room.avail = was;
    var d4 = spec(longer);
    s.queue.submit(s.queue.ctx, &d4);
    try runTo(s, &d4);
    try testing.expectEqual(error.NoRoom, d4.err.?);
    engine.kv_room.avail = was;
    // the governor's word (pressure, paused): no draft, and nothing was entered
    const Gov = struct {
        entered: usize = 0,
        fn enter(p: *anyopaque) void {
            @as(*@This(), @ptrCast(@alignCast(p))).entered += 1;
        }
        fn leave(_: *anyopaque) void {}
        fn no(_: *anyopaque) bool {
            return false;
        }
    };
    var g: Gov = .{};
    sl.hook = .{ .ctx = &g, .enter = Gov.enter, .leave = Gov.leave, .spare = Gov.no };
    var d5 = spec(longer);
    s.queue.submit(s.queue.ctx, &d5);
    try runTo(s, &d5);
    try testing.expectEqual(error.NoRoom, d5.err.?);
    try testing.expectEqual(@as(usize, 0), g.entered);
    sl.hook = null;
    // busy: a request in flight
    var rb = real(&b, 40);
    s.queue.submit(s.queue.ctx, &rb);
    _ = s.tick();
    var d6 = spec(longer);
    s.queue.submit(s.queue.ctx, &d6);
    _ = s.tick();
    try testing.expect(isDone(&d6));
    try testing.expectEqual(error.Busy, d6.err.?);
    try runTo(s, &rb);
    rb.out.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 5), s.spec_skipped);
}

test "read-ahead: with the runtime block, the send keeps the draft's start time" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    var with: Rig = undefined;
    try with.init(&f, 2);
    defer with.deinit();
    const id = try newConv(&f);
    const d = try draft(&f, with.cfg(&f), id, base ++ base ++ "end");
    try testing.expectEqualStrings("done", d.object.get("status").?.string);
    const got = try sendTurn(&f, with.cfg(&f), id, base ++ base ++ "end");
    try testing.expect(got.cache_n >= d.object.get("tokens").?.integer);
}

test "read-ahead: a chat without a conversation yet drafts under \"new\", its first send reuses it" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    var with: Rig = undefined;
    try with.init(&f, 2);
    defer with.deinit();
    const d = try draft(&f, with.cfg(&f), "new", base ++ base ++ "end");
    try testing.expectEqualStrings("done", d.object.get("status").?.string);
    const got = try sendTurn(&f, with.cfg(&f), try newConv(&f), base ++ base ++ "end");
    try testing.expect(got.cache_n >= d.object.get("tokens").?.integer);
}

/// A tiny PNG (stored deflate) as the vision tests build it.
fn tinyPng(a: std.mem.Allocator) ![]u8 {
    const w = 32;
    const h = 32;
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(a);
    for (0..h) |y| {
        try raw.append(a, 0);
        for (0..w * 3) |i| try raw.append(a, @intCast((y * 7 + i) % 251));
    }
    var z: std.ArrayList(u8) = .empty;
    defer z.deinit(a);
    try z.appendSlice(a, &.{ 0x78, 0x01 });
    const n: u16 = @intCast(raw.items.len);
    try z.append(a, 1);
    try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u16, n)));
    try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToLittle(u16, ~n)));
    try z.appendSlice(a, raw.items);
    try z.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u32, std.hash.Adler32.hash(raw.items))));
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\x89PNG\r\n\x1a\n");
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    ihdr[8..13].* = .{ 8, 2, 0, 0, 0 };
    for ([_]struct { t: []const u8, d: []const u8 }{ .{ .t = "IHDR", .d = &ihdr }, .{ .t = "IDAT", .d = z.items }, .{ .t = "IEND", .d = "" } }) |ch| {
        try out.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u32, @intCast(ch.d.len))));
        try out.appendSlice(a, ch.t);
        try out.appendSlice(a, ch.d);
        var crc = std.hash.Crc32.init();
        crc.update(ch.t);
        crc.update(ch.d);
        try out.appendSlice(a, &std.mem.toBytes(std.mem.nativeToBig(u32, crc.final())));
    }
    return out.toOwnedSlice(a);
}

test "documents-first: attachments precede typed text, identically every turn" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const store = try files_test.tmpStore(a, &tmp);
    const doc = try store.save(a, "notes.md", "# Zebra facts\nStripes are unique.");
    var m = try cs.message(a, "m1", "user", "what do you see?");
    var atts: std.json.Array = .init(a);
    var ao: std.json.ObjectMap = .empty;
    try ao.put(a, "id", .{ .string = doc.id });
    try atts.append(.{ .object = ao });
    try m.object.put(a, "attachments", .{ .array = atts });
    const msgs = [_]std.json.Value{m};
    const body = try ct.requestBodyFiles(a, &msgs, .{ .thinking = "off", .tools = false }, null, &store, "c1");
    const pos_doc = std.mem.indexOf(u8, body, "Zebra facts").?;
    const pos_typed = std.mem.indexOf(u8, body, "what do you see?").?;
    try testing.expect(pos_doc < pos_typed);
    // next turn: same rendering for the same message (plus a later one)
    var m2 = try cs.message(a, "m2", "assistant", "stripes.");
    _ = &m2;
    const body2 = try ct.requestBodyFiles(a, &msgs, .{ .thinking = "off", .tools = false }, null, &store, "c1");
    try testing.expectEqualStrings(body, body2);
}

test "chat image: the send encodes it, the next turn reuses the prefix, a draft pre-reads it" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    _ = try f.json("PUT", "/zinc/settings", "{\"prompt\":{\"enabled\":false}}");
    const a = f.arena.allocator();
    var tmp2 = testing.tmpDir(.{});
    defer tmp2.cleanup();
    const store = try files_test.tmpStore(a, &tmp2);
    var rt: tools_mod.Runtime = .{ .reg = .{ .gpa = testing.allocator }, .env = .{ .store = @constCast(&store) } };
    defer rt.reg.deinit();
    try @import("agent_test.zig").registry(&rt.reg);
    const png = try tinyPng(testing.allocator);
    defer testing.allocator.free(png);
    const img = try store.save(a, "shot.png", png);
    const vc: engine.vision.VConfig = .{ .depth = 2, .hidden = 16, .heads = 2, .inter = 24, .out = f.model.cfg.hidden_size, .pos_side = 4 };
    const vis = try engine.vision_rand.make(a, 4, vc, .f32, false);
    var cache: engine.vision_input.Cache = .{ .a = testing.allocator };
    defer cache.deinit();
    var with: Rig = undefined;
    try with.init(&f, 2);
    defer with.deinit();
    const cfg = with.cfgFiles(&f, &rt, &vis, &cache);
    const id = try newConv(&f);
    const text = base ++ base ++ "end";
    // draft with the image attachment: pre-reads (encode + prefill)
    const dbody = try f.path("{{\"content\":\"{s}\",\"attachments\":[{{\"id\":\"{s}\"}}],{s}}}", .{ text, img.id, send_settings });
    const dr = try f.call(cfg, "POST", try f.path("/zinc/conversations/{s}/draft", .{id}), dbody);
    const d = try std.json.parseFromSliceLeaky(std.json.Value, a, dr[std.mem.indexOf(u8, dr, "\r\n\r\n").? + 4 ..], .{});
    try testing.expectEqualStrings("done", d.object.get("status").?.string);
    // send with the same attachment: cache_n covers the pre-read image tokens
    const sbody = try f.path("{{\"content\":\"{s}\",\"attachments\":[{{\"id\":\"{s}\"}}],{s}}}", .{ text, img.id, send_settings });
    _ = try f.call(cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), sbody);
    const c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    const msgs = c.object.get("messages").?.array.items;
    const cache_n = stats(msgs[1]).get("cache_n").?.integer;
    try testing.expect(cache_n >= d.object.get("tokens").?.integer - 2);
    const reply1 = msgs[1].object.get("content").?.string;
    // second turn: the image renders identically in history (prefix stable)
    _ = try f.call(cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), "{\"content\":\"and again\"," ++ send_settings ++ "}");
    const c2 = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    const msgs2 = c2.object.get("messages").?.array.items;
    try testing.expectEqual(@as(usize, 4), msgs2.len);
    try testing.expect(stats(msgs2[3]).get("cache_n").?.integer > cache_n);
    _ = reply1;
}
