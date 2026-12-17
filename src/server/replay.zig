//! A GPU round failed mid-pass: its streams' states are half advanced and, without a
//! per-round snapshot (decode.roundSnaps: too dear), lost. A reply goes on all the same:
//! the state is forgotten and rebuilt from the session history (the prompt and every token
//! already handed over, none of the failed round's; the pending token is not in it), a
//! chunk a tick beside the other streams, then decoding resumes with the ticket's sampler,
//! grammar, stop watch, counters and stream position untouched. A request is replayed at
//! most `max_replays` times; then it ends with the GPU error (503 for the client).
const std = @import("std");
const lane = @import("lane.zig");
const Ticket = lane.Ticket;
const Scheduler = @import("scheduler.zig").Scheduler;
const decode = @import("decode.zig");

pub const max_replays = 2;
/// Out of memory this many device rounds in a row (no round ran between): another program
/// holds the VRAM, and the device is retired as for any fault: the host serves.
pub const max_oom_streak = 2;

/// Whether the device is lost for e: any fault but OOM, or OOM that keeps coming.
pub fn dies(s: *Scheduler, e: anyerror) bool {
    if (e != error.GpuOom) return true;
    s.oom_streak +|= 1;
    return s.oom_streak > max_oom_streak;
}

/// The device failed `rows` rows into a pass. Out of memory is not a dead device: abort the
/// open segment and hand VRAM back (expert cache; the caller drops the mirrors), and the GPU
/// stays for everyone. Otherwise (dead) it retires and the host serves from here.
pub fn deviceHit(s: *Scheduler, e: anyerror, rows: usize, dead: bool) void {
    const b = if (s.bd) |*x| x else return;
    if (!dead) {
        b.d.gpu.segAbort();
        b.reclaim(b.growBytes(s.model, rows) +| (64 << 20));
        return;
    }
    b.d.gpu.fail(e);
    b.retireAll();
    var old = b.*; // out of s.bd first: /health reads it without the lock
    s.bd = null;
    old.deinit(); // the slot records too: nothing of it is used again
    s.retireDevices();
}

/// t's state is lost: rebuild it from its history. False: t could not be, and has failed
/// (it is not to be touched again).
pub fn begin(s: *Scheduler, t: *Ticket, e: anyerror) bool {
    const ss = s.sessionOf(t.slot);
    return start(s, t, e, s.gpa.dupe(u32, ss.history.items) catch {
        s.fail(t, e);
        return false;
    });
}

/// Forget t's state and aim it at `hist` (owned here: kept in t.replay, or freed).
fn start(s: *Scheduler, t: *Ticket, e: anyerror, hist: []u32) bool {
    const ss = s.sessionOf(t.slot);
    const st = &ss.st;
    st.gdn_round = null; // the chain was for the device round
    if (s.bd) |*b| b.drop(st);
    // images are not replayed: their embeddings are not in the history
    if (t.replays >= max_replays or t.images.len > 0 or st.spans.items.len > 0 or hist.len == 0) return gone(s, t, e, hist);
    const pd = @import("../engine/prefill_dev.zig");
    pd.dropKept(st);
    pd.dropSel(st);
    ss.forget();
    const r = ss.reuse(hist) catch return gone(s, t, e, hist);
    // room as admission counts it, beside the others (they may have taken it since the
    // forget); room() also puts a stream that had switched to NVFP4 back in it
    s.makeRoomFor(t);
    const granted = ss.granted;
    defer ss.granted = granted;
    st.charge = @import("kv_share.zig").charge(s, t.slot, t);
    defer st.charge = 0;
    _ = ss.room(hist.len, t.budget -| t.produced) catch |x| return gone(s, t, if (x == error.ContextTooLargeForMemory) error.MemoryBusy else e, hist);
    t.replay = hist;
    t.replay_fed = r.start;
    t.replays += 1;
    s.replays += 1;
    std.debug.print("zn: GPU round failed ({s}): replaying {d} tokens of slot {d}'s history (replay {d})\n", .{ @errorName(e), hist.len - r.start, t.slot, t.replays });
    return true;
}

fn gone(s: *Scheduler, t: *Ticket, e: anyerror, hist: []u32) bool {
    s.gpa.free(hist);
    s.fail(t, e);
    return false;
}

/// One chunk of t's replay; the last one puts the stream back on the decoding path.
pub fn chunk(s: *Scheduler, t: *Ticket, alone: bool) void {
    const ss = s.sessionOf(t.slot);
    const st = &ss.st;
    if (s.bd) |*b| b.quiesce() catch |e| return again(s, t, e, 1);
    const per = if (alone) 8 * @max(1, st.prefill_chunk) else @max(1, s.opts.chunk);
    const end = @min(t.replay.len, t.replay_fed + per);
    st.pf_ahead = t.replay.len - end;
    const fed = if (end > t.replay_fed) s.model.prefillFed(st, t.replay[t.replay_fed..end], false, null, null) else null;
    st.pf_ahead = 0;
    _ = fed catch |e| return again(s, t, e, end - t.replay_fed);
    t.replay_fed = end;
    t.take();
    t.pings += 1;
    t.lock.unlock();
    if (end < t.replay.len) return;
    ss.history.appendSlice(s.gpa, t.replay[ss.history.items.len..]) catch return s.fail(t, error.OutOfMemory);
    s.gpa.free(t.replay);
    t.replay = &.{};
    if (s.bd) |*b| { // as the end of a prompt: a VRAM slot, or the host path
        b.reclaim(b.attachBytes(st));
        b.attach(st) catch {
            b.on_host += 1;
        };
    }
}

/// The replay itself failed: again from the top (the device state is rebuilt), or the end.
fn again(s: *Scheduler, t: *Ticket, e: anyerror, rows: usize) void {
    const hist = t.replay;
    t.replay = &.{};
    if (!decode.gpuFault(e)) {
        s.gpa.free(hist);
        return s.fail(t, e);
    }
    decode.deviceDown(s, &.{t}, e, rows);
    _ = start(s, t, e, hist);
}
