//! Active HTTP request cancellation registry keyed by `X-Request-Id`.
//! Allows `POST /v1/requests/{id}/cancel` to stop a queued or streaming `/v1` generation
//! request immediately without acquiring `model_lock`.
const std = @import("std");

pub const max_id_len: usize = 128;
const max_slots: usize = 128;

const Slot = struct {
    used: bool = false,
    id: [max_id_len]u8 = undefined,
    len: usize = 0,
    cancelled: std.atomic.Value(bool) = .init(false),

    fn matches(self: *const Slot, id: []const u8) bool {
        return self.used and self.len == id.len and std.mem.eql(u8, self.id[0..self.len], id);
    }
};

var slots: [max_slots]Slot = @splat(.{});
var lock_flag: std.atomic.Value(bool) = .init(false);

threadlocal var current_slot: ?*Slot = null;
threadlocal var current_id_buf: [max_id_len]u8 = undefined;
threadlocal var current_id_len: usize = 0;

fn lock() void {
    while (lock_flag.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}

fn unlock() void {
    lock_flag.store(false, .release);
}

/// Strict validation so echoed `X-Request-Id` headers and cancel path segments cannot inject CRLF or paths.
pub fn isValidId(raw: []const u8) bool {
    if (raw.len == 0 or raw.len > max_id_len) return false;
    for (raw) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '-' or c == '_' or c == '.' or c == ':';
        if (!ok) return false;
    }
    return true;
}

pub const Guard = struct {
    slot: ?*Slot,
    prev_slot: ?*Slot,
    prev_id: [max_id_len]u8,
    prev_len: usize,

    pub fn id(self: *const Guard) []const u8 {
        _ = self;
        return currentId();
    }

    pub fn end(self: Guard) void {
        if (self.slot) |s| {
            lock();
            s.used = false;
            s.len = 0;
            s.cancelled.store(false, .release);
            unlock();
        }
        current_slot = self.prev_slot;
        current_id_len = self.prev_len;
        if (self.prev_len > 0) @memcpy(current_id_buf[0..self.prev_len], self.prev_id[0..self.prev_len]);
    }
};

/// Register an in-flight request for the current thread when the client provides a valid
/// `X-Request-Id`. Absent or invalid ids leave response headers untouched; a duplicate
/// active id is rejected with `error.DuplicateRequestId`.
pub fn begin(requested_id: ?[]const u8) error{DuplicateRequestId}!Guard {
    var prev_id: [max_id_len]u8 = undefined;
    const prev_len = current_id_len;
    if (prev_len > 0) @memcpy(prev_id[0..prev_len], current_id_buf[0..prev_len]);
    const prev_slot = current_slot;

    var chosen: []const u8 = "";
    if (requested_id) |rid| {
        const trimmed = std.mem.trim(u8, rid, " \t");
        if (isValidId(trimmed)) chosen = trimmed;
    }
    if (chosen.len == 0) {
        current_slot = null;
        current_id_len = 0;
        return .{
            .slot = null,
            .prev_slot = prev_slot,
            .prev_id = prev_id,
            .prev_len = prev_len,
        };
    }

    var claimed: ?*Slot = null;
    lock();
    for (&slots) |*s| {
        if (s.matches(chosen)) {
            unlock();
            return error.DuplicateRequestId;
        }
    }
    for (&slots) |*s| {
        if (!s.used) {
            s.used = true;
            s.len = chosen.len;
            @memcpy(s.id[0..chosen.len], chosen);
            s.cancelled.store(false, .release);
            claimed = s;
            break;
        }
    }
    unlock();
    @memcpy(current_id_buf[0..chosen.len], chosen);
    current_id_len = chosen.len;
    current_slot = claimed;

    return .{
        .slot = claimed,
        .prev_slot = prev_slot,
        .prev_id = prev_id,
        .prev_len = prev_len,
    };
}

/// Cancel all active requests matching `id`. Returns true if at least one active request was found.
pub fn cancel(id: []const u8) bool {
    if (!isValidId(id)) return false;
    lock();
    defer unlock();
    var hit = false;
    for (&slots) |*s| {
        if (s.matches(id)) {
            s.cancelled.store(true, .release);
            hit = true;
        }
    }
    return hit;
}

pub fn isCancelled() bool {
    return if (current_slot) |s| s.cancelled.load(.acquire) else false;
}

pub fn currentFlag() ?*const std.atomic.Value(bool) {
    return if (current_slot) |s| &s.cancelled else null;
}

pub fn currentId() []const u8 {
    return current_id_buf[0..current_id_len];
}

test "request_cancel tracks ids, rejects header injection, and cancels active slots" {
    try std.testing.expect(isValidId("req-abc_123.foo:1"));
    try std.testing.expect(!isValidId("bad\r\nX-Inject: 1"));
    try std.testing.expect(!isValidId("a/b"));
    try std.testing.expect(!isValidId(""));

    const g1 = try begin("client-req-42");
    try std.testing.expectEqualStrings("client-req-42", currentId());
    try std.testing.expectError(error.DuplicateRequestId, begin("client-req-42"));
    try std.testing.expect(!isCancelled());
    try std.testing.expect(!cancel("other-id"));
    try std.testing.expect(cancel("client-req-42"));
    try std.testing.expect(isCancelled());
    g1.end();

    try std.testing.expectEqualStrings("", currentId());
    try std.testing.expect(!isCancelled());
    try std.testing.expect(!cancel("client-req-42"));

    // invalid or absent client header is ignored so responses stay untouched and safe
    const g2 = try begin("evil\r\nheader");
    defer g2.end();
    try std.testing.expectEqualStrings("", currentId());
    try std.testing.expect(!isCancelled());
}
