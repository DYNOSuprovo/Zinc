const std = @import("std");

pub const Admission = enum { lru, two_hit };

pub const SlotState = enum(u8) { empty = 0, resident = 1 };

pub const Slot = struct {
    expert: u16 = 0,
    last_used: u32 = 0,
    hits_since_admit: u32 = 0,
    state: SlotState = .empty,
};

pub const LayerStats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    admissions: u64 = 0,
    evictions_before_reuse: u64 = 0,

    pub fn hitRate(self: LayerStats) f64 {
        const tot = self.hits + self.misses;
        return if (tot == 0) 0 else @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(tot));
    }
};

/// Fixed per-layer quota LRU expert cache with optional two-hit admission (D24, docs/17 §3).
pub const ExpertCache = struct {
    n_layers: usize,
    slots_per_layer: usize,
    active_slots: usize,
    admission: Admission,
    clock: u32 = 0,
    slots: []Slot, // [n_layers * slots_per_layer]
    last_miss: []u16, // [n_layers] for two-hit admission
    stats: []LayerStats,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, n_layers: usize, slots_per_layer: usize, admission: Admission) !ExpertCache {
        const slots = try alloc.alloc(Slot, n_layers * slots_per_layer);
        errdefer alloc.free(slots);
        @memset(slots, .{});

        const lm = try alloc.alloc(u16, n_layers);
        errdefer alloc.free(lm);
        @memset(lm, 0xFFFF);

        const st = try alloc.alloc(LayerStats, n_layers);
        @memset(st, .{});

        return .{
            .n_layers = n_layers,
            .slots_per_layer = slots_per_layer,
            .active_slots = slots_per_layer,
            .admission = admission,
            .slots = slots,
            .last_miss = lm,
            .stats = st,
            .allocator = alloc,
        };
    }

    pub fn access(self: *ExpertCache, layer: usize, expert: u16) bool {
        self.clock +%= 1;
        if (self.active_slots == 0) {
            self.stats[layer].misses += 1;
            return false;
        }
        const row = self.slots[layer * self.slots_per_layer .. layer * self.slots_per_layer + self.active_slots];

        for (row) |*sl| {
            if (sl.state == .resident and sl.expert == expert) {
                sl.last_used = self.clock;
                sl.hits_since_admit += 1;
                self.stats[layer].hits += 1;
                return true;
            }
        }

        self.stats[layer].misses += 1;
        const admit = switch (self.admission) {
            .lru => true,
            .two_hit => blk: {
                const seen = (self.last_miss[layer] == expert);
                self.last_miss[layer] = expert;
                break :blk seen;
            },
        };
        if (!admit) return false;

        // Pick empty slot or LRU victim inside this layer only (fixed quota, D24).
        // Age uses wrapping subtraction so ordering survives clock wrap-around.
        var victim: usize = 0;
        var oldest_age: u32 = 0;
        for (row, 0..) |sl, i| {
            if (sl.state == .empty) {
                victim = i;
                break;
            }
            const age = self.clock -% sl.last_used;
            if (age > oldest_age) {
                oldest_age = age;
                victim = i;
            }
        }
        if (row[victim].state == .resident and row[victim].hits_since_admit == 0) {
            self.stats[layer].evictions_before_reuse += 1;
        }
        row[victim] = .{ .expert = expert, .last_used = self.clock, .hits_since_admit = 0, .state = .resident };
        self.stats[layer].admissions += 1;
        return false;
    }

    /// Shrink active slots per layer (evicts coldest slots, never grows; docs/17 §3).
    pub fn shrinkTo(self: *ExpertCache, new_slots: usize) void {
        if (new_slots >= self.active_slots) return;
        for (0..self.n_layers) |l| {
            const row = self.slots[l * self.slots_per_layer .. l * self.slots_per_layer + self.active_slots];
            // Sort resident entries by recency descending so slots [0..new_slots] keep the hottest.
            // Age is wrapping (clock -% last_used), matching access()'s victim choice.
            const clock = self.clock;
            std.mem.sort(Slot, row, clock, struct {
                fn gt(clk: u32, a: Slot, b: Slot) bool {
                    if (a.state != b.state) return a.state == .resident;
                    return (clk -% a.last_used) < (clk -% b.last_used);
                }
            }.gt);
            for (row[new_slots..]) |*sl| sl.* = .{};
        }
        self.active_slots = new_slots;
    }

    pub fn aggregateHitRate(self: *const ExpertCache) f64 {
        var h: u64 = 0;
        var m: u64 = 0;
        for (self.stats) |s| {
            h += s.hits;
            m += s.misses;
        }
        return if (h + m == 0) 0 else @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(h + m));
    }

    pub fn minLayerHitRate(self: *const ExpertCache) f64 {
        var mn: f64 = 1.0;
        for (self.stats) |s| mn = @min(mn, s.hitRate());
        return mn;
    }

    pub fn deinit(self: *ExpertCache) void {
        self.allocator.free(self.slots);
        self.allocator.free(self.last_miss);
        self.allocator.free(self.stats);
        self.* = undefined;
    }
};

test "M6 ExpertCache: per-layer quota, two-hit admission, and shrink" {
    const alloc = std.testing.allocator;
    var cache = try ExpertCache.init(alloc, 4, 4, .two_hit);
    defer cache.deinit();

    // One-shot misses should NOT displace anything under two-hit admission.
    for (0..4) |e| {
        try std.testing.expect(!cache.access(0, @intCast(e)));
        try std.testing.expect(!cache.access(0, @intCast(e))); // 2nd consecutive miss admits
    }
    for (0..4) |e| {
        try std.testing.expect(cache.access(0, @intCast(e))); // all 4 hit!
    }
    // Single cold miss must not evict any hot expert
    try std.testing.expect(!cache.access(0, 99));
    for (0..4) |e| try std.testing.expect(cache.access(0, @intCast(e)));

    // Shrink from 4 -> 2 slots keeps the 2 most recently used (experts 2 and 3)
    cache.shrinkTo(2);
    try std.testing.expect(cache.access(0, 2));
    try std.testing.expect(cache.access(0, 3));
    try std.testing.expect(!cache.access(0, 0));
}

test "expert cache: LRU still evicts the oldest after the clock wraps" {
    const alloc = std.testing.allocator;
    var cache = try ExpertCache.init(alloc, 1, 2, .lru);
    defer cache.deinit();
    cache.clock = 0xFFFFFFFE;

    _ = cache.access(0, 1); // stamped 0xFFFFFFFF
    _ = cache.access(0, 2); // clock wraps to 0; fills the empty slot
    _ = cache.access(0, 3); // miss: must evict expert 1 (oldest), not expert 2

    // Inspect slots directly so the check does not itself touch LRU state.
    var has1 = false;
    var has2 = false;
    for (cache.slots[0..2]) |sl| {
        if (sl.state != .resident) continue;
        if (sl.expert == 1) has1 = true;
        if (sl.expert == 2) has2 = true;
    }
    try std.testing.expect(!has1);
    try std.testing.expect(has2);
}

test "expert cache: shrinkTo keeps the hottest after the clock wraps" {
    const alloc = std.testing.allocator;
    var cache = try ExpertCache.init(alloc, 1, 3, .lru);
    defer cache.deinit();
    cache.clock = 0xFFFFFFFE;
    _ = cache.access(0, 1); // stamped 0xFFFFFFFF (oldest)
    _ = cache.access(0, 2); // clock wraps to 0
    _ = cache.access(0, 3); // stamped 1 (hottest)
    cache.shrinkTo(2); // must keep 2 and 3, drop 1; raw sort would keep 1 (0xFFFFFFFF largest)
    var has: [4]bool = .{ false, false, false, false };
    for (cache.slots[0..2]) |sl| if (sl.state == .resident) {
        has[sl.expert] = true;
    };
    try std.testing.expect(!has[1]);
    try std.testing.expect(has[2] and has[3]);
}
