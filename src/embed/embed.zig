//! Optional CPU embedding encoder for `/v1/embeddings` and hybrid RAG retrieval.
pub const wordpiece = @import("wordpiece.zig");
pub const bert = @import("bert.zig");
pub const lazy = @import("lazy.zig");

pub const Model = bert.Model;
pub const Lazy = lazy.Lazy;
pub const cosine = bert.cosine;

/// One CPU embedding computation at a time (shared by /v1/embeddings and hybrid RAG search):
/// the forward shares cores with decode.
var in_flight: @import("std").atomic.Value(u32) = .init(0);

pub fn tryAcquire() bool {
    return in_flight.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null;
}

pub fn release() void {
    in_flight.store(0, .release);
}

test {
    @import("std").testing.refAllDecls(@This());
}
