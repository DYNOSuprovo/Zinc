//! Optional CPU embedding encoder for `/v1/embeddings` and hybrid RAG retrieval.
pub const wordpiece = @import("wordpiece.zig");
pub const bert = @import("bert.zig");
pub const lazy = @import("lazy.zig");

pub const Model = bert.Model;
pub const Lazy = lazy.Lazy;
pub const cosine = bert.cosine;

test {
    @import("std").testing.refAllDecls(@This());
}
