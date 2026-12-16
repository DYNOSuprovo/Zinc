//! zn's own tools (docs/29): the loop, the built-ins, the files store.
pub const tool = @import("tool.zig");
pub const loop = @import("loop.zig");
pub const settings = @import("settings.zig");
pub const approvals = @import("approvals.zig");
pub const web = @import("web.zig");
pub const files = @import("files.zig");
pub const workspace_gc = @import("workspace_gc.zig");
pub const extract = @import("extract.zig");
pub const pdf = @import("pdf.zig");
pub const html = @import("html.zig");
pub const zipr = @import("zipr.zig");
pub const guard = @import("guard.zig");
pub const builtins = @import("builtins.zig");
pub const ddg = @import("ddg.zig");
pub const bm25 = @import("bm25.zig");
pub const rag = @import("rag.zig");
pub const domains = @import("domains.zig");
pub const cites = @import("cites.zig");
pub const reader = @import("reader.zig");
pub const passages = @import("passages.zig");
pub const tags = @import("tags.zig");
pub const dates = @import("dates.zig");
pub const rank = @import("rank.zig");
pub const engines = @import("engines.zig");
pub const webtools = @import("webtools.zig");
pub const pacer = @import("pacer.zig");
pub const prefetch = @import("prefetch.zig");
pub const searx_public = @import("searx_public.zig");
pub const warm = @import("warm.zig");
pub const chain = @import("chain.zig");
pub const favicons = @import("favicons.zig");
pub const diagnose = @import("diagnose.zig");

/// What serve hands the HTTP layer: the built-ins (and MCP tools) and what they reach.
pub const Runtime = struct {
    reg: tool.Registry,
    env: tool.Env = .{},
    max_steps: usize = 8,
};

test {
    @import("std").testing.refAllDecls(@This());
}
