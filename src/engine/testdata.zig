//! Tiny reference checkpoint (tools/golden/make_golden.py). Only tests reference this.
pub const config = @embedFile("../testdata/qwen4_tiny/config.json");
pub const model = @embedFile("../testdata/qwen4_tiny/model.safetensors");
pub const golden = @embedFile("../testdata/qwen4_tiny/golden.json");
pub const logits = @embedFile("../testdata/qwen4_tiny/logits.f32");
pub const hidden = @embedFile("../testdata/qwen4_tiny/hidden.f32");
pub const tokenizer = @embedFile("../testdata/qwen4_tiny/tokenizer.json");
