pub const ptx = @import("device/ptx.zig");
const simt = @import("device/simt.zig");
pub const thread = simt.thread;
pub const warp = simt.warp;
pub const block = simt.block;
pub const grid = simt.grid;
pub const target = @import("device/target.zig");
pub const tile = @import("device/tile.zig");

test {
    _ = target;
    _ = tile;
}
