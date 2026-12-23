const copy = @import("tile/copy.zig");
pub const GmemToSmemTiledCopy = copy.GmemToSmemTiledCopy;
const mma = @import("tile/mma.zig");
pub const SM80_16x8x16 = mma.SM80_16x8x16;
pub const TiledMma = mma.TiledMma;

test {
    _ = copy;
    _ = mma;
}
