comptime {
    _ = @import("device/ptx/cvt.zig");
    _ = @import("device/ptx/mma.zig");
    _ = @import("device/tile/gemm.zig");
}

test {
    _ = @import("device/ptx/cvt.zig");
    _ = @import("device/ptx/mma.zig");
    _ = @import("device/tile/gemm.zig");
}
