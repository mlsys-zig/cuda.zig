comptime {
    _ = @import("device/ptx/atomic.zig");
    _ = @import("device/ptx/cvt.zig");
    _ = @import("device/ptx/griddepcontrol.zig");
    _ = @import("device/ptx/math.zig");
    _ = @import("device/ptx/mma.zig");
    _ = @import("device/simt.zig");
    _ = @import("device/tile/gemm.zig");
    _ = @import("device/tile/reduce.zig");
    _ = @import("device/tile/scan.zig");
}

test {
    _ = @import("device/ptx/atomic.zig");
    _ = @import("device/ptx/cvt.zig");
    _ = @import("device/ptx/griddepcontrol.zig");
    _ = @import("device/ptx/math.zig");
    _ = @import("device/ptx/mma.zig");
    _ = @import("device/simt.zig");
    _ = @import("device/tile/gemm.zig");
    _ = @import("device/tile/reduce.zig");
    _ = @import("device/tile/scan.zig");
}
