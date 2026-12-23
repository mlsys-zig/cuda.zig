const builtin = @import("builtin");

pub const Dim3 = struct {
    x: u32 = 1,
    y: u32 = 1,
    z: u32 = 1,
};

/// `[*]addrspace(.global) T` on nvptx64, `u64` (`CUdeviceptr`) on host.
pub fn GlobalPtr(comptime T: type) type {
    return if (builtin.cpu.arch == .nvptx64) [*]addrspace(.global) T else u64;
}

pub fn GlobalConstPtr(comptime T: type) type {
    return if (builtin.cpu.arch == .nvptx64) [*]addrspace(.global) const T else u64;
}

comptime {
    if (@sizeOf(GlobalPtr(u8)) != 8 or @alignOf(GlobalPtr(u8)) != 8) {
        @compileError("GlobalPtr must be 8-byte sized and aligned");
    }
    if (@sizeOf(GlobalConstPtr(u8)) != 8 or @alignOf(GlobalConstPtr(u8)) != 8) {
        @compileError("GlobalConstPtr must be 8-byte sized and aligned");
    }
}

test "GlobalPtr and GlobalConstPtr ABI size and alignment" {
    const std = @import("std");
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(GlobalPtr(u8)));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(GlobalPtr(u8)));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(GlobalPtr(f16)));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(GlobalPtr(f16)));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(GlobalConstPtr(u8)));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(GlobalConstPtr(u8)));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(GlobalConstPtr(f32)));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(GlobalConstPtr(f32)));
}
