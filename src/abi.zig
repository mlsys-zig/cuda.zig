const std = @import("std");
const builtin = @import("builtin");

pub const dtype = @import("abi/dtype.zig");
pub const kernel = @import("abi/kernel.zig");

pub const Dim3 = struct {
    x: u32 = 1,
    y: u32 = 1,
    z: u32 = 1,
};

const GlobalPtrMarker = struct {};

pub fn isGlobalPtr(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct" => @hasDecl(T, "is_global_ptr") and
            @TypeOf(T.is_global_ptr) == type and
            T.is_global_ptr == GlobalPtrMarker,
        else => false,
    };
}

/// Mirrors `[*]T` in CUDA device global memory across the host/device ABI boundary.
pub fn GlobalPtr(comptime T: type) type {
    return extern struct {
        const Self = @This();
        pub const is_global_ptr = GlobalPtrMarker;
        pub const Child = T;

        addr: u64 = 0,

        pub const nullptr = Self{ .addr = 0 };

        pub fn fromRaw(addr: u64) Self {
            return .{ .addr = addr };
        }

        pub fn raw(self: Self) u64 {
            return self.addr;
        }

        pub fn asConst(self: Self) GlobalConstPtr(T) {
            return .{ .addr = self.addr };
        }

        pub fn isAligned(self: Self, comptime alignment: usize) bool {
            comptime if (!std.math.isPowerOfTwo(alignment)) {
                @compileError("GlobalPtr.isAligned requires a power-of-two alignment");
            };
            return (self.addr & (alignment - 1)) == 0;
        }

        pub fn many(self: Self) [*]addrspace(.global) T {
            if (comptime builtin.cpu.arch != .nvptx64) {
                @compileError("GlobalPtr.many() is only callable on nvptx64");
            }
            return @ptrFromInt(self.addr);
        }

        pub fn one(self: Self) *addrspace(.global) T {
            if (comptime builtin.cpu.arch != .nvptx64) {
                @compileError("GlobalPtr.one() is only callable on nvptx64");
            }
            return @ptrFromInt(self.addr);
        }

        pub fn slice(self: Self, len: usize) []addrspace(.global) T {
            return self.many()[0..len];
        }
    };
}

/// Mirrors `[*]const T` in CUDA device global memory across the host/device ABI boundary.
pub fn GlobalConstPtr(comptime T: type) type {
    return extern struct {
        const Self = @This();
        pub const is_global_ptr = GlobalPtrMarker;
        pub const Child = T;

        addr: u64 = 0,

        pub const nullptr = Self{ .addr = 0 };

        pub fn fromRaw(addr: u64) Self {
            return .{ .addr = addr };
        }

        pub fn raw(self: Self) u64 {
            return self.addr;
        }

        pub fn isAligned(self: Self, comptime alignment: usize) bool {
            comptime if (!std.math.isPowerOfTwo(alignment)) {
                @compileError("GlobalConstPtr.isAligned requires a power-of-two alignment");
            };
            return (self.addr & (alignment - 1)) == 0;
        }

        pub fn many(self: Self) [*]addrspace(.global) const T {
            if (comptime builtin.cpu.arch != .nvptx64) {
                @compileError("GlobalConstPtr.many() is only callable on nvptx64");
            }
            return @ptrFromInt(self.addr);
        }

        pub fn one(self: Self) *addrspace(.global) const T {
            if (comptime builtin.cpu.arch != .nvptx64) {
                @compileError("GlobalConstPtr.one() is only callable on nvptx64");
            }
            return @ptrFromInt(self.addr);
        }

        pub fn slice(self: Self, len: usize) []addrspace(.global) const T {
            return self.many()[0..len];
        }
    };
}

comptime {
    if (@sizeOf(GlobalPtr(u8)) != 8 or @alignOf(GlobalPtr(u8)) != 8) {
        @compileError("GlobalPtr must be 8-byte sized and aligned");
    }
    if (@sizeOf(GlobalConstPtr(u8)) != 8 or @alignOf(GlobalConstPtr(u8)) != 8) {
        @compileError("GlobalConstPtr must be 8-byte sized and aligned");
    }
}

test "GlobalPtr and GlobalConstPtr are distinct types across element type and constness" {
    try std.testing.expect(GlobalPtr(f16) != GlobalPtr(f32));
    try std.testing.expect(GlobalConstPtr(f16) != GlobalConstPtr(f32));
    try std.testing.expect(GlobalPtr(f16) != GlobalConstPtr(f16));

    const cp16: GlobalConstPtr(f16) = GlobalPtr(f16).fromRaw(0x1000).asConst();
    try std.testing.expectEqual(@as(u64, 0x1000), cp16.raw());
}

test "isGlobalPtr rejects non-GlobalPtr and forged marker types" {
    try std.testing.expect(isGlobalPtr(GlobalPtr(f16)));
    try std.testing.expect(isGlobalPtr(GlobalConstPtr(f32)));
    try std.testing.expect(!isGlobalPtr(u64));
    try std.testing.expect(!isGlobalPtr(struct {
        pub const is_global_ptr = true;
    }));
}

test {
    _ = kernel;
    _ = dtype;
}
