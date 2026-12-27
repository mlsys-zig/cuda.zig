const std = @import("std");

const abi = @import("abi");

/// Non-owning view mirroring `[]T` in CUDA device global memory.
pub fn DeviceSlice(comptime T: type) type {
    if (@sizeOf(T) == 0) {
        @compileError("DeviceSlice does not support zero-sized types");
    }

    return struct {
        const Self = @This();

        ptr: abi.GlobalPtr(T),
        len: usize,

        pub fn byteSize(self: Self) usize {
            return self.len * @sizeOf(T);
        }

        pub fn constPtr(self: Self) abi.GlobalConstPtr(T) {
            return self.ptr.asConst();
        }

        pub fn asConst(self: Self) DeviceConstSlice(T) {
            return .{ .ptr = self.ptr.asConst(), .len = self.len };
        }

        pub fn subslice(self: Self, start: usize, end: usize) Self {
            std.debug.assert(start <= end and end <= self.len);
            return .{
                .ptr = .fromRaw(self.ptr.raw() + @as(u64, @intCast(start)) * @sizeOf(T)),
                .len = end - start,
            };
        }
    };
}

/// Non-owning read-only view mirroring `[]const T` in CUDA device global memory.
pub fn DeviceConstSlice(comptime T: type) type {
    if (@sizeOf(T) == 0) {
        @compileError("DeviceConstSlice does not support zero-sized types");
    }

    return struct {
        const Self = @This();

        ptr: abi.GlobalConstPtr(T),
        len: usize,

        pub fn byteSize(self: Self) usize {
            return self.len * @sizeOf(T);
        }

        pub fn subslice(self: Self, start: usize, end: usize) Self {
            std.debug.assert(start <= end and end <= self.len);
            return .{
                .ptr = .fromRaw(self.ptr.raw() + @as(u64, @intCast(start)) * @sizeOf(T)),
                .len = end - start,
            };
        }
    };
}

test "DeviceSlice subslice and const view preserve element byte stride" {
    const slice = DeviceSlice(f16){ .ptr = .fromRaw(0x1000), .len = 16 };
    try std.testing.expectEqual(@as(usize, 32), slice.byteSize());
    try std.testing.expectEqual(@as(u64, 0x1000), slice.constPtr().raw());

    const sub = slice.subslice(4, 12);
    try std.testing.expectEqual(@as(usize, 8), sub.len);
    try std.testing.expectEqual(@as(usize, 16), sub.byteSize());
    try std.testing.expectEqual(@as(u64, 0x1008), sub.ptr.raw());

    const csub = slice.asConst().subslice(2, 6);
    try std.testing.expectEqual(@as(usize, 4), csub.len);
    try std.testing.expectEqual(@as(usize, 8), csub.byteSize());
    try std.testing.expectEqual(@as(u64, 0x1004), csub.ptr.raw());
}
