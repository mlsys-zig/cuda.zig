const std = @import("std");

const abi = @import("abi");

const CurrentContext = @import("context.zig").CurrentContext;
const Driver = @import("Driver.zig");
const c = Driver.c;

pub fn DeviceSlice(comptime T: type) type {
    if (@sizeOf(T) == 0) {
        @compileError("DeviceSlice does not support zero-sized types");
    }

    return struct {
        const Self = @This();

        ptr: abi.GlobalPtr(T),
        len: usize,

        pub fn fromRaw(ptr: abi.GlobalPtr(T), len: usize) Self {
            return .{ .ptr = ptr, .len = len };
        }

        pub fn byteSize(self: Self) usize {
            return self.len * @sizeOf(T);
        }

        pub fn constPtr(self: Self) abi.GlobalConstPtr(T) {
            return self.ptr.asConst();
        }

        pub fn subslice(self: Self, start: usize, end: usize) Self {
            std.debug.assert(start <= end and end <= self.len);
            return .{
                .ptr = self.ptr.offset(start),
                .len = end - start,
            };
        }

        pub fn alloc(ctx: CurrentContext, len: usize) Driver.Error!Self {
            _ = ctx;
            if (len == 0) return .{ .ptr = .fromRaw(0), .len = 0 };
            const bytes = std.math.mul(usize, len, @sizeOf(T)) catch return Driver.Error.OutOfMemory;
            var dptr: c.CUdeviceptr = 0;
            try Driver.check(c.cuMemAlloc(&dptr, bytes));
            return .{ .ptr = .fromRaw(dptr), .len = len };
        }

        pub fn free(self: Self, ctx: CurrentContext) void {
            _ = ctx;
            if (self.ptr.addr == 0) return;
            _ = c.cuMemFree(self.ptr.addr);
        }
    };
}
