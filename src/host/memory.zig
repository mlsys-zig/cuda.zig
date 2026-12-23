const std = @import("std");

const abi = @import("../abi.zig");
const Context = @import("context.zig").Context;
const drv = @import("driver.zig");
const Stream = @import("stream.zig").Stream;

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

        pub fn constPtr(self: Self) abi.GlobalConstPtr(T) {
            return self.ptr.asConst();
        }

        pub fn byteSize(self: Self) usize {
            return self.len * @sizeOf(T);
        }

        pub fn subslice(self: Self, start: usize, end: usize) Self {
            std.debug.assert(start <= end and end <= self.len);
            return .{
                .ptr = self.ptr.offset(start),
                .len = end - start,
            };
        }

        pub fn alloc(ctx: Context, len: usize) drv.Error!Self {
            try ctx.bindToThread();
            if (len == 0) return .{ .ptr = abi.GlobalPtr(T).fromRaw(0), .len = 0 };
            const bytes = std.math.mul(usize, len, @sizeOf(T)) catch return drv.Error.OutOfMemory;
            var dptr: u64 = 0;
            try ctx.driver.check(ctx.driver.vt.cuMemAlloc(&dptr, bytes));
            return .{ .ptr = abi.GlobalPtr(T).fromRaw(dptr), .len = len };
        }

        pub fn free(self: Self, ctx: Context) void {
            if (self.ptr.addr == 0) return;
            ctx.bindToThread() catch return;
            _ = ctx.driver.vt.cuMemFree(self.ptr.addr);
        }

        pub fn copyFromHost(self: Self, ctx: Context, src: []const T) drv.Error!void {
            if (src.len != self.len) return drv.Error.LengthMismatch;
            if (src.len == 0) return;
            try ctx.bindToThread();
            try ctx.driver.check(ctx.driver.vt.cuMemcpyHtoD(self.ptr.addr, src.ptr, self.byteSize()));
        }

        pub fn copyToHost(self: Self, ctx: Context, dst: []T) drv.Error!void {
            if (dst.len != self.len) return drv.Error.LengthMismatch;
            if (dst.len == 0) return;
            try ctx.bindToThread();
            try ctx.driver.check(ctx.driver.vt.cuMemcpyDtoH(dst.ptr, self.ptr.addr, self.byteSize()));
        }

        pub fn copyFromHostAsync(self: Self, ctx: Context, stream: Stream, src: []const T) drv.Error!void {
            if (src.len != self.len) return drv.Error.LengthMismatch;
            if (src.len == 0) return;
            try ctx.bindToThread();
            try ctx.driver.check(ctx.driver.vt.cuMemcpyHtoDAsync(self.ptr.addr, src.ptr, self.byteSize(), stream.raw));
        }

        pub fn copyToHostAsync(self: Self, ctx: Context, stream: Stream, dst: []T) drv.Error!void {
            if (dst.len != self.len) return drv.Error.LengthMismatch;
            if (dst.len == 0) return;
            try ctx.bindToThread();
            try ctx.driver.check(ctx.driver.vt.cuMemcpyDtoHAsync(dst.ptr, self.ptr.addr, self.byteSize(), stream.raw));
        }
    };
}
