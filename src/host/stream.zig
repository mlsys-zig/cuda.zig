const std = @import("std");

const cu_mem_async_vtable = @import("allocator.zig").cu_mem_async_vtable;
const CurrentContext = @import("context.zig").CurrentContext;
const DeviceAllocator = @import("allocator.zig").DeviceAllocator;
const DeviceConstSlice = @import("memory.zig").DeviceConstSlice;
const DeviceSlice = @import("memory.zig").DeviceSlice;
const Driver = @import("Driver.zig");
const c = Driver.c;

pub const Stream = struct {
    raw: c.CUstream = null,

    pub const default = Stream{ .raw = null };

    pub fn fromRaw(raw: ?*anyopaque) Stream {
        return .{ .raw = @ptrCast(raw) };
    }

    pub fn init(ctx: CurrentContext) Driver.Error!Stream {
        _ = ctx;
        var raw_stream: c.CUstream = null;
        try Driver.check(c.cuStreamCreate(&raw_stream, @intCast(c.CU_STREAM_NON_BLOCKING)));
        return .{ .raw = raw_stream };
    }

    pub fn deinit(self: Stream, ctx: CurrentContext) void {
        _ = ctx;
        if (self.raw == null) return;
        _ = c.cuStreamDestroy(self.raw);
    }

    /// Stream-ordered device allocator backed by `cuMemAllocAsync` / `cuMemFreeAsync`.
    /// Requires a non-default stream; allocations and frees are ordered on this stream.
    pub fn allocator(self: Stream) DeviceAllocator {
        std.debug.assert(self.raw != null);
        return .{
            .ptr = @ptrCast(self.raw.?),
            .vtable = &cu_mem_async_vtable,
        };
    }

    pub fn synchronize(self: Stream) Driver.Error!void {
        try Driver.check(c.cuStreamSynchronize(self.raw));
    }

    pub fn copyHtoD(self: Stream, comptime T: type, dst: DeviceSlice(T), src: []const T) Driver.Error!void {
        if (src.len != dst.len) return Driver.Error.LengthMismatch;
        if (src.len == 0) return;
        try Driver.check(c.cuMemcpyHtoDAsync(dst.ptr.raw(), src.ptr, dst.byteSize(), self.raw));
    }

    pub fn copyDtoH(self: Stream, comptime T: type, dst: []T, src: DeviceConstSlice(T)) Driver.Error!void {
        if (dst.len != src.len) return Driver.Error.LengthMismatch;
        if (dst.len == 0) return;
        try Driver.check(c.cuMemcpyDtoHAsync(dst.ptr, src.ptr.raw(), src.byteSize(), self.raw));
    }

    pub fn copyDtoD(self: Stream, comptime T: type, dst: DeviceSlice(T), src: DeviceConstSlice(T)) Driver.Error!void {
        if (dst.len != src.len) return Driver.Error.LengthMismatch;
        if (dst.len == 0) return;
        try Driver.check(c.cuMemcpyDtoDAsync(dst.ptr.raw(), src.ptr.raw(), dst.byteSize(), self.raw));
    }

    pub fn waitEvent(self: Stream, event: Event) Driver.Error!void {
        try Driver.check(c.cuStreamWaitEvent(self.raw, event.raw, 0));
    }

    pub fn query(self: Stream) Driver.Error!bool {
        return switch (c.cuStreamQuery(self.raw)) {
            c.CUDA_SUCCESS => true,
            c.CUDA_ERROR_NOT_READY => false,
            else => |res| {
                try Driver.check(res);
                unreachable;
            },
        };
    }
};

pub const Event = struct {
    raw: c.CUevent,

    pub fn init(ctx: CurrentContext, timing: bool, blocking: bool) Driver.Error!Event {
        _ = ctx;
        var flags: c_uint = 0;
        if (blocking) flags |= @intCast(c.CU_EVENT_BLOCKING_SYNC);
        if (!timing) flags |= @intCast(c.CU_EVENT_DISABLE_TIMING);
        var raw_ev: c.CUevent = null;
        try Driver.check(c.cuEventCreate(&raw_ev, flags));
        return .{ .raw = raw_ev };
    }

    pub fn deinit(self: Event, ctx: CurrentContext) void {
        _ = ctx;
        if (self.raw == null) return;
        _ = c.cuEventDestroy(self.raw);
    }

    pub fn record(self: Event, stream: Stream) Driver.Error!void {
        try Driver.check(c.cuEventRecord(self.raw, stream.raw));
    }

    pub fn query(self: Event) Driver.Error!bool {
        return switch (c.cuEventQuery(self.raw)) {
            c.CUDA_SUCCESS => true,
            c.CUDA_ERROR_NOT_READY => false,
            else => |res| {
                try Driver.check(res);
                unreachable;
            },
        };
    }

    pub fn synchronize(self: Event) Driver.Error!void {
        try Driver.check(c.cuEventSynchronize(self.raw));
    }

    pub fn elapsedMs(start: Event, end: Event) Driver.Error!f32 {
        var ms: f32 = 0;
        try Driver.check(c.cuEventElapsedTime(&ms, start.raw, end.raw));
        return ms;
    }
};
