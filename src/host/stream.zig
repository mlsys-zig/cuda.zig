const std = @import("std");

const CurrentContext = @import("context.zig").CurrentContext;
const DeviceConstSlice = @import("memory.zig").DeviceConstSlice;
const DeviceSlice = @import("memory.zig").DeviceSlice;
const Driver = @import("Driver.zig");
const c = Driver.c;

const RawStream = @typeInfo(c.CUstream).optional.child;

pub const Stream = struct {
    raw: RawStream,

    pub fn fromRaw(raw: *anyopaque) Stream {
        std.debug.assert(@intFromPtr(raw) > 2);
        return .{ .raw = @ptrCast(raw) };
    }

    pub fn init(_: CurrentContext) Driver.Error!Stream {
        var raw_stream: c.CUstream = null;
        try Driver.check(c.cuStreamCreate(&raw_stream, @intCast(c.CU_STREAM_NON_BLOCKING)));
        return .{ .raw = raw_stream orelse return Driver.Error.InvalidHandle };
    }

    pub fn deinit(self: Stream, _: CurrentContext) void {
        _ = c.cuStreamDestroy(self.raw);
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

    /// Fills `dst` with `value` asynchronously on this stream.
    /// Supports 1-, 2-, and 4-byte element types; zero-length slices are a no-op.
    pub fn memset(self: Stream, comptime T: type, dst: DeviceSlice(T), value: T) Driver.Error!void {
        if (dst.len == 0) return;
        switch (@sizeOf(T)) {
            1 => try Driver.check(c.cuMemsetD8Async(dst.ptr.raw(), @bitCast(value), dst.len, self.raw)),
            2 => try Driver.check(c.cuMemsetD16Async(dst.ptr.raw(), @bitCast(value), dst.len, self.raw)),
            4 => try Driver.check(c.cuMemsetD32Async(dst.ptr.raw(), @bitCast(value), dst.len, self.raw)),
            else => @compileError("Stream.memset only supports 1-, 2-, and 4-byte types, got " ++ @typeName(T)),
        }
    }

    pub fn recordEvent(self: Stream, event: Event, mode: Event.Mode) Driver.Error!void {
        const flags: c_uint = switch (mode) {
            .default => c.CU_EVENT_RECORD_DEFAULT,
            .external => c.CU_EVENT_RECORD_EXTERNAL,
        };
        try Driver.check(c.cuEventRecordWithFlags(event.raw, self.raw, flags));
    }

    pub fn waitEvent(self: Stream, event: Event, mode: Event.Mode) Driver.Error!void {
        const flags: c_uint = switch (mode) {
            .default => c.CU_EVENT_WAIT_DEFAULT,
            .external => c.CU_EVENT_WAIT_EXTERNAL,
        };
        try Driver.check(c.cuStreamWaitEvent(self.raw, event.raw, flags));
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

    pub const Mode = enum {
        /// Normal stream op; inside stream capture, tracks internal capture fork/join dependencies only.
        default,
        /// Inside stream capture, emits an explicit graph event node; behaves like `.default` outside capture.
        external,
    };

    pub fn init(_: CurrentContext, timing: bool, blocking: bool) Driver.Error!Event {
        var flags: c_uint = 0;
        if (blocking) flags |= @intCast(c.CU_EVENT_BLOCKING_SYNC);
        if (!timing) flags |= @intCast(c.CU_EVENT_DISABLE_TIMING);
        var raw_ev: c.CUevent = null;
        try Driver.check(c.cuEventCreate(&raw_ev, flags));
        return .{ .raw = raw_ev };
    }

    pub fn deinit(self: Event, _: CurrentContext) void {
        if (self.raw == null) return;
        _ = c.cuEventDestroy(self.raw);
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
