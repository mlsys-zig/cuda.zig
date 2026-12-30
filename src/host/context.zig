const std = @import("std");

const allocator = @import("allocator.zig");
const Device = @import("Device.zig");
const Driver = @import("Driver.zig");
const c = Driver.c;

const RawContext = @typeInfo(c.CUcontext).optional.child;

/// Zero-sized capability token representing the top-of-stack active CUDA context on the calling thread.
/// Obtained from `Context.enter().current` or `Context.current()` (for FFI/PyTorch interop).
pub const CurrentContext = struct {
    pub const MemInfo = struct {
        free: usize,
        total: usize,
    };

    pub fn device(_: CurrentContext) Driver.Error!Device {
        var raw_dev: c.CUdevice = 0;
        try Driver.check(c.cuCtxGetDevice(&raw_dev));
        return .{ .raw = raw_dev };
    }

    pub fn memInfo(_: CurrentContext) Driver.Error!MemInfo {
        var free: usize = 0;
        var total: usize = 0;
        try Driver.check(c.cuMemGetInfo(&free, &total));
        return .{ .free = free, .total = total };
    }

    pub fn synchronize(_: CurrentContext) Driver.Error!void {
        try Driver.check(c.cuCtxSynchronize());
    }

    /// Synchronous device allocator backed by `cuMemAlloc` / `cuMemFree` on this context.
    pub fn deviceAllocator(_: CurrentContext) allocator.DeviceAllocator {
        return .{
            .ptr = undefined,
            .vtable = &allocator.cu_mem_vtable,
        };
    }

    /// Page-locked host allocator backed by `cuMemAllocHost` / `cuMemFreeHost` on this context.
    pub fn pinnedAllocator(_: CurrentContext) std.mem.Allocator {
        return .{
            .ptr = undefined,
            .vtable = &allocator.pinned_vtable,
        };
    }
};

/// Retained primary CUDA context for a physical device.
/// Thread-safe handle; does not modify thread-local context state until `enter()` is called.
pub const Context = struct {
    raw: RawContext,
    device: Device,

    pub const Guard = struct {
        raw: RawContext,
        current: CurrentContext = .{},

        pub fn exit(self: Guard) void {
            var popped: c.CUcontext = null;
            const res = c.cuCtxPopCurrent(&popped);
            std.debug.assert(res == c.CUDA_SUCCESS);
            std.debug.assert(popped == self.raw);
        }
    };

    /// Retains the primary context for `device` without binding it to the calling thread.
    pub fn init(device: Device) Driver.Error!Context {
        var raw_ctx: c.CUcontext = null;
        try Driver.check(c.cuDevicePrimaryCtxRetain(&raw_ctx, device.raw));
        return .{
            .raw = raw_ctx orelse return Driver.Error.InvalidContext,
            .device = device,
        };
    }

    /// Returns a `CurrentContext` token if a CUDA context is already active on the calling thread
    /// (for interop with frameworks such as PyTorch).
    pub fn current() Driver.Error!CurrentContext {
        var raw_ctx: c.CUcontext = null;
        try Driver.check(c.cuCtxGetCurrent(&raw_ctx));
        if (raw_ctx == null) return Driver.Error.InvalidContext;
        return .{};
    }

    pub fn deinit(self: *Context) void {
        _ = c.cuDevicePrimaryCtxRelease(self.device.raw);
        self.* = undefined;
    }

    /// Binds this context to the calling thread via `cuCtxPushCurrent`.
    /// Assumes at most one active `enter()` layer per thread; do not nest `enter()` calls
    /// while holding an existing `CurrentContext` token from an outer `Guard`.
    pub fn enter(self: Context) Driver.Error!Guard {
        try Driver.check(c.cuCtxPushCurrent(self.raw));
        return .{ .raw = self.raw };
    }
};

test "CurrentContext is zero-sized" {
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(CurrentContext));
}
