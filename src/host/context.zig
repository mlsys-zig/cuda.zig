const std = @import("std");

const allocator = @import("allocator.zig");
const Driver = @import("Driver.zig");
const c = Driver.c;

const RawContext = @typeInfo(c.CUcontext).optional.child;

/// Zero-sized capability token representing the top-of-stack active CUDA context on the calling thread.
/// Obtained from `Context.enter().current` or `Context.current()` (for FFI/PyTorch interop).
pub const CurrentContext = struct {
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
    device: c.CUdevice,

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
    pub fn init(drv: Driver, device: u32) Driver.Error!Context {
        _ = drv;
        var dev: c.CUdevice = 0;
        try Driver.check(c.cuDeviceGet(&dev, @intCast(device)));
        var raw_ctx: c.CUcontext = null;
        try Driver.check(c.cuDevicePrimaryCtxRetain(&raw_ctx, dev));
        return .{
            .raw = raw_ctx orelse return Driver.Error.InvalidContext,
            .device = dev,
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
        _ = c.cuDevicePrimaryCtxRelease(self.device);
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
