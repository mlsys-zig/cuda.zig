const std = @import("std");

const DeviceSlice = @import("memory.zig").DeviceSlice;
const Driver = @import("Driver.zig");
const c = Driver.c;

/// Type-erased GPU VRAM allocator interface.
/// Implementations must guarantee at least 256-byte alignment for all non-empty allocations.
pub const DeviceAllocator = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        alloc: *const fn (ctx: *anyopaque, len: usize) Driver.Error!u64,
        free: *const fn (ctx: *anyopaque, dptr: u64, len: usize) void,
    };

    pub fn alloc(self: DeviceAllocator, comptime T: type, len: usize) Driver.Error!DeviceSlice(T) {
        if (@sizeOf(T) == 0) {
            @compileError("DeviceAllocator does not support zero-sized types");
        }
        if (len == 0) {
            return DeviceSlice(T){ .ptr = .nullptr, .len = 0 };
        }
        const dptr = try self.vtable.alloc(self.ptr, len * @sizeOf(T));
        return DeviceSlice(T){ .ptr = .fromRaw(dptr), .len = len };
    }

    pub fn free(self: DeviceAllocator, comptime T: type, slice: DeviceSlice(T)) void {
        if (slice.len == 0 or slice.ptr.raw() == 0) return;
        self.vtable.free(self.ptr, slice.ptr.raw(), slice.byteSize());
    }
};

pub const cu_mem_vtable = DeviceAllocator.VTable{
    .alloc = cuMemAlloc,
    .free = cuMemFree,
};

fn cuMemAlloc(ctx: *anyopaque, len: usize) Driver.Error!u64 {
    _ = ctx;
    if (len == 0) return 0;
    var dptr: c.CUdeviceptr = 0;
    try Driver.check(c.cuMemAlloc(&dptr, len));
    return dptr;
}

fn cuMemFree(ctx: *anyopaque, dptr: u64, len: usize) void {
    _ = ctx;
    _ = len;
    if (dptr == 0) return;
    _ = c.cuMemFree(dptr);
}

pub const cu_mem_async_vtable = DeviceAllocator.VTable{
    .alloc = cuMemAllocAsync,
    .free = cuMemFreeAsync,
};

fn cuMemAllocAsync(ctx: *anyopaque, len: usize) Driver.Error!u64 {
    if (len == 0) return 0;
    const stream: c.CUstream = @ptrCast(ctx);
    var dptr: c.CUdeviceptr = 0;
    try Driver.check(c.cuMemAllocAsync(&dptr, len, stream));
    return dptr;
}

fn cuMemFreeAsync(ctx: *anyopaque, dptr: u64, len: usize) void {
    _ = len;
    if (dptr == 0) return;
    const stream: c.CUstream = @ptrCast(ctx);
    _ = c.cuMemFreeAsync(dptr, stream);
}

pub const pinned_vtable = std.mem.Allocator.VTable{
    .alloc = pinnedAlloc,
    .resize = std.mem.Allocator.noResize,
    .remap = std.mem.Allocator.noRemap,
    .free = pinnedFree,
};

fn pinnedAlloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
    _ = ctx;
    _ = ret_addr;
    if (alignment.toByteUnits() > 256) return null;
    if (len == 0) return null;
    var raw: ?*anyopaque = null;
    if (c.cuMemAllocHost(&raw, len) != c.CUDA_SUCCESS) return null;
    return @ptrCast(raw orelse return null);
}

fn pinnedFree(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
    _ = ctx;
    _ = alignment;
    _ = ret_addr;
    if (memory.len == 0) return;
    _ = c.cuMemFreeHost(@ptrCast(memory.ptr));
}
