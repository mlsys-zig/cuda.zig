const std = @import("std");

const Device = @import("Device.zig");
const DeviceSlice = @import("memory.zig").DeviceSlice;
const Driver = @import("Driver.zig");
const c = Driver.c;
const Stream = @import("stream.zig").Stream;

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

/// Explicit device-scoped memory pool (`CUmemoryPool`).
pub const MemPool = struct {
    raw: c.CUmemoryPool,

    /// Immutable creation properties (`CUmemPoolProps`).
    pub const Props = struct {
        max_size: usize = 0,
    };

    /// Mutable policy attributes (`CUmemPool_attribute`).
    pub const Attr = union(enum) {
        release_threshold: u64,
        reuse_follow_event_dependencies: bool,
        reuse_allow_opportunistic: bool,
        reuse_allow_internal_dependencies: bool,
    };

    const default_props: c.CUmemPoolProps = blk: {
        var p = std.mem.zeroes(c.CUmemPoolProps);
        p.allocType = c.CU_MEM_ALLOCATION_TYPE_PINNED;
        p.handleTypes = c.CU_MEM_HANDLE_TYPE_NONE;
        p.location.type = c.CU_MEM_LOCATION_TYPE_DEVICE;
        break :blk p;
    };

    /// Creates a device memory pool with `props` using CUDA default attributes.
    pub fn init(device: Device, props: Props) Driver.Error!MemPool {
        var c_props = default_props;
        c_props.location.id = device.raw;
        c_props.maxSize = props.max_size;
        var raw_pool: c.CUmemoryPool = null;
        try Driver.check(c.cuMemPoolCreate(&raw_pool, &c_props));
        return .{ .raw = raw_pool };
    }

    pub fn deinit(self: MemPool) void {
        if (self.raw == null) return;
        _ = c.cuMemPoolDestroy(self.raw);
    }

    pub fn set(self: MemPool, attr: Attr) Driver.Error!void {
        switch (attr) {
            .release_threshold => |v| {
                var val = v;
                try Driver.check(c.cuMemPoolSetAttribute(self.raw, c.CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &val));
            },
            .reuse_follow_event_dependencies => |v| {
                var val: c_int = @intFromBool(v);
                try Driver.check(c.cuMemPoolSetAttribute(self.raw, c.CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES, &val));
            },
            .reuse_allow_opportunistic => |v| {
                var val: c_int = @intFromBool(v);
                try Driver.check(c.cuMemPoolSetAttribute(self.raw, c.CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC, &val));
            },
            .reuse_allow_internal_dependencies => |v| {
                var val: c_int = @intFromBool(v);
                try Driver.check(c.cuMemPoolSetAttribute(self.raw, c.CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES, &val));
            },
        }
    }

    pub fn trim(self: MemPool, min_bytes_to_keep: usize) Driver.Error!void {
        try Driver.check(c.cuMemPoolTrimTo(self.raw, min_bytes_to_keep));
    }

    /// Returns a stack-owned `{ pool, stream }` adapter for stream-ordered pool allocations.
    /// Requires a non-default stream.
    pub fn streamAllocator(self: MemPool, stream: Stream) StreamPoolAllocator {
        std.debug.assert(stream.raw != null);
        return .{ .pool = self, .stream = stream };
    }
};

/// Stack-owned adapter exposing a `DeviceAllocator` backed by `cuMemAllocFromPoolAsync` / `cuMemFreeAsync`.
pub const StreamPoolAllocator = struct {
    pool: MemPool,
    stream: Stream,

    pub fn allocator(self: *StreamPoolAllocator) DeviceAllocator {
        return .{
            .ptr = self,
            .vtable = &cu_mem_pool_vtable,
        };
    }
};

const cu_mem_pool_vtable = DeviceAllocator.VTable{
    .alloc = cuMemAllocFromPoolAsync,
    .free = cuMemFreeAsync,
};

fn cuMemAllocFromPoolAsync(ctx: *anyopaque, len: usize) Driver.Error!u64 {
    if (len == 0) return 0;
    const self: *StreamPoolAllocator = @ptrCast(@alignCast(ctx));
    var dptr: c.CUdeviceptr = 0;
    try Driver.check(c.cuMemAllocFromPoolAsync(&dptr, len, self.pool.raw, self.stream.raw));
    return dptr;
}

fn cuMemFreeAsync(ctx: *anyopaque, dptr: u64, len: usize) void {
    _ = len;
    if (dptr == 0) return;
    const self: *StreamPoolAllocator = @ptrCast(@alignCast(ctx));
    _ = c.cuMemFreeAsync(dptr, self.stream.raw);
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
