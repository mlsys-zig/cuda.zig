const target = @import("../target.zig");

extern fn @"llvm.nvvm.cp.async.commit.group"() callconv(.c) void;
extern fn @"llvm.nvvm.cp.async.wait.group"(i32) callconv(.c) void;

pub const CacheOp = enum {
    cache_always,
    cache_global,

    fn suffix(comptime self: CacheOp) []const u8 {
        return switch (self) {
            .cache_always => "ca",
            .cache_global => "cg",
        };
    }
};

pub const Prefetch = enum {
    none,
    l2_64b,
    l2_128b,
    l2_256b,

    fn suffix(comptime self: Prefetch) []const u8 {
        return switch (self) {
            .none => "",
            .l2_64b => ".L2::64B",
            .l2_128b => ".L2::128B",
            .l2_256b => ".L2::256B",
        };
    }
};

pub fn copy16(
    comptime cache: CacheOp,
    comptime prefetch: Prefetch,
    smem_ptr: *align(16) addrspace(.shared) anyopaque,
    gmem_ptr: *align(16) addrspace(.global) const anyopaque,
) void {
    target.require(.sm, .gte, 80);
    if (prefetch != .none) target.require(.ptx, .gte, 74);
    const smem_addr: u32 = @truncate(@intFromPtr(smem_ptr));
    const inst = comptime "cp.async." ++ cache.suffix() ++ ".shared.global" ++ prefetch.suffix() ++ " [%[dst]], [%[src]], 16;";
    asm volatile (inst
        :
        : [dst] "r" (smem_addr),
          [src] "l" (@intFromPtr(gmem_ptr)),
        : .{ .memory = true });
}

/// `gmem_ptr` must remain a mapped address even when `pred == false` (zero-fills `smem_ptr`).
pub fn copy16ZeroFill(
    comptime cache: CacheOp,
    comptime prefetch: Prefetch,
    smem_ptr: *align(16) addrspace(.shared) anyopaque,
    gmem_ptr: *align(16) addrspace(.global) const anyopaque,
    pred: bool,
) void {
    target.require(.sm, .gte, 80);
    if (prefetch != .none) target.require(.ptx, .gte, 74);
    const smem_addr: u32 = @truncate(@intFromPtr(smem_ptr));
    const src_size: u32 = if (pred) 16 else 0;
    const inst = comptime "cp.async." ++ cache.suffix() ++ ".shared.global" ++ prefetch.suffix() ++ " [%[dst]], [%[src]], 16, %[sz];";
    asm volatile (inst
        :
        : [dst] "r" (smem_addr),
          [src] "l" (@intFromPtr(gmem_ptr)),
          [sz] "r" (src_size),
        : .{ .memory = true });
}

pub fn commitGroup() void {
    target.require(.sm, .gte, 80);
    @"llvm.nvvm.cp.async.commit.group"();
}

pub fn waitGroup(comptime n: u31) void {
    target.require(.sm, .gte, 80);
    @"llvm.nvvm.cp.async.wait.group"(@as(i32, n));
}

pub fn waitAll() void {
    waitGroup(0);
}
