const std = @import("std");

/// Typed shared-memory region handle bound to a compile-time byte offset.
pub fn SmemSlot(comptime T: type) type {
    return struct {
        const Self = @This();

        byte_offset: usize,

        pub inline fn ptr(comptime self: Self, base: [*]addrspace(.shared) u8) *addrspace(.shared) T {
            return @ptrCast(@alignCast(base + self.byte_offset));
        }
    };
}

/// Compile-time bump allocator for laying out shared-memory regions and computing total byte size.
pub const SmemAllocator = struct {
    cursor: usize = 0,
    high_water: usize = 0,

    pub fn alloc(comptime self: *SmemAllocator, comptime T: type, comptime alignment: usize) SmemSlot(T) {
        if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) {
            @compileError("SmemAllocator alignment must be a non-zero power of two");
        }
        const eff_align: usize = @max(alignment, @alignOf(T));
        const offset = std.mem.alignForward(usize, self.cursor, eff_align);
        const end = offset + @sizeOf(T);
        self.cursor = end;
        if (end > self.high_water) {
            self.high_water = end;
        }
        return .{ .byte_offset = offset };
    }

    pub fn mark(comptime self: SmemAllocator) usize {
        return self.cursor;
    }

    pub fn rewind(comptime self: *SmemAllocator, comptime saved: usize) void {
        if (saved > self.cursor) {
            @compileError("SmemAllocator.rewind target exceeds current cursor");
        }
        self.cursor = saved;
    }

    pub fn totalBytes(comptime self: SmemAllocator) u32 {
        if (self.high_water > std.math.maxInt(u32)) {
            @compileError("SmemAllocator total bytes exceed u32");
        }
        return @intCast(self.high_water);
    }
};

test "SmemAllocator aligns allocations and tracks high-water mark across rewinds" {
    const layout = comptime blk: {
        var smem = SmemAllocator{};
        const header = smem.alloc(u8, 1);
        const aligned_tile = smem.alloc([16]f32, 16);
        const saved = smem.mark();

        const phase_a = smem.alloc([64]f16, 16);
        smem.rewind(saved);

        const phase_b = smem.alloc([8]f32, 16);
        const phase_b_extra = smem.alloc([4]u64, 8);
        break :blk .{
            .header = header,
            .aligned_tile = aligned_tile,
            .phase_a = phase_a,
            .phase_b = phase_b,
            .phase_b_extra = phase_b_extra,
            .total = smem.totalBytes(),
        };
    };

    try std.testing.expectEqual(@as(usize, 0), layout.header.byte_offset);
    try std.testing.expectEqual(@as(usize, 16), layout.aligned_tile.byte_offset);
    try std.testing.expectEqual(@as(usize, 80), layout.phase_a.byte_offset);
    try std.testing.expectEqual(@as(usize, 80), layout.phase_b.byte_offset);
    try std.testing.expectEqual(@as(usize, 112), layout.phase_b_extra.byte_offset);
    // phase_a ends at 80 + 128 = 208; phase_b + extra ends at 112 + 32 = 144.
    try std.testing.expectEqual(@as(u32, 208), layout.total);
}

test "SmemAllocator respects natural type alignment when alignment arg is smaller" {
    const layout = comptime blk: {
        var smem = SmemAllocator{};
        _ = smem.alloc(u8, 1);
        const wide = smem.alloc(u64, 1);
        break :blk .{ .wide = wide, .total = smem.totalBytes() };
    };

    try std.testing.expectEqual(@as(usize, 8), layout.wide.byte_offset);
    try std.testing.expectEqual(@as(u32, 16), layout.total);
}
