const std = @import("std");

const simt = @import("../simt.zig");

/// Inclusive prefix sum across the 32 lanes of a warp.
pub inline fn warpInclusive(comptime T: type, val: T) T {
    const lane = simt.warp.laneId();
    var acc = val;
    inline for ([_]u32{ 1, 2, 4, 8, 16 }) |delta| {
        const other = simt.warp.shflUp(T, simt.warp.full_mask, acc, delta);
        if (lane >= delta) {
            acc = other + acc;
        }
    }
    return acc;
}

/// Exclusive prefix sum across the 32 lanes of a warp (lane 0 receives `0`).
pub inline fn warpExclusive(comptime T: type, val: T) T {
    const lane = simt.warp.laneId();
    const inc = warpInclusive(T, val);
    const prev = simt.warp.shflUp(T, simt.warp.full_mask, inc, 1);
    return if (lane == 0) 0 else prev;
}

/// Block-wide prefix sum. Callers must synchronize the block before reusing `TempStorage`.
pub fn BlockScan(comptime T: type, comptime block_threads: u32) type {
    comptime {
        if (block_threads == 0 or block_threads % simt.warp.size != 0) {
            @compileError("BlockScan block_threads must be a non-zero multiple of 32");
        }
        if (block_threads > 1024) {
            @compileError("BlockScan block_threads must be <= 1024");
        }
    }

    const num_warps: u32 = block_threads / simt.warp.size;

    return struct {
        pub const TempStorage = [num_warps]T;

        pub inline fn inclusiveSum(val: T, storage: *addrspace(.shared) TempStorage) T {
            const warp_inc = warpInclusive(T, val);
            if (comptime num_warps == 1) return warp_inc;

            const lane = simt.warp.laneId();
            const warp_id = simt.warp.id();

            if (lane == simt.warp.size - 1) {
                storage[warp_id] = warp_inc;
            }
            simt.block.sync();

            if (warp_id == 0) {
                const warp_total: T = if (lane < num_warps) storage[lane] else 0;
                const warp_prefix = warpExclusive(T, warp_total);
                if (lane < num_warps) {
                    storage[lane] = warp_prefix;
                }
            }
            simt.block.sync();

            return warp_inc + storage[warp_id];
        }

        pub inline fn exclusiveSum(val: T, storage: *addrspace(.shared) TempStorage) T {
            const warp_inc = warpInclusive(T, val);
            const lane = simt.warp.laneId();
            const prev = simt.warp.shflUp(T, simt.warp.full_mask, warp_inc, 1);
            const warp_exc: T = if (lane == 0) 0 else prev;
            if (comptime num_warps == 1) return warp_exc;

            const warp_id = simt.warp.id();

            if (lane == simt.warp.size - 1) {
                storage[warp_id] = warp_inc;
            }
            simt.block.sync();

            if (warp_id == 0) {
                const warp_total: T = if (lane < num_warps) storage[lane] else 0;
                const warp_prefix = warpExclusive(T, warp_total);
                if (lane < num_warps) {
                    storage[lane] = warp_prefix;
                }
            }
            simt.block.sync();

            return warp_exc + storage[warp_id];
        }
    };
}

test "BlockScan TempStorage sizing matches warp count" {
    try std.testing.expectEqual(@as(usize, 1), @typeInfo(BlockScan(u32, 32).TempStorage).array.len);
    try std.testing.expectEqual(@as(usize, 4), @typeInfo(BlockScan(f32, 128).TempStorage).array.len);
    try std.testing.expectEqual(@as(usize, 8), @typeInfo(BlockScan(i32, 256).TempStorage).array.len);
}
