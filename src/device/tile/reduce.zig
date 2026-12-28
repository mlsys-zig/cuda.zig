const std = @import("std");

const abi = @import("abi");
const Bf16 = abi.dtype.Bf16;

const simt = @import("../simt.zig");
const target = @import("../target.zig");

pub const ReduceOp = enum { add, min, max };

inline fn applyOp(comptime T: type, comptime op: ReduceOp, a: T, b: T) T {
    return switch (op) {
        .add => a + b,
        .min => @min(a, b),
        .max => @max(a, b),
    };
}

fn identity(comptime T: type, comptime op: ReduceOp) T {
    return switch (op) {
        .add => 0,
        .min => switch (@typeInfo(T)) {
            .float => std.math.inf(T),
            .int => std.math.maxInt(T),
            else => @compileError("ReduceOp.min requires numeric scalar type"),
        },
        .max => switch (@typeInfo(T)) {
            .float => -std.math.inf(T),
            .int => std.math.minInt(T),
            else => @compileError("ReduceOp.max requires numeric scalar type"),
        },
    };
}

inline fn shflXorValue(comptime T: type, mask: u32, val: T, lane_mask: u32) T {
    if (comptime @typeInfo(T) == .@"struct" and T != Bf16) {
        var out: T = undefined;
        inline for (@typeInfo(T).@"struct".field_names) |name| {
            @field(out, name) = shflXorValue(@FieldType(T, name), mask, @field(val, name), lane_mask);
        }
        return out;
    }
    return simt.warp.shflXor(T, mask, val, lane_mask);
}

inline fn shflDownValue(comptime T: type, mask: u32, val: T, delta: u32) T {
    if (comptime @typeInfo(T) == .@"struct" and T != Bf16) {
        var out: T = undefined;
        inline for (@typeInfo(T).@"struct".field_names) |name| {
            @field(out, name) = shflDownValue(@FieldType(T, name), mask, @field(val, name), delta);
        }
        return out;
    }
    return simt.warp.shflDown(T, mask, val, delta);
}

/// Full-warp reduction returning the combined value in every lane.
pub inline fn warp(comptime T: type, comptime op: ReduceOp, val: T) T {
    if (comptime (T == i32 or T == u32) and target.check(.sm, .gte, 80)) {
        return switch (op) {
            .add => simt.warp.reduxAdd(T, simt.warp.full_mask, val),
            .min => simt.warp.reduxMin(T, simt.warp.full_mask, val),
            .max => simt.warp.reduxMax(T, simt.warp.full_mask, val),
        };
    }

    var acc = val;
    inline for ([_]u32{ 16, 8, 4, 2, 1 }) |offset| {
        const other = simt.warp.shflXor(T, simt.warp.full_mask, acc, offset);
        acc = applyOp(T, op, acc, other);
    }
    return acc;
}

/// Full-warp reduction with a caller-supplied associative, commutative `combine`,
/// returning the combined value in every lane.
pub inline fn warpCustom(comptime T: type, val: T, comptime combine: fn (T, T) T) T {
    var acc = val;
    inline for ([_]u32{ 16, 8, 4, 2, 1 }) |offset| {
        const other = shflXorValue(T, simt.warp.full_mask, acc, offset);
        acc = @call(.always_inline, combine, .{ acc, other });
    }
    return acc;
}

/// Block-wide reduction returning the reduced result to every thread in the block.
/// Callers must synchronize the block before reusing `TempStorage`.
pub fn BlockReduce(comptime T: type, comptime block_threads: u32) type {
    comptime {
        if (block_threads == 0 or block_threads % simt.warp.size != 0) {
            @compileError("BlockReduce block_threads must be a non-zero multiple of 32");
        }
        if (block_threads > 1024) {
            @compileError("BlockReduce block_threads must be <= 1024");
        }
    }

    const num_warps: u32 = block_threads / simt.warp.size;

    return struct {
        pub const TempStorage = [num_warps]T;

        inline fn reduceOp(comptime op: ReduceOp, val: T, storage: *addrspace(.shared) TempStorage) T {
            const warp_val = warp(T, op, val);
            if (comptime num_warps == 1) return warp_val;

            const lane = simt.warp.laneId();
            const warp_id = simt.warp.id();

            if (lane == 0) {
                storage[warp_id] = warp_val;
            }
            simt.block.sync();

            if (warp_id == 0) {
                const v = if (lane < num_warps) storage[lane] else identity(T, op);
                const block_val = warp(T, op, v);
                if (lane == 0) {
                    storage[0] = block_val;
                }
            }
            simt.block.sync();
            return storage[0];
        }

        pub inline fn sum(val: T, storage: *addrspace(.shared) TempStorage) T {
            return reduceOp(.add, val, storage);
        }

        pub inline fn max(val: T, storage: *addrspace(.shared) TempStorage) T {
            return reduceOp(.max, val, storage);
        }

        pub inline fn min(val: T, storage: *addrspace(.shared) TempStorage) T {
            return reduceOp(.min, val, storage);
        }

        pub inline fn reduce(val: T, comptime combine: fn (T, T) T, storage: *addrspace(.shared) TempStorage) T {
            const warp_val = warpCustom(T, val, combine);
            if (comptime num_warps == 1) return warp_val;

            const lane = simt.warp.laneId();
            const warp_id = simt.warp.id();

            if (lane == 0) {
                storage[warp_id] = warp_val;
            }
            simt.block.sync();

            if (warp_id == 0) {
                var block_val = if (lane < num_warps) storage[lane] else storage[0];
                comptime var active: u32 = num_warps;
                comptime var offset: u32 = @as(u32, 1) << (31 - @clz(num_warps - 1));
                inline while (offset > 0) : (offset >>= 1) {
                    const other = shflDownValue(T, simt.warp.full_mask, block_val, offset);
                    if (lane + offset < active) {
                        block_val = @call(.always_inline, combine, .{ block_val, other });
                    }
                    active = @min(active, offset);
                }
                if (lane == 0) {
                    storage[0] = block_val;
                }
            }
            simt.block.sync();
            return storage[0];
        }
    };
}

test "BlockReduce TempStorage sizing matches warp count" {
    try std.testing.expectEqual(@as(usize, 1), @typeInfo(BlockReduce(f32, 32).TempStorage).array.len);
    try std.testing.expectEqual(@as(usize, 4), @typeInfo(BlockReduce(f32, 128).TempStorage).array.len);
    try std.testing.expectEqual(@as(usize, 8), @typeInfo(BlockReduce(f32, 256).TempStorage).array.len);
    try std.testing.expectEqual(@as(usize, 32), @typeInfo(BlockReduce(u32, 1024).TempStorage).array.len);
}
