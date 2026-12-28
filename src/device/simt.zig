const abi = @import("abi");
const Bf16 = abi.dtype.Bf16;
const Dim3 = abi.Dim3;

const target = @import("target.zig");

extern fn @"llvm.nvvm.read.ptx.sreg.tid.x"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.tid.y"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.tid.z"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.ctaid.x"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.ctaid.y"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.ctaid.z"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.ntid.x"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.ntid.y"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.ntid.z"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.nctaid.x"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.nctaid.y"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.nctaid.z"() callconv(.c) u32;
extern fn @"llvm.nvvm.read.ptx.sreg.laneid"() callconv(.c) u32;
extern fn @"llvm.nvvm.barrier0"() callconv(.c) void;
extern fn @"llvm.nvvm.barrier.sync"(u32) callconv(.c) void;
extern fn @"llvm.nvvm.bar.warp.sync"(u32) callconv(.c) void;
extern fn @"llvm.nvvm.activemask"() callconv(.c) u32;
extern fn @"llvm.nvvm.vote.all.sync"(u32, bool) callconv(.c) bool;
extern fn @"llvm.nvvm.vote.any.sync"(u32, bool) callconv(.c) bool;
extern fn @"llvm.nvvm.vote.ballot.sync"(u32, bool) callconv(.c) u32;
extern fn @"llvm.nvvm.shfl.sync.idx.i32"(u32, i32, i32, i32) callconv(.c) i32;
extern fn @"llvm.nvvm.shfl.sync.up.i32"(u32, i32, i32, i32) callconv(.c) i32;
extern fn @"llvm.nvvm.shfl.sync.down.i32"(u32, i32, i32, i32) callconv(.c) i32;
extern fn @"llvm.nvvm.shfl.sync.bfly.i32"(u32, i32, i32, i32) callconv(.c) i32;
extern fn @"llvm.nvvm.shfl.sync.idx.f32"(u32, f32, i32, i32) callconv(.c) f32;
extern fn @"llvm.nvvm.shfl.sync.up.f32"(u32, f32, i32, i32) callconv(.c) f32;
extern fn @"llvm.nvvm.shfl.sync.down.f32"(u32, f32, i32, i32) callconv(.c) f32;
extern fn @"llvm.nvvm.shfl.sync.bfly.f32"(u32, f32, i32, i32) callconv(.c) f32;
extern fn @"llvm.nvvm.redux.sync.add"(i32, u32) callconv(.c) i32;
extern fn @"llvm.nvvm.redux.sync.min"(i32, u32) callconv(.c) i32;
extern fn @"llvm.nvvm.redux.sync.max"(i32, u32) callconv(.c) i32;
extern fn @"llvm.nvvm.redux.sync.umin"(u32, u32) callconv(.c) u32;
extern fn @"llvm.nvvm.redux.sync.umax"(u32, u32) callconv(.c) u32;

pub const thread = struct {
    pub inline fn idX() u32 {
        return @"llvm.nvvm.read.ptx.sreg.tid.x"();
    }

    pub inline fn idY() u32 {
        return @"llvm.nvvm.read.ptx.sreg.tid.y"();
    }

    pub inline fn idZ() u32 {
        return @"llvm.nvvm.read.ptx.sreg.tid.z"();
    }

    pub inline fn id() Dim3 {
        return .{ .x = idX(), .y = idY(), .z = idZ() };
    }

    pub inline fn linearId() u32 {
        return idX() + block.dimX() * (idY() + block.dimY() * idZ());
    }
};

pub const warp = struct {
    pub const size: u32 = 32;
    pub const full_mask: u32 = 0xffff_ffff;

    pub inline fn laneId() u32 {
        return @"llvm.nvvm.read.ptx.sreg.laneid"();
    }

    pub inline fn id() u32 {
        return thread.linearId() >> 5;
    }

    pub inline fn id1D() u32 {
        return thread.idX() >> 5;
    }

    pub inline fn sync(mask: u32) void {
        @"llvm.nvvm.bar.warp.sync"(mask);
    }

    pub inline fn activeMask() u32 {
        return @"llvm.nvvm.activemask"();
    }

    pub inline fn voteAll(mask: u32, pred: bool) bool {
        return @"llvm.nvvm.vote.all.sync"(mask, pred);
    }

    pub inline fn voteAny(mask: u32, pred: bool) bool {
        return @"llvm.nvvm.vote.any.sync"(mask, pred);
    }

    pub inline fn ballot(mask: u32, pred: bool) u32 {
        return @"llvm.nvvm.vote.ballot.sync"(mask, pred);
    }

    const ShflOp = enum { index, up, down, butterfly };

    inline fn shflI32(comptime op: ShflOp, mask: u32, val: i32, arg: u32) i32 {
        const b: i32 = @bitCast(arg);
        return switch (op) {
            .index => @"llvm.nvvm.shfl.sync.idx.i32"(mask, val, b, 31),
            .up => @"llvm.nvvm.shfl.sync.up.i32"(mask, val, b, 0),
            .down => @"llvm.nvvm.shfl.sync.down.i32"(mask, val, b, 31),
            .butterfly => @"llvm.nvvm.shfl.sync.bfly.i32"(mask, val, b, 31),
        };
    }

    inline fn shflF32(comptime op: ShflOp, mask: u32, val: f32, arg: u32) f32 {
        const b: i32 = @bitCast(arg);
        return switch (op) {
            .index => @"llvm.nvvm.shfl.sync.idx.f32"(mask, val, b, 31),
            .up => @"llvm.nvvm.shfl.sync.up.f32"(mask, val, b, 0),
            .down => @"llvm.nvvm.shfl.sync.down.f32"(mask, val, b, 31),
            .butterfly => @"llvm.nvvm.shfl.sync.bfly.f32"(mask, val, b, 31),
        };
    }

    inline fn shfl(comptime op: ShflOp, comptime T: type, mask: u32, val: T, arg: u32) T {
        return switch (T) {
            i32 => shflI32(op, mask, val, arg),
            u32 => @bitCast(shflI32(op, mask, @bitCast(val), arg)),
            f32 => shflF32(op, mask, val, arg),
            f16 => blk: {
                const widened: u32 = @as(u16, @bitCast(val));
                const res: u32 = @bitCast(shflI32(op, mask, @bitCast(widened), arg));
                break :blk @bitCast(@as(u16, @truncate(res)));
            },
            Bf16 => blk: {
                const widened: u32 = val.bits;
                const res: u32 = @bitCast(shflI32(op, mask, @bitCast(widened), arg));
                break :blk .{ .bits = @truncate(res) };
            },
            u64, i64, f64 => blk: {
                const halves: [2]i32 = @bitCast(val);
                const out = [2]i32{
                    shflI32(op, mask, halves[0], arg),
                    shflI32(op, mask, halves[1], arg),
                };
                break :blk @bitCast(out);
            },
            else => @compileError("warp shuffle supports u32, i32, f32, f16, Bf16, u64, i64, and f64"),
        };
    }

    pub inline fn shflIdx(comptime T: type, mask: u32, val: T, src_lane: u32) T {
        return shfl(.index, T, mask, val, src_lane);
    }

    pub inline fn shflUp(comptime T: type, mask: u32, val: T, delta: u32) T {
        return shfl(.up, T, mask, val, delta);
    }

    pub inline fn shflDown(comptime T: type, mask: u32, val: T, delta: u32) T {
        return shfl(.down, T, mask, val, delta);
    }

    pub inline fn shflXor(comptime T: type, mask: u32, val: T, lane_mask: u32) T {
        return shfl(.butterfly, T, mask, val, lane_mask);
    }

    pub inline fn reduxAdd(comptime T: type, mask: u32, val: T) T {
        target.require(.sm, .gte, 80);
        return switch (T) {
            i32 => @"llvm.nvvm.redux.sync.add"(val, mask),
            u32 => @bitCast(@"llvm.nvvm.redux.sync.add"(@bitCast(val), mask)),
            else => @compileError("warp.reduxAdd supports i32 and u32"),
        };
    }

    pub inline fn reduxMin(comptime T: type, mask: u32, val: T) T {
        target.require(.sm, .gte, 80);
        return switch (T) {
            i32 => @"llvm.nvvm.redux.sync.min"(val, mask),
            u32 => @"llvm.nvvm.redux.sync.umin"(val, mask),
            else => @compileError("warp.reduxMin supports i32 and u32"),
        };
    }

    pub inline fn reduxMax(comptime T: type, mask: u32, val: T) T {
        target.require(.sm, .gte, 80);
        return switch (T) {
            i32 => @"llvm.nvvm.redux.sync.max"(val, mask),
            u32 => @"llvm.nvvm.redux.sync.umax"(val, mask),
            else => @compileError("warp.reduxMax supports i32 and u32"),
        };
    }
};

pub const block = struct {
    pub inline fn idX() u32 {
        return @"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    }

    pub inline fn idY() u32 {
        return @"llvm.nvvm.read.ptx.sreg.ctaid.y"();
    }

    pub inline fn idZ() u32 {
        return @"llvm.nvvm.read.ptx.sreg.ctaid.z"();
    }

    pub inline fn id() Dim3 {
        return .{ .x = idX(), .y = idY(), .z = idZ() };
    }

    pub inline fn dimX() u32 {
        return @"llvm.nvvm.read.ptx.sreg.ntid.x"();
    }

    pub inline fn dimY() u32 {
        return @"llvm.nvvm.read.ptx.sreg.ntid.y"();
    }

    pub inline fn dimZ() u32 {
        return @"llvm.nvvm.read.ptx.sreg.ntid.z"();
    }

    pub inline fn dim() Dim3 {
        return .{ .x = dimX(), .y = dimY(), .z = dimZ() };
    }

    pub inline fn sync() void {
        @"llvm.nvvm.barrier0"();
    }

    pub inline fn syncBarrier(comptime barrier_id: u32) void {
        comptime {
            if (barrier_id >= 16) @compileError("PTX barrier.sync ID must be in 0..15");
        }
        @"llvm.nvvm.barrier.sync"(barrier_id);
    }

    pub inline fn sharedPtr(
        comptime T: type,
        smem_base: [*]addrspace(.shared) u8,
        byte_offset: usize,
    ) [*]addrspace(.shared) T {
        return @ptrCast(@alignCast(smem_base + byte_offset));
    }
};

pub const grid = struct {
    pub inline fn dimX() u32 {
        return @"llvm.nvvm.read.ptx.sreg.nctaid.x"();
    }

    pub inline fn dimY() u32 {
        return @"llvm.nvvm.read.ptx.sreg.nctaid.y"();
    }

    pub inline fn dimZ() u32 {
        return @"llvm.nvvm.read.ptx.sreg.nctaid.z"();
    }

    pub inline fn dim() Dim3 {
        return .{ .x = dimX(), .y = dimY(), .z = dimZ() };
    }
};
