const abi = @import("../abi.zig");
const Dim3 = abi.Dim3;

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
