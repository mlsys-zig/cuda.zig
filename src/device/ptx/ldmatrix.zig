const target = @import("../target.zig");

const Regs2 = extern struct { r0: u32, r1: u32 };
const Regs4 = extern struct { r0: u32, r1: u32, r2: u32, r3: u32 };

extern fn @"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x1.b16.p3"(*addrspace(.shared) const anyopaque) callconv(.c) u32;
extern fn @"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x2.b16.p3"(*addrspace(.shared) const anyopaque) callconv(.c) Regs2;
extern fn @"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.b16.p3"(*addrspace(.shared) const anyopaque) callconv(.c) Regs4;
extern fn @"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x1.trans.b16.p3"(*addrspace(.shared) const anyopaque) callconv(.c) u32;
extern fn @"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x2.trans.b16.p3"(*addrspace(.shared) const anyopaque) callconv(.c) Regs2;
extern fn @"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.trans.b16.p3"(*addrspace(.shared) const anyopaque) callconv(.c) Regs4;

pub const Count = enum {
    x1,
    x2,
    x4,
};

pub fn Result(comptime count: Count) type {
    return switch (count) {
        .x1 => [1]u32,
        .x2 => [2]u32,
        .x4 => [4]u32,
    };
}

pub inline fn load(
    comptime count: Count,
    comptime trans: bool,
    smem_ptr: *align(16) addrspace(.shared) const anyopaque,
) Result(count) {
    target.require(.sm, .gte, 75);
    if (trans) {
        switch (count) {
            .x1 => return .{@"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x1.trans.b16.p3"(smem_ptr)},
            .x2 => {
                const r = @"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x2.trans.b16.p3"(smem_ptr);
                return .{ r.r0, r.r1 };
            },
            .x4 => {
                const r = @"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.trans.b16.p3"(smem_ptr);
                return .{ r.r0, r.r1, r.r2, r.r3 };
            },
        }
    } else {
        switch (count) {
            .x1 => return .{@"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x1.b16.p3"(smem_ptr)},
            .x2 => {
                const r = @"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x2.b16.p3"(smem_ptr);
                return .{ r.r0, r.r1 };
            },
            .x4 => {
                const r = @"llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.b16.p3"(smem_ptr);
                return .{ r.r0, r.r1, r.r2, r.r3 };
            },
        }
    }
}
