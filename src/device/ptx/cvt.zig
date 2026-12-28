const abi = @import("abi");
const Bf16 = abi.dtype.Bf16;
const Fp8E4M3 = abi.dtype.Fp8E4M3;
const Fp8E5M2 = abi.dtype.Fp8E5M2;

const target = @import("../target.zig");

extern fn @"llvm.nvvm.ff.to.e4m3x2.rn"(f32, f32) callconv(.c) u16;
extern fn @"llvm.nvvm.ff.to.e5m2x2.rn"(f32, f32) callconv(.c) u16;
extern fn @"llvm.nvvm.e4m3x2.to.f16x2.rn"(u16) callconv(.c) @Vector(2, f16);
extern fn @"llvm.nvvm.e5m2x2.to.f16x2.rn"(u16) callconv(.c) @Vector(2, f16);

pub inline fn f32ToBf16(x: f32) Bf16 {
    target.require(.sm, .gte, 80);
    var out: u16 = undefined;
    asm ("cvt.rn.bf16.f32 %[dst], %[src];"
        : [dst] "=h" (out),
        : [src] "f" (x),
    );
    return .{ .bits = out };
}

pub inline fn f32x2ToBf16x2(x: [2]f32) [2]Bf16 {
    target.require(.sm, .gte, 80);
    var out: u32 = undefined;
    // PTX `cvt.rn.bf16x2.f32 d, a, b` packs `a` into the upper 16 bits and `b` into the lower 16 bits.
    asm ("cvt.rn.bf16x2.f32 %[dst], %[hi], %[lo];"
        : [dst] "=r" (out),
        : [hi] "f" (x[1]),
          [lo] "f" (x[0]),
    );
    return .{
        .{ .bits = @truncate(out) },
        .{ .bits = @truncate(out >> 16) },
    };
}

pub inline fn f32x2ToFp8E4M3x2(x: [2]f32) [2]Fp8E4M3 {
    target.require(.sm, .gte, 89);
    const raw = @"llvm.nvvm.ff.to.e4m3x2.rn"(x[1], x[0]);
    return .{
        .{ .bits = @truncate(raw) },
        .{ .bits = @truncate(raw >> 8) },
    };
}

pub inline fn f32x2ToFp8E5M2x2(x: [2]f32) [2]Fp8E5M2 {
    target.require(.sm, .gte, 89);
    const raw = @"llvm.nvvm.ff.to.e5m2x2.rn"(x[1], x[0]);
    return .{
        .{ .bits = @truncate(raw) },
        .{ .bits = @truncate(raw >> 8) },
    };
}

pub inline fn fp8E4M3x2ToF16x2(x: [2]Fp8E4M3) @Vector(2, f16) {
    target.require(.sm, .gte, 89);
    const raw: u16 = @as(u16, x[0].bits) | (@as(u16, x[1].bits) << 8);
    return @"llvm.nvvm.e4m3x2.to.f16x2.rn"(raw);
}

pub inline fn fp8E5M2x2ToF16x2(x: [2]Fp8E5M2) @Vector(2, f16) {
    target.require(.sm, .gte, 89);
    const raw: u16 = @as(u16, x[0].bits) | (@as(u16, x[1].bits) << 8);
    return @"llvm.nvvm.e5m2x2.to.f16x2.rn"(raw);
}
