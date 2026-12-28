const std = @import("std");

const target = @import("../target.zig");

extern fn @"llvm.nvvm.ex2.approx.ftz.f"(f32) callconv(.c) f32;
extern fn @"llvm.nvvm.lg2.approx.ftz.f"(f32) callconv(.c) f32;
extern fn @"llvm.nvvm.rcp.approx.ftz.f"(f32) callconv(.c) f32;
extern fn @"llvm.nvvm.rsqrt.approx.ftz.f"(f32) callconv(.c) f32;
extern fn @"llvm.nvvm.sqrt.approx.ftz.f"(f32) callconv(.c) f32;
extern fn @"llvm.nvvm.sin.approx.ftz.f"(f32) callconv(.c) f32;
extern fn @"llvm.nvvm.cos.approx.ftz.f"(f32) callconv(.c) f32;
extern fn @"llvm.nvvm.fmax.f"(f32, f32) callconv(.c) f32;
extern fn @"llvm.nvvm.fmin.f"(f32, f32) callconv(.c) f32;

/// Approximate base-2 exponential (`2^x`) with flush-to-zero subnormals.
pub inline fn exp2(x: f32) f32 {
    return @"llvm.nvvm.ex2.approx.ftz.f"(x);
}

/// Approximate natural exponential (`e^x`) with flush-to-zero subnormals.
pub inline fn exp(x: f32) f32 {
    return exp2(x * @as(f32, std.math.log2e));
}

/// Approximate base-2 logarithm (`log2(x)`) with flush-to-zero subnormals.
pub inline fn log2(x: f32) f32 {
    return @"llvm.nvvm.lg2.approx.ftz.f"(x);
}

/// Approximate natural logarithm (`ln(x)`) with flush-to-zero subnormals.
pub inline fn log(x: f32) f32 {
    return log2(x) * @as(f32, std.math.ln2);
}

/// Approximate reciprocal (`1 / x`) with flush-to-zero subnormals.
pub inline fn rcp(x: f32) f32 {
    return @"llvm.nvvm.rcp.approx.ftz.f"(x);
}

/// Approximate reciprocal square root (`1 / sqrt(x)`) with flush-to-zero subnormals.
pub inline fn rsqrt(x: f32) f32 {
    return @"llvm.nvvm.rsqrt.approx.ftz.f"(x);
}

/// Approximate square root (`sqrt(x)`) with flush-to-zero subnormals.
pub inline fn sqrt(x: f32) f32 {
    return @"llvm.nvvm.sqrt.approx.ftz.f"(x);
}

/// Approximate sine (`sin(x)`) with flush-to-zero subnormals.
pub inline fn sin(x: f32) f32 {
    return @"llvm.nvvm.sin.approx.ftz.f"(x);
}

/// Approximate cosine (`cos(x)`) with flush-to-zero subnormals.
pub inline fn cos(x: f32) f32 {
    return @"llvm.nvvm.cos.approx.ftz.f"(x);
}

/// Approximate hyperbolic tangent (`tanh(x)`, `sm_75+`).
pub inline fn tanh(x: f32) f32 {
    target.require(.sm, .gte, 75);
    var out: f32 = undefined;
    asm ("tanh.approx.f32 %[dst], %[src];"
        : [dst] "=f" (out),
        : [src] "f" (x),
    );
    return out;
}

/// Fused multiply-add (`a * b + c`).
pub inline fn fma(a: f32, b: f32, c: f32) f32 {
    return @mulAdd(f32, a, b, c);
}

/// IEEE 754 maximum (returns the non-NaN operand if one input is NaN).
pub inline fn max(a: f32, b: f32) f32 {
    return @"llvm.nvvm.fmax.f"(a, b);
}

/// IEEE 754 minimum (returns the non-NaN operand if one input is NaN).
pub inline fn min(a: f32, b: f32) f32 {
    return @"llvm.nvvm.fmin.f"(a, b);
}
