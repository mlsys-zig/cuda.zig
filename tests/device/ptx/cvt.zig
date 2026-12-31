const std = @import("std");

const cuda = @import("cuda");
const Bf16 = cuda.abi.dtype.Bf16;

const CvtBf16Params = extern struct {
    in: cuda.abi.GlobalConstPtr(f32),
    out_scalar: cuda.abi.GlobalPtr(Bf16),
    out_pair: cuda.abi.GlobalPtr(Bf16),
    n: u32,
};

const CvtBf16Kernel = cuda.abi.kernel.Spec("cvt_bf16", CvtBf16Params, .{});

fn cvtBf16(p: CvtBf16Params) void {
    const tid = cuda.device.thread.idX();
    const in = p.in.many();
    const out_s = p.out_scalar.many();
    const out_p = p.out_pair.many();

    if (tid < p.n) {
        out_s[tid] = cuda.device.ptx.cvt.f32ToBf16(in[tid]);
    }
    if (tid * 2 + 1 < p.n) {
        const pair = cuda.device.ptx.cvt.f32x2ToBf16x2(.{ in[tid * 2], in[tid * 2 + 1] });
        out_p[tid * 2] = pair[0];
        out_p[tid * 2 + 1] = pair[1];
    }
}

const Fp8CvtParams = extern struct {
    in: cuda.abi.GlobalConstPtr(f32),
    out_e4m3: cuda.abi.GlobalPtr(f16),
    out_e5m2: cuda.abi.GlobalPtr(f16),
};

const Fp8CvtKernel = cuda.abi.kernel.Spec("cvt_fp8_sm89", Fp8CvtParams, .{});

fn cvtFp8Sm89(p: Fp8CvtParams) void {
    const tid = cuda.device.thread.idX();
    const in = p.in.many();
    const pair = [2]f32{ in[tid * 2], in[tid * 2 + 1] };

    const e4 = cuda.device.ptx.cvt.f32x2ToFp8E4M3x2(pair);
    const e5 = cuda.device.ptx.cvt.f32x2ToFp8E5M2x2(pair);
    const f16_e4 = cuda.device.ptx.cvt.fp8E4M3x2ToF16x2(e4);
    const f16_e5 = cuda.device.ptx.cvt.fp8E5M2x2ToF16x2(e5);

    const out_e4 = p.out_e4m3.many();
    const out_e5 = p.out_e5m2.many();
    out_e4[tid * 2] = f16_e4[0];
    out_e4[tid * 2 + 1] = f16_e4[1];
    out_e5[tid * 2] = f16_e5[0];
    out_e5[tid * 2 + 1] = f16_e5[1];
}

comptime {
    cuda.device.target.exportKernel(CvtBf16Kernel, cvtBf16);
    cuda.device.target.exportKernelWhen(Fp8CvtKernel, cvtFp8Sm89, .sm, .gte, 89);
}

test "ptx.cvt f32ToBf16 and f32x2ToBf16x2 match software Bf16.fromF32" {
    const cubin align(64) = @embedFile("device.cubin");

    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const mod = try cuda.host.Module.loadCubin(ctx, cubin);
    defer mod.unload(ctx);

    const kernel = try mod.getKernel(ctx, CvtBf16Kernel);
    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    const inputs = [_]f32{
        0.0,
        -0.0,
        1.0,
        -2.5,
        @bitCast(@as(u32, 0x3F80_8000)), // RNE tie-to-even -> 0x3F80
        @bitCast(@as(u32, 0x3F81_8000)), // RNE tie-to-even -> 0x3F82
        3.14159265,
        -1e-30,
        1e30,
        std.math.floatMax(f32),
        std.math.inf(f32),
        -std.math.inf(f32),
    };

    const alloc = ctx.deviceAllocator();
    const d_in = try alloc.alloc(f32, inputs.len);
    defer alloc.free(f32, d_in);
    const d_scalar = try alloc.alloc(Bf16, inputs.len);
    defer alloc.free(Bf16, d_scalar);
    const d_pair = try alloc.alloc(Bf16, inputs.len);
    defer alloc.free(Bf16, d_pair);

    try stream.copyHtoD(f32, d_in, &inputs);
    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = inputs.len },
    }, .{
        .in = d_in.ptr.asConst(),
        .out_scalar = d_scalar.ptr,
        .out_pair = d_pair.ptr,
        .n = inputs.len,
    });

    var h_scalar: [inputs.len]Bf16 = undefined;
    var h_pair: [inputs.len]Bf16 = undefined;
    try stream.copyDtoH(Bf16, &h_scalar, d_scalar.asConst());
    try stream.copyDtoH(Bf16, &h_pair, d_pair.asConst());
    try stream.synchronize();

    for (inputs, 0..) |x, i| {
        const expected = Bf16.fromF32(x);
        try std.testing.expectEqual(expected.bits, h_scalar[i].bits);
        try std.testing.expectEqual(expected.bits, h_pair[i].bits);
    }
}
