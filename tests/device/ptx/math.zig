const std = @import("std");

const cuda = @import("cuda");
const math = cuda.device.ptx.math;

const InSlot = enum(u32) { logits = 0, pos = 1, angles = 2, act = 3, b = 4, c = 5 };
const OutSlot = enum(u32) {
    exp2 = 0,
    exp = 1,
    log2 = 2,
    log = 3,
    rcp = 4,
    rsqrt = 5,
    sqrt = 6,
    sin = 7,
    cos = 8,
    tanh = 9,
    fma = 10,
    max = 11,
    min = 12,
};

const num_in = @typeInfo(InSlot).@"enum".field_names.len;
const num_out = @typeInfo(OutSlot).@"enum".field_names.len;

const MathParams = extern struct {
    in: cuda.abi.GlobalConstPtr(f32),
    out: cuda.abi.GlobalPtr(f32),
    n: u32,
};

const MathKernel = cuda.abi.kernel.Spec("ptx_math_test", MathParams, .{});

fn mathKernel(p: MathParams) void {
    const tid = cuda.device.thread.idX();
    if (tid >= p.n) return;

    const in = p.in.many();
    const out = p.out.many();
    const n = p.n;

    const x_logit = in[@backingInt(InSlot.logits) * n + tid];
    const x_pos = in[@backingInt(InSlot.pos) * n + tid];
    const x_angle = in[@backingInt(InSlot.angles) * n + tid];
    const x_act = in[@backingInt(InSlot.act) * n + tid];
    const b = in[@backingInt(InSlot.b) * n + tid];
    const c = in[@backingInt(InSlot.c) * n + tid];

    out[@backingInt(OutSlot.exp2) * n + tid] = math.exp2(x_logit);
    out[@backingInt(OutSlot.exp) * n + tid] = math.exp(x_logit);
    out[@backingInt(OutSlot.log2) * n + tid] = math.log2(x_pos);
    out[@backingInt(OutSlot.log) * n + tid] = math.log(x_pos);
    out[@backingInt(OutSlot.rcp) * n + tid] = math.rcp(x_pos);
    out[@backingInt(OutSlot.rsqrt) * n + tid] = math.rsqrt(x_pos);
    out[@backingInt(OutSlot.sqrt) * n + tid] = math.sqrt(x_pos);
    out[@backingInt(OutSlot.sin) * n + tid] = math.sin(x_angle);
    out[@backingInt(OutSlot.cos) * n + tid] = math.cos(x_angle);
    out[@backingInt(OutSlot.tanh) * n + tid] = math.tanh(x_act);
    out[@backingInt(OutSlot.fma) * n + tid] = math.fma(x_act, b, c);
    out[@backingInt(OutSlot.max) * n + tid] = math.max(x_act, b);
    out[@backingInt(OutSlot.min) * n + tid] = math.min(x_act, b);
}

comptime {
    cuda.device.target.exportKernel(MathKernel, mathKernel);
}

test "ptx.math SFU primitives match std.math across LLM value ranges" {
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

    const kernel = try mod.getKernel(ctx, MathKernel);
    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    const n: usize = 64;
    var h_in: [num_in * n]f32 = undefined;
    const logits = h_in[@backingInt(InSlot.logits) * n ..][0..n];
    const pos = h_in[@backingInt(InSlot.pos) * n ..][0..n];
    const angles = h_in[@backingInt(InSlot.angles) * n ..][0..n];
    const act = h_in[@backingInt(InSlot.act) * n ..][0..n];
    const bs = h_in[@backingInt(InSlot.b) * n ..][0..n];
    const cs = h_in[@backingInt(InSlot.c) * n ..][0..n];

    for (0..n) |i| {
        const t: f32 = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n - 1));
        logits[i] = -80.0 * (1.0 - t);
        pos[i] = std.math.pow(f32, 10.0, -6.0 + 10.0 * t);
        angles[i] = -1e4 + 2e4 * t;
        act[i] = -10.0 + 20.0 * t;
        bs[i] = 3.5 - 7.0 * t;
        cs[i] = -1.25 + 2.5 * t;
    }
    act[n - 2] = std.math.nan(f32);
    bs[n - 2] = 2.25;
    act[n - 1] = -3.75;
    bs[n - 1] = std.math.nan(f32);

    const alloc = ctx.deviceAllocator();
    const d_in = try alloc.alloc(f32, h_in.len);
    defer alloc.free(f32, d_in);
    const d_out = try alloc.alloc(f32, num_out * n);
    defer alloc.free(f32, d_out);

    try stream.copyHtoD(f32, d_in, &h_in);
    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = n },
    }, .{
        .in = d_in.ptr.asConst(),
        .out = d_out.ptr,
        .n = n,
    });

    var h_out: [num_out * n]f32 = undefined;
    try stream.copyDtoH(f32, &h_out, d_out.asConst());
    try stream.synchronize();

    const out_exp2 = h_out[@backingInt(OutSlot.exp2) * n ..][0..n];
    const out_exp = h_out[@backingInt(OutSlot.exp) * n ..][0..n];
    const out_log2 = h_out[@backingInt(OutSlot.log2) * n ..][0..n];
    const out_log = h_out[@backingInt(OutSlot.log) * n ..][0..n];
    const out_rcp = h_out[@backingInt(OutSlot.rcp) * n ..][0..n];
    const out_rsqrt = h_out[@backingInt(OutSlot.rsqrt) * n ..][0..n];
    const out_sqrt = h_out[@backingInt(OutSlot.sqrt) * n ..][0..n];
    const out_sin = h_out[@backingInt(OutSlot.sin) * n ..][0..n];
    const out_cos = h_out[@backingInt(OutSlot.cos) * n ..][0..n];
    const out_tanh = h_out[@backingInt(OutSlot.tanh) * n ..][0..n];
    const out_fma = h_out[@backingInt(OutSlot.fma) * n ..][0..n];
    const out_max = h_out[@backingInt(OutSlot.max) * n ..][0..n];
    const out_min = h_out[@backingInt(OutSlot.min) * n ..][0..n];

    for (0..n) |i| {
        try std.testing.expectApproxEqRel(std.math.exp2(logits[i]), out_exp2[i], 1e-5);
        try std.testing.expectApproxEqRel(@exp(logits[i]), out_exp[i], 1e-4);

        try std.testing.expectApproxEqAbs(std.math.log2(pos[i]), out_log2[i], 1e-4);
        try std.testing.expectApproxEqAbs(@log(pos[i]), out_log[i], 1e-4);

        try std.testing.expectApproxEqRel(1.0 / pos[i], out_rcp[i], 1e-5);
        try std.testing.expectApproxEqRel(1.0 / @sqrt(pos[i]), out_rsqrt[i], 1e-5);
        try std.testing.expectApproxEqRel(@sqrt(pos[i]), out_sqrt[i], 1e-5);

        const ref_sin: f32 = @floatCast(@sin(@as(f64, angles[i])));
        const ref_cos: f32 = @floatCast(@cos(@as(f64, angles[i])));
        try std.testing.expectApproxEqAbs(ref_sin, out_sin[i], 2e-3);
        try std.testing.expectApproxEqAbs(ref_cos, out_cos[i], 2e-3);

        if (i < n - 2) {
            try std.testing.expectApproxEqAbs(std.math.tanh(act[i]), out_tanh[i], 1e-4);
            try std.testing.expectApproxEqAbs(@mulAdd(f32, act[i], bs[i], cs[i]), out_fma[i], 1e-5);
            try std.testing.expectEqual(@max(act[i], bs[i]), out_max[i]);
            try std.testing.expectEqual(@min(act[i], bs[i]), out_min[i]);
        }
    }

    try std.testing.expectEqual(@as(f32, 2.25), out_max[n - 2]);
    try std.testing.expectEqual(@as(f32, 2.25), out_min[n - 2]);
    try std.testing.expectEqual(@as(f32, -3.75), out_max[n - 1]);
    try std.testing.expectEqual(@as(f32, -3.75), out_min[n - 1]);
}
