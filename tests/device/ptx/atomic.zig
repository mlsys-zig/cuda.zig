const std = @import("std");

const cuda = @import("cuda");
const atomic = cuda.device.ptx.atomic;

const AtomicContentionParams = extern struct {
    out_gpu_f32: cuda.abi.GlobalPtr(f32),
    out_red_f32: cuda.abi.GlobalPtr(f32),
    out_sys_f32: cuda.abi.GlobalPtr(f32),
    out_gpu_u32: cuda.abi.GlobalPtr(u32),
    out_prev_sum_u64: cuda.abi.GlobalPtr(u64),
    out_cta_blocks: cuda.abi.GlobalPtr(f32),
    in_ro_u32: cuda.abi.GlobalConstPtr(u32),
    in_ro_v4: cuda.abi.GlobalConstPtr(@Vector(4, u32)),
    out_ldg: cuda.abi.GlobalPtr(u32),
};

const AtomicContentionKernel = cuda.abi.kernel.Spec("atomic_contention_test", AtomicContentionParams, .{});

var cta_accum: f32 addrspace(.shared) = undefined;

fn atomicContentionKernel(p: AtomicContentionParams) void {
    const tid = cuda.device.thread.idX();
    const bid = cuda.device.block.idX();

    if (tid == 0) {
        cta_accum = 0.0;
    }
    cuda.device.block.sync();

    // Every thread contributes 0.5f to global GPU atomic, fire-and-forget redAdd,
    // system-scoped atomic, u32 atomic, and per-CTA shared-memory atomic.
    _ = atomic.add(.gpu, f32, p.out_gpu_f32.one(), 0.5);
    atomic.redAdd(f32, p.out_red_f32.one(), 0.5);
    _ = atomic.add(.sys, f32, p.out_sys_f32.one(), 0.5);
    const prev_u32 = atomic.add(.gpu, u32, p.out_gpu_u32.one(), 1);
    _ = atomic.add(.gpu, u64, p.out_prev_sum_u64.one(), @as(u64, prev_u32));
    _ = atomic.addShared(f32, &cta_accum, 0.5);

    atomic.fenceCta();
    cuda.device.block.sync();

    if (tid == 0) {
        p.out_cta_blocks.many()[bid] = cta_accum;
        atomic.fenceGpu();
        atomic.fenceSys();
    }

    if (bid == 0 and tid == 0) {
        const s = atomic.ldg(u32, p.in_ro_u32.one());
        const v4 = atomic.ldg(@Vector(4, u32), p.in_ro_v4.one());
        const out = p.out_ldg.many();
        out[0] = s;
        out[1] = v4[0];
        out[2] = v4[1];
        out[3] = v4[2];
        out[4] = v4[3];
    }
}

comptime {
    cuda.device.target.exportKernel(AtomicContentionKernel, atomicContentionKernel);
}

test "ptx.atomic add, redAdd, fences, and ldg under multi-block contention" {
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

    const kernel = try mod.getKernel(ctx, AtomicContentionKernel);
    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    const grid_blocks: u32 = 32;
    const block_threads: u32 = 128;
    const total_threads: u32 = grid_blocks * block_threads;
    const expected_f32: f32 = @as(f32, @floatFromInt(total_threads)) * 0.5;
    const expected_cta: f32 = @as(f32, @floatFromInt(block_threads)) * 0.5;

    const alloc = ctx.deviceAllocator();
    const d_gpu_f32 = try alloc.alloc(f32, 1);
    defer alloc.free(f32, d_gpu_f32);
    const d_red_f32 = try alloc.alloc(f32, 1);
    defer alloc.free(f32, d_red_f32);
    const d_sys_f32 = try alloc.alloc(f32, 1);
    defer alloc.free(f32, d_sys_f32);
    const d_gpu_u32 = try alloc.alloc(u32, 1);
    defer alloc.free(u32, d_gpu_u32);
    const d_prev_sum_u64 = try alloc.alloc(u64, 1);
    defer alloc.free(u64, d_prev_sum_u64);
    const d_cta_blocks = try alloc.alloc(f32, grid_blocks);
    defer alloc.free(f32, d_cta_blocks);
    const d_ro_u32 = try alloc.alloc(u32, 1);
    defer alloc.free(u32, d_ro_u32);
    const d_ro_v4 = try alloc.alloc(@Vector(4, u32), 1);
    defer alloc.free(@Vector(4, u32), d_ro_v4);
    const d_ldg = try alloc.alloc(u32, 5);
    defer alloc.free(u32, d_ldg);

    const zero_f32 = [_]f32{0.0};
    const zero_u32 = [_]u32{0};
    const zero_u64 = [_]u64{0};
    const ro_u32 = [_]u32{0xDEAD_BEEF};
    const ro_v4 = [_]@Vector(4, u32){.{ 0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888 }};

    try stream.copyHtoD(f32, d_gpu_f32, &zero_f32);
    try stream.copyHtoD(f32, d_red_f32, &zero_f32);
    try stream.copyHtoD(f32, d_sys_f32, &zero_f32);
    try stream.copyHtoD(u32, d_gpu_u32, &zero_u32);
    try stream.copyHtoD(u64, d_prev_sum_u64, &zero_u64);
    try stream.copyHtoD(u32, d_ro_u32, &ro_u32);
    try stream.copyHtoD(@Vector(4, u32), d_ro_v4, &ro_v4);

    try kernel.launch(stream, .{
        .grid = .{ .x = grid_blocks },
        .block = .{ .x = block_threads },
    }, .{
        .out_gpu_f32 = d_gpu_f32.ptr,
        .out_red_f32 = d_red_f32.ptr,
        .out_sys_f32 = d_sys_f32.ptr,
        .out_gpu_u32 = d_gpu_u32.ptr,
        .out_prev_sum_u64 = d_prev_sum_u64.ptr,
        .out_cta_blocks = d_cta_blocks.ptr,
        .in_ro_u32 = d_ro_u32.ptr.asConst(),
        .in_ro_v4 = d_ro_v4.ptr.asConst(),
        .out_ldg = d_ldg.ptr,
    });

    var h_gpu_f32: [1]f32 = undefined;
    var h_red_f32: [1]f32 = undefined;
    var h_sys_f32: [1]f32 = undefined;
    var h_gpu_u32: [1]u32 = undefined;
    var h_prev_sum_u64: [1]u64 = undefined;
    var h_cta_blocks: [grid_blocks]f32 = undefined;
    var h_ldg: [5]u32 = undefined;

    try stream.copyDtoH(f32, &h_gpu_f32, d_gpu_f32.asConst());
    try stream.copyDtoH(f32, &h_red_f32, d_red_f32.asConst());
    try stream.copyDtoH(f32, &h_sys_f32, d_sys_f32.asConst());
    try stream.copyDtoH(u32, &h_gpu_u32, d_gpu_u32.asConst());
    try stream.copyDtoH(u64, &h_prev_sum_u64, d_prev_sum_u64.asConst());
    try stream.copyDtoH(f32, &h_cta_blocks, d_cta_blocks.asConst());
    try stream.copyDtoH(u32, &h_ldg, d_ldg.asConst());
    try stream.synchronize();

    try std.testing.expectEqual(expected_f32, h_gpu_f32[0]);
    try std.testing.expectEqual(expected_f32, h_red_f32[0]);
    try std.testing.expectEqual(expected_f32, h_sys_f32[0]);
    try std.testing.expectEqual(total_threads, h_gpu_u32[0]);
    const expected_prev_sum: u64 = @as(u64, total_threads) * @as(u64, total_threads - 1) / 2;
    try std.testing.expectEqual(expected_prev_sum, h_prev_sum_u64[0]);
    for (h_cta_blocks) |v| {
        try std.testing.expectEqual(expected_cta, v);
    }
    try std.testing.expectEqual(@as(u32, 0xDEAD_BEEF), h_ldg[0]);
    try std.testing.expectEqual(@as(u32, 0x1111_2222), h_ldg[1]);
    try std.testing.expectEqual(@as(u32, 0x3333_4444), h_ldg[2]);
    try std.testing.expectEqual(@as(u32, 0x5555_6666), h_ldg[3]);
    try std.testing.expectEqual(@as(u32, 0x7777_8888), h_ldg[4]);
}
