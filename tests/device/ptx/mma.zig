const std = @import("std");

const cuda = @import("cuda");

const smem_bytes: u32 = 65536;

const Gemm16Params = extern struct {
    a: cuda.abi.GlobalConstPtr(f16),
    b: cuda.abi.GlobalConstPtr(f16),
    c: cuda.abi.GlobalPtr(f32),
    smem_b_offset: u32,
};

const Gemm16Kernel = cuda.abi.kernel.Spec("gemm_16x16x16", Gemm16Params, .{
    .max_dynamic_smem_bytes = smem_bytes,
});

extern var dyn_smem: [0]u8 align(16) addrspace(.shared);

const TileLayout = cuda.cute.StaticRowMajor(.{ 16, 16 });
const TileSwizzle = cuda.cute.Swizzle(1, 3, 3);

fn gemm16x16x16(p: Gemm16Params) void {
    const dev = cuda.device;
    const ptx = cuda.device.ptx;
    const cute = cuda.cute;

    const lane = dev.warp.laneId();
    const smem_base: [*]addrspace(.shared) u8 = @ptrCast(&dyn_smem);

    const gA = cute.makeTensor(p.a.many(), TileLayout{});
    const gB = cute.makeTensor(p.b.many(), TileLayout{});
    const gC = cute.makeTensor(p.c.many(), TileLayout{});

    const sA_ptr = dev.block.sharedPtr(f16, smem_base, 0);
    const sB_ptr = dev.block.sharedPtr(f16, smem_base, p.smem_b_offset);
    const smem_layout = cute.makeComposedLayout(TileSwizzle, cute.Int(0){}, TileLayout{});
    const sA = cute.makeTensor(sA_ptr, smem_layout);
    const sB = cute.makeTensor(sB_ptr, smem_layout);

    const cp_row = lane >> 1;
    const cp_col = (lane & 1) * 8;
    ptx.cp_async.copy16(.cache_global, .none, @ptrCast(@alignCast(sA.ptrAt(.{ cp_row, cp_col }))), @ptrCast(@alignCast(gA.ptrAt(.{ cp_row, cp_col }))));
    ptx.cp_async.copy16(.cache_global, .none, @ptrCast(@alignCast(sB.ptrAt(.{ cp_row, cp_col }))), @ptrCast(@alignCast(gB.ptrAt(.{ cp_row, cp_col }))));
    ptx.cp_async.commitGroup();
    ptx.cp_async.waitAll();
    dev.block.sync();

    const ld_row = lane & 15;
    const ld_col = (lane >> 4) * 8;
    const a_frag = ptx.ldmatrix.load(.x4, false, @ptrCast(@alignCast(sA.ptrAt(.{ ld_row, ld_col }))));
    const b_frag = ptx.ldmatrix.load(.x4, true, @ptrCast(@alignCast(sB.ptrAt(.{ ld_row, ld_col }))));

    var acc: [2]@Vector(4, f32) = @splat(@splat(0));
    inline for (0..2) |n_tile| {
        acc[n_tile] = ptx.mma.m16n8k16(
            .f16,
            .f16,
            a_frag,
            .{ b_frag[n_tile * 2], b_frag[n_tile * 2 + 1] },
            acc[n_tile],
        );
    }

    const group_id = lane >> 2;
    const tid_in_group = lane & 3;
    inline for (0..2) |n_tile| {
        const col_base: u32 = @as(u32, n_tile) * 8 + tid_in_group * 2;
        gC.store(.{ group_id, col_base + 0 }, acc[n_tile][0]);
        gC.store(.{ group_id, col_base + 1 }, acc[n_tile][1]);
        gC.store(.{ group_id + 8, col_base + 0 }, acc[n_tile][2]);
        gC.store(.{ group_id + 8, col_base + 1 }, acc[n_tile][3]);
    }
}

comptime {
    cuda.device.target.exportKernel(Gemm16Kernel, gemm16x16x16);
}

test "ptx.mma f16 16x16x16 with cp_async and ldmatrix matches f32 reference" {
    const cubin align(64) = @embedFile("device.cubin");

    const drv = try cuda.host.Driver.init();
    var primary = try cuda.host.Context.init(drv, 0);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const mod = try cuda.host.Module.loadCubin(ctx, cubin);
    defer mod.unload(ctx);

    const kernel = try mod.getKernel(Gemm16Kernel);
    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    var h_a: [256]f16 = undefined;
    var h_b: [256]f16 = undefined;
    var h_c: [256]f32 = @splat(0);

    for (0..16) |r| {
        for (0..16) |c| {
            const av: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 7 + c * 3) % 11)) - 5)) * 0.25;
            const bv: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 5 + c * 9) % 13)) - 6)) * 0.25;
            h_a[r * 16 + c] = @floatCast(av);
            h_b[r * 16 + c] = @floatCast(bv);
        }
    }

    const alloc = ctx.deviceAllocator();
    const d_a = try alloc.alloc(f16, 256);
    defer alloc.free(f16, d_a);
    const d_b = try alloc.alloc(f16, 256);
    defer alloc.free(f16, d_b);
    const d_c = try alloc.alloc(f32, 256);
    defer alloc.free(f32, d_c);

    try stream.copyHtoD(f16, d_a, &h_a);
    try stream.copyHtoD(f16, d_b, &h_b);

    const ev_start = try cuda.host.Event.init(ctx, true, false);
    defer ev_start.deinit(ctx);
    const ev_end = try cuda.host.Event.init(ctx, true, false);
    defer ev_end.deinit(ctx);

    try ev_start.record(stream);
    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = 32 },
        .shared_mem_bytes = smem_bytes,
    }, .{
        .a = d_a.constPtr(),
        .b = d_b.constPtr(),
        .c = d_c.ptr,
        .smem_b_offset = 56 * 1024,
    });
    try ev_end.record(stream);
    try stream.copyDtoH(f32, &h_c, d_c.asConst());
    try stream.synchronize();

    const elapsed_ms = try cuda.host.Event.elapsedMs(ev_start, ev_end);
    try std.testing.expect(elapsed_ms >= 0.0);

    for (0..16) |i| {
        for (0..16) |j| {
            var ref: f32 = 0.0;
            for (0..16) |k| {
                ref += @as(f32, @floatCast(h_a[i * 16 + k])) * @as(f32, @floatCast(h_b[k * 16 + j]));
            }
            try std.testing.expect(@abs(h_c[i * 16 + j] - ref) < 1e-3);
        }
    }
}
