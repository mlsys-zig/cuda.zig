const std = @import("std");

const cuda = @import("cuda");
const SmemAllocator = cuda.cute.SmemAllocator;
const block = cuda.device.block;
const thread = cuda.device.thread;
const scan = cuda.device.tile.scan;

extern var dyn_smem: [0]u8 align(16) addrspace(.shared);

const BlockScanParams = extern struct {
    in_f32: cuda.abi.GlobalConstPtr(f32),
    in_u32: cuda.abi.GlobalConstPtr(u32),
    out_scan_inc_u32: cuda.abi.GlobalPtr(u32),
    out_scan_exc_u32: cuda.abi.GlobalPtr(u32),
    out_scan_inc_f32: cuda.abi.GlobalPtr(f32),
    out_scan_exc_f32: cuda.abi.GlobalPtr(f32),
};

fn ScanSmemLayout(comptime block_threads: u32) type {
    return struct {
        const ScanU32 = scan.BlockScan(u32, block_threads);
        const ScanF32 = scan.BlockScan(f32, block_threads);

        const layout = blk: {
            var smem = SmemAllocator{};
            const start = smem.mark();

            const scan_u32 = smem.alloc(ScanU32.TempStorage, 16);
            smem.rewind(start);

            const scan_f32 = smem.alloc(ScanF32.TempStorage, 16);

            break :blk .{
                .scan_u32 = scan_u32,
                .scan_f32 = scan_f32,
                .total_bytes = smem.totalBytes(),
            };
        };
    };
}

fn makeBlockScanKernel(comptime block_threads: u32) fn (BlockScanParams) void {
    return struct {
        fn run(p: BlockScanParams) void {
            const Smem = ScanSmemLayout(block_threads);
            const base: [*]addrspace(.shared) u8 = &dyn_smem;

            const tid = thread.idX();
            const vf = p.in_f32.many()[tid];
            const vu = p.in_u32.many()[tid];

            const inc_u = Smem.ScanU32.inclusiveSum(vu, Smem.layout.scan_u32.ptr(base));
            block.sync();
            const exc_u = Smem.ScanU32.exclusiveSum(vu, Smem.layout.scan_u32.ptr(base));
            block.sync();

            const inc_f = Smem.ScanF32.inclusiveSum(vf, Smem.layout.scan_f32.ptr(base));
            block.sync();
            const exc_f = Smem.ScanF32.exclusiveSum(vf, Smem.layout.scan_f32.ptr(base));

            p.out_scan_inc_u32.many()[tid] = inc_u;
            p.out_scan_exc_u32.many()[tid] = exc_u;
            p.out_scan_inc_f32.many()[tid] = inc_f;
            p.out_scan_exc_f32.many()[tid] = exc_f;
        }
    }.run;
}

const BlockScan32Kernel = cuda.abi.kernel.Spec("block_scan_32", BlockScanParams, .{});
const BlockScan128Kernel = cuda.abi.kernel.Spec("block_scan_128", BlockScanParams, .{});
const BlockScan256Kernel = cuda.abi.kernel.Spec("block_scan_256", BlockScanParams, .{});

comptime {
    cuda.device.target.exportKernel(BlockScan32Kernel, makeBlockScanKernel(32));
    cuda.device.target.exportKernel(BlockScan128Kernel, makeBlockScanKernel(128));
    cuda.device.target.exportKernel(BlockScan256Kernel, makeBlockScanKernel(256));
}

fn runBlockScanTest(comptime block_threads: u32, comptime Spec: type) !void {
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

    const kernel = try mod.getKernel(ctx, Spec);
    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    var h_f32: [block_threads]f32 = undefined;
    var h_u32: [block_threads]u32 = undefined;

    for (0..block_threads) |i| {
        const idx: i32 = @intCast(i);
        const centered: f32 = @as(f32, @floatFromInt(@mod(idx * 37 + 13, @as(i32, block_threads)))) /
            @as(f32, @floatFromInt(block_threads)) * 6.0 - 3.0;
        h_f32[i] = centered;
        h_u32[i] = @intCast((i * 11 + 3) % 17 + 1);
    }

    const alloc = ctx.deviceAllocator();
    const d_in_f32 = try alloc.alloc(f32, block_threads);
    defer alloc.free(f32, d_in_f32);
    const d_in_u32 = try alloc.alloc(u32, block_threads);
    defer alloc.free(u32, d_in_u32);
    const d_inc_u = try alloc.alloc(u32, block_threads);
    defer alloc.free(u32, d_inc_u);
    const d_exc_u = try alloc.alloc(u32, block_threads);
    defer alloc.free(u32, d_exc_u);
    const d_inc_f = try alloc.alloc(f32, block_threads);
    defer alloc.free(f32, d_inc_f);
    const d_exc_f = try alloc.alloc(f32, block_threads);
    defer alloc.free(f32, d_exc_f);

    try stream.copyHtoD(f32, d_in_f32, &h_f32);
    try stream.copyHtoD(u32, d_in_u32, &h_u32);

    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = block_threads },
        .shared_mem_bytes = ScanSmemLayout(block_threads).layout.total_bytes,
    }, .{
        .in_f32 = d_in_f32.ptr.asConst(),
        .in_u32 = d_in_u32.ptr.asConst(),
        .out_scan_inc_u32 = d_inc_u.ptr,
        .out_scan_exc_u32 = d_exc_u.ptr,
        .out_scan_inc_f32 = d_inc_f.ptr,
        .out_scan_exc_f32 = d_exc_f.ptr,
    });

    var h_inc_u: [block_threads]u32 = undefined;
    var h_exc_u: [block_threads]u32 = undefined;
    var h_inc_f: [block_threads]f32 = undefined;
    var h_exc_f: [block_threads]f32 = undefined;

    try stream.copyDtoH(u32, &h_inc_u, d_inc_u.asConst());
    try stream.copyDtoH(u32, &h_exc_u, d_exc_u.asConst());
    try stream.copyDtoH(f32, &h_inc_f, d_inc_f.asConst());
    try stream.copyDtoH(f32, &h_exc_f, d_exc_f.asConst());
    try stream.synchronize();

    var run_u: u32 = 0;
    var run_f: f64 = 0;
    for (0..block_threads) |i| {
        try std.testing.expectEqual(run_u, h_exc_u[i]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(run_f)), h_exc_f[i], 1e-3);
        run_u += h_u32[i];
        run_f += h_f32[i];
        try std.testing.expectEqual(run_u, h_inc_u[i]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(run_f)), h_inc_f[i], 1e-3);
    }
}

test "tile.scan BlockScan across 1-warp (32), 4-warp (128), and 8-warp (256) blocks" {
    try runBlockScanTest(32, BlockScan32Kernel);
    try runBlockScanTest(128, BlockScan128Kernel);
    try runBlockScanTest(256, BlockScan256Kernel);
}
