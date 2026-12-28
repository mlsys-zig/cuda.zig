const std = @import("std");

const cuda = @import("cuda");
const SmemAllocator = cuda.cute.SmemAllocator;
const block = cuda.device.block;
const thread = cuda.device.thread;
const reduce = cuda.device.tile.reduce;

extern var dyn_smem: [0]u8 align(16) addrspace(.shared);

extern fn @"llvm.nvvm.ex2.approx.ftz.f"(f32) callconv(.c) f32;

const OnlineSoftmax = extern struct {
    max: f32,
    sum: f32,

    fn combine(a: OnlineSoftmax, b: OnlineSoftmax) OnlineSoftmax {
        const m = @max(a.max, b.max);
        const sa = a.sum * @"llvm.nvvm.ex2.approx.ftz.f"(a.max - m);
        const sb = b.sum * @"llvm.nvvm.ex2.approx.ftz.f"(b.max - m);
        return .{ .max = m, .sum = sa + sb };
    }
};

const BlockReduceParams = extern struct {
    in_f32: cuda.abi.GlobalConstPtr(f32),
    in_i32: cuda.abi.GlobalConstPtr(i32),
    out_reduce_f32: cuda.abi.GlobalPtr(f32),
    out_reduce_i32: cuda.abi.GlobalPtr(i32),
    out_softmax: cuda.abi.GlobalPtr(OnlineSoftmax),
};

fn ReduceSmemLayout(comptime block_threads: u32) type {
    return struct {
        const ReduceF32 = reduce.BlockReduce(f32, block_threads);
        const ReduceI32 = reduce.BlockReduce(i32, block_threads);
        const ReduceSoftmax = reduce.BlockReduce(OnlineSoftmax, block_threads);

        const layout = blk: {
            var smem = SmemAllocator{};
            const start = smem.mark();

            const reduce_f32 = smem.alloc(ReduceF32.TempStorage, 16);
            smem.rewind(start);

            const reduce_i32 = smem.alloc(ReduceI32.TempStorage, 16);
            smem.rewind(start);

            const reduce_softmax = smem.alloc(ReduceSoftmax.TempStorage, 16);

            break :blk .{
                .reduce_f32 = reduce_f32,
                .reduce_i32 = reduce_i32,
                .reduce_softmax = reduce_softmax,
                .total_bytes = smem.totalBytes(),
            };
        };
    };
}

fn makeBlockReduceKernel(comptime block_threads: u32) fn (BlockReduceParams) void {
    return struct {
        fn run(p: BlockReduceParams) void {
            const Smem = ReduceSmemLayout(block_threads);
            const base: [*]addrspace(.shared) u8 = &dyn_smem;

            const tid = thread.idX();
            const vf = p.in_f32.many()[tid];
            const vi = p.in_i32.many()[tid];

            const sum_f = Smem.ReduceF32.sum(vf, Smem.layout.reduce_f32.ptr(base));
            block.sync();
            const max_f = Smem.ReduceF32.max(vf, Smem.layout.reduce_f32.ptr(base));
            block.sync();
            const min_f = Smem.ReduceF32.min(vf, Smem.layout.reduce_f32.ptr(base));
            block.sync();

            const sum_i = Smem.ReduceI32.sum(vi, Smem.layout.reduce_i32.ptr(base));
            block.sync();
            const max_i = Smem.ReduceI32.max(vi, Smem.layout.reduce_i32.ptr(base));
            block.sync();
            const min_i = Smem.ReduceI32.min(vi, Smem.layout.reduce_i32.ptr(base));
            block.sync();

            const sm_state = OnlineSoftmax{ .max = vf, .sum = 1.0 };
            const sm_res = Smem.ReduceSoftmax.reduce(
                sm_state,
                OnlineSoftmax.combine,
                Smem.layout.reduce_softmax.ptr(base),
            );

            // Verify broadcast to every thread by writing from both tid == 0 and tid == last.
            if (tid == 0) {
                const rf = p.out_reduce_f32.many();
                rf[0] = sum_f;
                rf[1] = max_f;
                rf[2] = min_f;

                const ri = p.out_reduce_i32.many();
                ri[0] = sum_i;
                ri[1] = max_i;
                ri[2] = min_i;

                p.out_softmax.many()[0] = sm_res;
            }
            if (tid == block_threads - 1) {
                const rf = p.out_reduce_f32.many();
                rf[3] = sum_f;
                rf[4] = max_f;
                rf[5] = min_f;

                const ri = p.out_reduce_i32.many();
                ri[3] = sum_i;
                ri[4] = max_i;
                ri[5] = min_i;

                p.out_softmax.many()[1] = sm_res;
            }
        }
    }.run;
}

const BlockReduce32Kernel = cuda.abi.kernel.Spec("block_reduce_32", BlockReduceParams, .{});
const BlockReduce128Kernel = cuda.abi.kernel.Spec("block_reduce_128", BlockReduceParams, .{});
const BlockReduce256Kernel = cuda.abi.kernel.Spec("block_reduce_256", BlockReduceParams, .{});

comptime {
    cuda.device.target.exportKernel(BlockReduce32Kernel, makeBlockReduceKernel(32));
    cuda.device.target.exportKernel(BlockReduce128Kernel, makeBlockReduceKernel(128));
    cuda.device.target.exportKernel(BlockReduce256Kernel, makeBlockReduceKernel(256));
}

fn runBlockReduceTest(comptime block_threads: u32, comptime Spec: type) !void {
    const cubin align(64) = @embedFile("device.cubin");

    const drv = try cuda.host.Driver.init();
    var primary = try cuda.host.Context.init(drv, 0);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const mod = try cuda.host.Module.loadCubin(ctx, cubin);
    defer mod.unload(ctx);

    const kernel = try mod.getKernel(Spec);
    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    var h_f32: [block_threads]f32 = undefined;
    var h_i32: [block_threads]i32 = undefined;

    for (0..block_threads) |i| {
        const idx: i32 = @intCast(i);
        const centered: f32 = @as(f32, @floatFromInt(@mod(idx * 37 + 13, @as(i32, block_threads)))) /
            @as(f32, @floatFromInt(block_threads)) * 6.0 - 3.0;
        h_f32[i] = centered;
        h_i32[i] = @mod(idx * 29 + 7, 199) - 100;
    }

    const alloc = ctx.deviceAllocator();
    const d_in_f32 = try alloc.alloc(f32, block_threads);
    defer alloc.free(f32, d_in_f32);
    const d_in_i32 = try alloc.alloc(i32, block_threads);
    defer alloc.free(i32, d_in_i32);
    const d_rf = try alloc.alloc(f32, 6);
    defer alloc.free(f32, d_rf);
    const d_ri = try alloc.alloc(i32, 6);
    defer alloc.free(i32, d_ri);
    const d_sm = try alloc.alloc(OnlineSoftmax, 2);
    defer alloc.free(OnlineSoftmax, d_sm);

    try stream.copyHtoD(f32, d_in_f32, &h_f32);
    try stream.copyHtoD(i32, d_in_i32, &h_i32);

    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = block_threads },
        .shared_mem_bytes = ReduceSmemLayout(block_threads).layout.total_bytes,
    }, .{
        .in_f32 = d_in_f32.ptr.asConst(),
        .in_i32 = d_in_i32.ptr.asConst(),
        .out_reduce_f32 = d_rf.ptr,
        .out_reduce_i32 = d_ri.ptr,
        .out_softmax = d_sm.ptr,
    });

    var h_rf: [6]f32 = undefined;
    var h_ri: [6]i32 = undefined;
    var h_sm: [2]OnlineSoftmax = undefined;

    try stream.copyDtoH(f32, &h_rf, d_rf.asConst());
    try stream.copyDtoH(i32, &h_ri, d_ri.asConst());
    try stream.copyDtoH(OnlineSoftmax, &h_sm, d_sm.asConst());
    try stream.synchronize();

    var ref_sum_f: f64 = 0;
    var ref_max_f: f32 = -std.math.inf(f32);
    var ref_min_f: f32 = std.math.inf(f32);
    var ref_sum_i: i32 = 0;
    var ref_max_i: i32 = std.math.minInt(i32);
    var ref_min_i: i32 = std.math.maxInt(i32);

    for (0..block_threads) |i| {
        ref_sum_f += h_f32[i];
        ref_max_f = @max(ref_max_f, h_f32[i]);
        ref_min_f = @min(ref_min_f, h_f32[i]);
        ref_sum_i += h_i32[i];
        ref_max_i = @max(ref_max_i, h_i32[i]);
        ref_min_i = @min(ref_min_i, h_i32[i]);
    }

    var ref_sm_sum: f64 = 0;
    for (h_f32) |v| {
        ref_sm_sum += std.math.exp2(@as(f64, v) - @as(f64, ref_max_f));
    }

    for ([_]usize{ 0, 3 }) |off| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_sum_f)), h_rf[off + 0], 1e-3);
        try std.testing.expectEqual(ref_max_f, h_rf[off + 1]);
        try std.testing.expectEqual(ref_min_f, h_rf[off + 2]);

        try std.testing.expectEqual(ref_sum_i, h_ri[off + 0]);
        try std.testing.expectEqual(ref_max_i, h_ri[off + 1]);
        try std.testing.expectEqual(ref_min_i, h_ri[off + 2]);
    }

    for (h_sm) |got_sm| {
        try std.testing.expectEqual(ref_max_f, got_sm.max);
        try std.testing.expectApproxEqRel(@as(f32, @floatCast(ref_sm_sum)), got_sm.sum, 1e-4);
    }
}

test "tile.reduce BlockReduce across 1-warp (32), 4-warp (128), and 8-warp (256) blocks" {
    try runBlockReduceTest(32, BlockReduce32Kernel);
    try runBlockReduceTest(128, BlockReduce128Kernel);
    try runBlockReduceTest(256, BlockReduce256Kernel);
}
