const std = @import("std");

const cuda = @import("cuda");
const Bf16 = cuda.abi.dtype.Bf16;
const warp = cuda.device.warp;

const WarpOpsParams = extern struct {
    in_u32: cuda.abi.GlobalConstPtr(u32),
    in_f32: cuda.abi.GlobalConstPtr(f32),
    in_u64: cuda.abi.GlobalConstPtr(u64),
    in_bf16: cuda.abi.GlobalConstPtr(Bf16),
    out_shfl_idx: cuda.abi.GlobalPtr(u32),
    out_shfl_up: cuda.abi.GlobalPtr(f32),
    out_shfl_down: cuda.abi.GlobalPtr(u64),
    out_shfl_xor_bf16: cuda.abi.GlobalPtr(Bf16),
    out_votes: cuda.abi.GlobalPtr(u32),
    out_redux: cuda.abi.GlobalPtr(i32),
};

const WarpOpsKernel = cuda.abi.kernel.Spec("warp_ops_test", WarpOpsParams, .{});

fn warpOpsKernel(p: WarpOpsParams) void {
    const lane = warp.laneId();
    const mask = warp.activeMask();

    const v_u32 = p.in_u32.many()[lane];
    const v_f32 = p.in_f32.many()[lane];
    const v_u64 = p.in_u64.many()[lane];
    const v_bf16 = p.in_bf16.many()[lane];

    p.out_shfl_idx.many()[lane] = warp.shflIdx(u32, mask, v_u32, 31 - lane);
    p.out_shfl_up.many()[lane] = warp.shflUp(f32, mask, v_f32, 3);
    p.out_shfl_down.many()[lane] = warp.shflDown(u64, mask, v_u64, 2);
    p.out_shfl_xor_bf16.many()[lane] = warp.shflXor(Bf16, mask, v_bf16, 1);

    const all_ge0 = warp.voteAll(mask, lane < 32);
    const all_even = warp.voteAll(mask, (lane & 1) == 0);
    const any_gt30 = warp.voteAny(mask, lane > 30);
    const any_gt31 = warp.voteAny(mask, lane > 31);
    const even_ballot = warp.ballot(mask, (lane & 1) == 0);

    const signed_val: i32 = @as(i32, @intCast(lane)) - 10;
    const sum_i32 = warp.reduxAdd(i32, mask, signed_val);
    const min_i32 = warp.reduxMin(i32, mask, signed_val);
    const max_i32 = warp.reduxMax(i32, mask, signed_val);
    const sum_u32 = warp.reduxAdd(u32, mask, v_u32);
    const min_u32 = warp.reduxMin(u32, mask, v_u32);
    const max_u32 = warp.reduxMax(u32, mask, v_u32);

    if (lane == 0) {
        const votes = p.out_votes.many();
        votes[0] = mask;
        votes[1] = @intFromBool(all_ge0);
        votes[2] = @intFromBool(all_even);
        votes[3] = @intFromBool(any_gt30);
        votes[4] = @intFromBool(any_gt31);
        votes[5] = even_ballot;
        votes[6] = sum_u32;
        votes[7] = min_u32;
        votes[8] = max_u32;

        const redux = p.out_redux.many();
        redux[0] = sum_i32;
        redux[1] = min_i32;
        redux[2] = max_i32;
    }
}

comptime {
    cuda.device.target.exportKernel(WarpOpsKernel, warpOpsKernel);
}

test "warp vote, shuffle, and redux intrinsics on GPU" {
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

    const kernel = try mod.getKernel(ctx, WarpOpsKernel);
    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    var h_in_u32: [32]u32 = undefined;
    var h_in_f32: [32]f32 = undefined;
    var h_in_u64: [32]u64 = undefined;
    var h_in_bf16: [32]Bf16 = undefined;
    for (0..32) |i| {
        h_in_u32[i] = @intCast(100 + i * 3);
        h_in_f32[i] = @as(f32, @floatFromInt(i)) * 0.5 - 4.0;
        h_in_u64[i] = (@as(u64, 0xCAFE_0000 + i) << 32) | @as(u64, 0x1234_0000 + i);
        h_in_bf16[i] = Bf16.fromF32(@as(f32, @floatFromInt(i)) - 15.5);
    }

    const alloc = ctx.deviceAllocator();
    const d_in_u32 = try alloc.alloc(u32, 32);
    defer alloc.free(u32, d_in_u32);
    const d_in_f32 = try alloc.alloc(f32, 32);
    defer alloc.free(f32, d_in_f32);
    const d_in_u64 = try alloc.alloc(u64, 32);
    defer alloc.free(u64, d_in_u64);
    const d_in_bf16 = try alloc.alloc(Bf16, 32);
    defer alloc.free(Bf16, d_in_bf16);

    const d_out_idx = try alloc.alloc(u32, 32);
    defer alloc.free(u32, d_out_idx);
    const d_out_up = try alloc.alloc(f32, 32);
    defer alloc.free(f32, d_out_up);
    const d_out_down = try alloc.alloc(u64, 32);
    defer alloc.free(u64, d_out_down);
    const d_out_xor = try alloc.alloc(Bf16, 32);
    defer alloc.free(Bf16, d_out_xor);
    const d_votes = try alloc.alloc(u32, 9);
    defer alloc.free(u32, d_votes);
    const d_redux = try alloc.alloc(i32, 3);
    defer alloc.free(i32, d_redux);

    try stream.copyHtoD(u32, d_in_u32, &h_in_u32);
    try stream.copyHtoD(f32, d_in_f32, &h_in_f32);
    try stream.copyHtoD(u64, d_in_u64, &h_in_u64);
    try stream.copyHtoD(Bf16, d_in_bf16, &h_in_bf16);

    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = 32 },
    }, .{
        .in_u32 = d_in_u32.ptr.asConst(),
        .in_f32 = d_in_f32.ptr.asConst(),
        .in_u64 = d_in_u64.ptr.asConst(),
        .in_bf16 = d_in_bf16.ptr.asConst(),
        .out_shfl_idx = d_out_idx.ptr,
        .out_shfl_up = d_out_up.ptr,
        .out_shfl_down = d_out_down.ptr,
        .out_shfl_xor_bf16 = d_out_xor.ptr,
        .out_votes = d_votes.ptr,
        .out_redux = d_redux.ptr,
    });

    var h_out_idx: [32]u32 = undefined;
    var h_out_up: [32]f32 = undefined;
    var h_out_down: [32]u64 = undefined;
    var h_out_xor: [32]Bf16 = undefined;
    var h_votes: [9]u32 = undefined;
    var h_redux: [3]i32 = undefined;

    try stream.copyDtoH(u32, &h_out_idx, d_out_idx.asConst());
    try stream.copyDtoH(f32, &h_out_up, d_out_up.asConst());
    try stream.copyDtoH(u64, &h_out_down, d_out_down.asConst());
    try stream.copyDtoH(Bf16, &h_out_xor, d_out_xor.asConst());
    try stream.copyDtoH(u32, &h_votes, d_votes.asConst());
    try stream.copyDtoH(i32, &h_redux, d_redux.asConst());
    try stream.synchronize();

    for (0..32) |i| {
        try std.testing.expectEqual(h_in_u32[31 - i], h_out_idx[i]);
        const up_src = if (i >= 3) i - 3 else i;
        try std.testing.expectEqual(h_in_f32[up_src], h_out_up[i]);
        const down_src = if (i + 2 < 32) i + 2 else i;
        try std.testing.expectEqual(h_in_u64[down_src], h_out_down[i]);
        try std.testing.expectEqual(h_in_bf16[i ^ 1].bits, h_out_xor[i].bits);
    }

    try std.testing.expectEqual(@as(u32, 0xffff_ffff), h_votes[0]);
    try std.testing.expectEqual(@as(u32, 1), h_votes[1]);
    try std.testing.expectEqual(@as(u32, 0), h_votes[2]);
    try std.testing.expectEqual(@as(u32, 1), h_votes[3]);
    try std.testing.expectEqual(@as(u32, 0), h_votes[4]);
    try std.testing.expectEqual(@as(u32, 0x5555_5555), h_votes[5]);

    var ref_u32_sum: u32 = 0;
    for (h_in_u32) |v| ref_u32_sum += v;
    try std.testing.expectEqual(ref_u32_sum, h_votes[6]);
    try std.testing.expectEqual(h_in_u32[0], h_votes[7]);
    try std.testing.expectEqual(h_in_u32[31], h_votes[8]);

    // signed_val = lane - 10 for lane in 0..31 -> sum = 31*32/2 - 320 = 176, min = -10, max = 21
    try std.testing.expectEqual(@as(i32, 176), h_redux[0]);
    try std.testing.expectEqual(@as(i32, -10), h_redux[1]);
    try std.testing.expectEqual(@as(i32, 21), h_redux[2]);
}
