const std = @import("std");

const cuda = @import("cuda");

const AddParams = extern struct {
    src: cuda.abi.GlobalConstPtr(u32),
    dst: cuda.abi.GlobalPtr(u32),
    len: u32,
    delta: u32,
};

const AddKernel = cuda.abi.kernel.Spec("module_add_const", AddParams, .{});

fn addConst(p: AddParams) void {
    const idx = cuda.device.block.idX() * cuda.device.block.dimX() + cuda.device.thread.idX();
    if (idx < p.len) {
        p.dst.many()[idx] = p.src.many()[idx] + p.delta;
    }
}

comptime {
    cuda.device.target.exportKernel(AddKernel, addConst);
}

test "Kernel.maxActiveBlocksPerSm queries occupancy" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const cubin align(64) = @embedFile("runtime.cubin");
    const mod = try cuda.host.Module.loadCubin(ctx, cubin);
    defer mod.unload(ctx);
    const kernel = try mod.getKernel(ctx, AddKernel);

    const blocks_per_sm = try kernel.maxActiveBlocksPerSm(ctx, 128, 0);
    try std.testing.expect(blocks_per_sm >= 1);
}

test "Kernel.launch executes via cuLaunchKernelEx with programmatic_serialization" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const cubin align(64) = @embedFile("runtime.cubin");
    const mod = try cuda.host.Module.loadCubin(ctx, cubin);
    defer mod.unload(ctx);
    const kernel = try mod.getKernel(ctx, AddKernel);

    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    const n: usize = 64;
    const alloc = ctx.deviceAllocator();
    const d_src = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_src);
    const d_dst = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_dst);

    var h_src: [n]u32 = undefined;
    var h_dst: [n]u32 = @splat(0);
    for (&h_src, 0..) |*el, i| el.* = @intCast(i + 10);

    try stream.copyHtoD(u32, d_src, &h_src);
    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = n },
        .programmatic_serialization = true,
    }, .{
        .src = d_src.constPtr(),
        .dst = d_dst.ptr,
        .len = n,
        .delta = 5,
    });
    try stream.copyDtoH(u32, &h_dst, d_dst.asConst());
    try stream.synchronize();

    for (h_src, h_dst) |s, d| {
        try std.testing.expectEqual(s + 5, d);
    }
}
