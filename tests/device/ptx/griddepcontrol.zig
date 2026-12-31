const std = @import("std");

const cuda = @import("cuda");
const griddepcontrol = cuda.device.ptx.griddepcontrol;

const StageParams = extern struct {
    src: cuda.abi.GlobalConstPtr(u32),
    dst: cuda.abi.GlobalPtr(u32),
    len: u32,
};

const ProducerKernel = cuda.abi.kernel.Spec("griddep_producer", StageParams, .{});
const ConsumerKernel = cuda.abi.kernel.Spec("griddep_consumer", StageParams, .{});

fn producerKernel(p: StageParams) void {
    const idx = cuda.device.block.idX() * cuda.device.block.dimX() + cuda.device.thread.idX();
    if (idx < p.len) {
        p.dst.many()[idx] = p.src.many()[idx] + 3;
    }
    griddepcontrol.launchDependents();
}

fn consumerKernel(p: StageParams) void {
    const idx = cuda.device.block.idX() * cuda.device.block.dimX() + cuda.device.thread.idX();
    griddepcontrol.wait();
    if (idx < p.len) {
        p.dst.many()[idx] = p.src.many()[idx] * 2;
    }
}

comptime {
    cuda.device.target.exportKernel(ProducerKernel, producerKernel);
    cuda.device.target.exportKernel(ConsumerKernel, consumerKernel);
}

test "ptx.griddepcontrol producer/consumer pipeline executes correctly" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const cubin align(64) = @embedFile("device.cubin");
    const mod = try cuda.host.Module.loadCubin(ctx, cubin);
    defer mod.unload(ctx);
    const producer = try mod.getKernel(ctx, ProducerKernel);
    const consumer = try mod.getKernel(ctx, ConsumerKernel);

    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    const n: usize = 64;
    const alloc = ctx.deviceAllocator();
    const d_src = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_src);
    const d_mid = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_mid);
    const d_dst = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_dst);

    var h_src: [n]u32 = undefined;
    var h_dst: [n]u32 = @splat(0);
    for (&h_src, 0..) |*el, i| el.* = @intCast(i + 1);

    try stream.copyHtoD(u32, d_src, &h_src);
    try producer.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = n },
    }, .{
        .src = d_src.constPtr(),
        .dst = d_mid.ptr,
        .len = n,
    });
    try consumer.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = n },
        .programmatic_serialization = true,
    }, .{
        .src = d_mid.constPtr(),
        .dst = d_dst.ptr,
        .len = n,
    });
    try stream.copyDtoH(u32, &h_dst, d_dst.asConst());
    try stream.synchronize();

    for (h_src, h_dst) |s, d| {
        try std.testing.expectEqual((s + 3) * 2, d);
    }
}
