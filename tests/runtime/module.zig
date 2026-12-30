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
    const kernel = try mod.getKernel(AddKernel);

    const blocks_per_sm = try kernel.maxActiveBlocksPerSm(128, 0);
    try std.testing.expect(blocks_per_sm >= 1);
}
