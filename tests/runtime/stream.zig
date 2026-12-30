const std = @import("std");

const cuda = @import("cuda");

test "Stream copy methods reject mismatched slice lengths" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const dev_alloc = ctx.deviceAllocator();
    const pinned = ctx.pinnedAllocator();
    const s = try cuda.host.Stream.init(ctx);
    defer s.deinit(ctx);

    const n: usize = 64;
    const h = try pinned.alloc(u32, n);
    defer pinned.free(h);
    const d_a = try dev_alloc.alloc(u32, n);
    defer dev_alloc.free(u32, d_a);
    const d_b = try dev_alloc.alloc(u32, n);
    defer dev_alloc.free(u32, d_b);

    try std.testing.expectError(cuda.host.Driver.Error.LengthMismatch, s.copyHtoD(u32, d_a.subslice(0, n - 1), h));
    try std.testing.expectError(cuda.host.Driver.Error.LengthMismatch, s.copyDtoH(u32, h[0 .. n - 1], d_a.asConst()));
    try std.testing.expectError(cuda.host.Driver.Error.LengthMismatch, s.copyDtoD(u32, d_b.subslice(0, n - 1), d_a.asConst()));
}
