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

test "Stream.memset fills u8, u16/f16, u32/f32, and handles empty slices" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const dev_alloc = ctx.deviceAllocator();
    const s = try cuda.host.Stream.init(ctx);
    defer s.deinit(ctx);

    const n: usize = 64;

    // u8
    const d_u8 = try dev_alloc.alloc(u8, n);
    defer dev_alloc.free(u8, d_u8);
    try s.memset(u8, d_u8, 0x5a);
    try s.memset(u8, d_u8.subslice(0, 0), 0xff);
    var h_u8: [n]u8 = undefined;
    try s.copyDtoH(u8, &h_u8, d_u8.asConst());

    // f16 (2-byte)
    const d_f16 = try dev_alloc.alloc(f16, n);
    defer dev_alloc.free(f16, d_f16);
    const val_f16: f16 = 3.5;
    try s.memset(f16, d_f16, val_f16);
    var h_f16: [n]f16 = undefined;
    try s.copyDtoH(f16, &h_f16, d_f16.asConst());

    // f32 (4-byte)
    const d_f32 = try dev_alloc.alloc(f32, n);
    defer dev_alloc.free(f32, d_f32);
    const val_f32: f32 = -12.25;
    try s.memset(f32, d_f32, val_f32);
    var h_f32: [n]f32 = undefined;
    try s.copyDtoH(f32, &h_f32, d_f32.asConst());

    try s.synchronize();

    for (h_u8) |v| try std.testing.expectEqual(@as(u8, 0x5a), v);
    for (h_f16) |v| try std.testing.expectEqual(val_f16, v);
    for (h_f32) |v| try std.testing.expectEqual(val_f32, v);
}
