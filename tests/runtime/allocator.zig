const std = @import("std");

const cuda = @import("cuda");

test "PinnedAllocator accepts up to 256-byte alignment and rejects 512-byte alignment" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();

    const pinned = guard.current.pinnedAllocator();
    const ok = try pinned.alignedAlloc(u8, .fromByteUnits(256), 256);
    defer pinned.free(ok);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(ok.ptr) % 256);

    try std.testing.expectError(
        error.OutOfMemory,
        pinned.alignedAlloc(u8, .fromByteUnits(512), 256),
    );
}

test "Stream.allocator performs stream-ordered alloc, transfer, and free" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const s = try cuda.host.Stream.init(ctx);
    defer s.deinit(ctx);

    const pinned = ctx.pinnedAllocator();
    const n: usize = 1024;
    const h_src = try pinned.alloc(u32, n);
    defer pinned.free(h_src);
    const h_dst = try pinned.alloc(u32, n);
    defer pinned.free(h_dst);

    for (h_src, 0..) |*el, idx| el.* = @intCast(idx * 3 + 7);
    @memset(h_dst, 0);

    const stream_alloc = s.allocator();
    const d_buf = try stream_alloc.alloc(u32, n);
    defer {
        stream_alloc.free(u32, d_buf);
        s.synchronize() catch {};
    }

    try s.copyHtoD(u32, d_buf, h_src);
    try s.copyDtoH(u32, h_dst, d_buf.asConst());
    try s.synchronize();
    try std.testing.expectEqualSlices(u32, h_src, h_dst);
}
