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

test "MemPool performs stream-ordered alloc, transfer, free, and trim" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const s = try cuda.host.Stream.init(ctx);
    defer s.deinit(ctx);

    const pool = try cuda.host.MemPool.init(dev, .{});
    defer pool.deinit();
    try pool.set(.{ .release_threshold = std.math.maxInt(u64) });
    try pool.set(.{ .reuse_follow_event_dependencies = true });

    const pinned = ctx.pinnedAllocator();
    const n: usize = 1024;
    const h_src = try pinned.alloc(u32, n);
    defer pinned.free(h_src);
    const h_dst = try pinned.alloc(u32, n);
    defer pinned.free(h_dst);

    for (h_src, 0..) |*el, idx| el.* = @intCast(idx * 3 + 7);
    @memset(h_dst, 0);

    var stream_pool = pool.streamAllocator(s);
    const stream_alloc = stream_pool.allocator();
    const d_buf = try stream_alloc.alloc(u32, n);
    try s.copyHtoD(u32, d_buf, h_src);
    try s.copyDtoH(u32, h_dst, d_buf.asConst());
    stream_alloc.free(u32, d_buf);
    try s.synchronize();
    try pool.trim(0);

    try std.testing.expectEqualSlices(u32, h_src, h_dst);
}
