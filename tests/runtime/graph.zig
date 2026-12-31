const std = @import("std");

const cuda = @import("cuda");

const GraphAddParams = extern struct {
    src: cuda.abi.GlobalConstPtr(u32),
    dst: cuda.abi.GlobalPtr(u32),
    len: u32,
    delta: u32,
};

const GraphAddKernel = cuda.abi.kernel.Spec("graph_add_const", GraphAddParams, .{});

fn graphAddConst(p: GraphAddParams) void {
    const idx = cuda.device.block.idX() * cuda.device.block.dimX() + cuda.device.thread.idX();
    if (idx < p.len) {
        p.dst.many()[idx] = p.src.many()[idx] + p.delta;
    }
}

comptime {
    cuda.device.target.exportKernel(GraphAddKernel, graphAddConst);
}

test "Graph captures multi-op pipeline and replays with mutated pinned input" {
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
    const kernel = try mod.getKernel(ctx, GraphAddKernel);

    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    const n: usize = 64;
    const pinned = ctx.pinnedAllocator();
    const h_src = try pinned.alloc(u32, n);
    defer pinned.free(h_src);
    const h_dst = try pinned.alloc(u32, n);
    defer pinned.free(h_dst);

    const alloc = ctx.deviceAllocator();
    const d_src = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_src);
    const d_dst = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_dst);

    var cap = try cuda.host.Graph.beginCapture(stream, .thread_local);
    errdefer cap.abort();
    try stream.memset(u32, d_dst, 0);
    try stream.copyHtoD(u32, d_src, h_src);
    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = n },
    }, .{
        .src = d_src.constPtr(),
        .dst = d_dst.ptr,
        .len = n,
        .delta = 10,
    });
    try stream.copyDtoH(u32, h_dst, d_dst.asConst());
    const graph = try cap.end();
    defer graph.deinit();

    const exec = try graph.instantiate(ctx);
    defer exec.deinit();

    // First replay
    for (h_src, 0..) |*el, i| el.* = @intCast(i + 1);
    @memset(h_dst, 0);
    try exec.launch(stream);
    try stream.synchronize();
    for (h_src, h_dst) |s, d| try std.testing.expectEqual(s + 10, d);

    // Second replay with mutated pinned input
    for (h_src, 0..) |*el, i| el.* = @intCast(i * 2 + 100);
    @memset(h_dst, 0);
    try exec.launch(stream);
    try stream.synchronize();
    for (h_src, h_dst) |s, d| try std.testing.expectEqual(s + 10, d);
}

test "Graph captures external events for in-graph elapsedMs tracing" {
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
    const kernel = try mod.getKernel(ctx, GraphAddKernel);

    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    const n: usize = 64;
    const alloc = ctx.deviceAllocator();
    const d_src = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_src);
    const d_dst = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_dst);

    const ev_start = try cuda.host.Event.init(ctx, true, false);
    defer ev_start.deinit(ctx);
    const ev_end = try cuda.host.Event.init(ctx, true, false);
    defer ev_end.deinit(ctx);

    var cap = try cuda.host.Graph.beginCapture(stream, .thread_local);
    errdefer cap.abort();
    try stream.recordEvent(ev_start, .external);
    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = n },
    }, .{
        .src = d_src.constPtr(),
        .dst = d_dst.ptr,
        .len = n,
        .delta = 3,
    });
    try stream.recordEvent(ev_end, .external);
    const graph = try cap.end();
    defer graph.deinit();

    const exec = try graph.instantiate(ctx);
    defer exec.deinit();

    try exec.launch(stream);
    try stream.synchronize();

    const ms = try cuda.host.Event.elapsedMs(ev_start, ev_end);
    try std.testing.expect(ms >= 0.0);
}

test "GraphExec.update updates kernel target buffer in place" {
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
    const kernel = try mod.getKernel(ctx, GraphAddKernel);

    const stream = try cuda.host.Stream.init(ctx);
    defer stream.deinit(ctx);

    const n: usize = 64;
    const alloc = ctx.deviceAllocator();
    const d_src = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_src);
    const d_dst1 = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_dst1);
    const d_dst2 = try alloc.alloc(u32, n);
    defer alloc.free(u32, d_dst2);

    var h_src: [n]u32 = undefined;
    for (&h_src, 0..) |*el, i| el.* = @intCast(i + 5);
    try stream.copyHtoD(u32, d_src, &h_src);
    try stream.memset(u32, d_dst1, 0);
    try stream.memset(u32, d_dst2, 0);
    try stream.synchronize();

    // Initial graph targeting d_dst1 with delta = 1
    var cap1 = try cuda.host.Graph.beginCapture(stream, .thread_local);
    errdefer cap1.abort();
    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = n },
    }, .{
        .src = d_src.constPtr(),
        .dst = d_dst1.ptr,
        .len = n,
        .delta = 1,
    });
    const g1 = try cap1.end();
    defer g1.deinit();

    const exec = try g1.instantiate(ctx);
    defer exec.deinit();

    // Updated graph targeting d_dst2 with delta = 7
    var cap2 = try cuda.host.Graph.beginCapture(stream, .thread_local);
    errdefer cap2.abort();
    try kernel.launch(stream, .{
        .grid = .{ .x = 1 },
        .block = .{ .x = n },
    }, .{
        .src = d_src.constPtr(),
        .dst = d_dst2.ptr,
        .len = n,
        .delta = 7,
    });
    const g2 = try cap2.end();
    defer g2.deinit();

    const update_res = try exec.update(g2);
    try std.testing.expectEqual(cuda.host.GraphExec.UpdateResult.success, update_res);

    try exec.launch(stream);
    var h_dst2: [n]u32 = @splat(0);
    try stream.copyDtoH(u32, &h_dst2, d_dst2.asConst());
    try stream.synchronize();

    for (h_src, h_dst2) |s, d| try std.testing.expectEqual(s + 7, d);
}
