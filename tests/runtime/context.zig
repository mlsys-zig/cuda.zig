const std = @import("std");

const cuda = @import("cuda");

test "Context.enter/exit binds and restores thread-local current context" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();

    try std.testing.expectError(cuda.host.Driver.Error.InvalidContext, cuda.host.Context.current());

    const guard = try primary.enter();

    const ctx = try cuda.host.Context.current();
    try ctx.synchronize();

    guard.exit();
    try std.testing.expectError(cuda.host.Driver.Error.InvalidContext, cuda.host.Context.current());
}

test "CurrentContext.device returns the bound device" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();

    try std.testing.expectEqual(dev.raw, (try guard.current.device()).raw);
}

test "CurrentContext.memInfo reports free and total memory" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    const props = try dev.properties();

    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();

    const mem = try guard.current.memInfo();
    try std.testing.expect(mem.free > 0);
    try std.testing.expect(mem.free <= mem.total);
    try std.testing.expectEqual(props.total_mem_bytes, mem.total);
}
