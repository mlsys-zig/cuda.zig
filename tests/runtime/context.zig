const std = @import("std");

const cuda = @import("cuda");

test "Context.enter/exit binds and restores thread-local current context" {
    const drv = try cuda.host.Driver.init();
    var primary = try cuda.host.Context.init(drv, 0);
    defer primary.deinit();

    try std.testing.expectError(cuda.host.Driver.Error.InvalidContext, cuda.host.Context.current());

    const guard = try primary.enter();

    const ctx = try cuda.host.Context.current();
    try ctx.synchronize();

    guard.exit();
    try std.testing.expectError(cuda.host.Driver.Error.InvalidContext, cuda.host.Context.current());
}
