const std = @import("std");

const cuda = @import("cuda");

test "Event.init timing flag controls CU_EVENT_DISABLE_TIMING" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);
    var primary = try cuda.host.Context.init(dev);
    defer primary.deinit();
    const guard = try primary.enter();
    defer guard.exit();
    const ctx = guard.current;

    const s = try cuda.host.Stream.init(ctx);
    defer s.deinit(ctx);

    const timed_a = try cuda.host.Event.init(ctx, true, false);
    defer timed_a.deinit(ctx);
    const timed_b = try cuda.host.Event.init(ctx, true, false);
    defer timed_b.deinit(ctx);
    try s.recordEvent(timed_a, .default);
    try s.recordEvent(timed_b, .default);
    try timed_b.synchronize();
    try std.testing.expect((try cuda.host.Event.elapsedMs(timed_a, timed_b)) >= 0.0);

    const untimed_a = try cuda.host.Event.init(ctx, false, false);
    defer untimed_a.deinit(ctx);
    const untimed_b = try cuda.host.Event.init(ctx, false, false);
    defer untimed_b.deinit(ctx);
    try s.recordEvent(untimed_a, .default);
    try s.recordEvent(untimed_b, .default);
    try untimed_b.synchronize();
    try std.testing.expectError(
        cuda.host.Driver.Error.InvalidHandle,
        cuda.host.Event.elapsedMs(untimed_a, untimed_b),
    );
}
