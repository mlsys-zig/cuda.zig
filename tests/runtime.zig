comptime {
    _ = @import("runtime/module.zig");
    _ = @import("runtime/graph.zig");
}

test {
    _ = @import("runtime/device.zig");
    _ = @import("runtime/context.zig");
    _ = @import("runtime/allocator.zig");
    _ = @import("runtime/stream.zig");
    _ = @import("runtime/event.zig");
    _ = @import("runtime/module.zig");
    _ = @import("runtime/graph.zig");
}
