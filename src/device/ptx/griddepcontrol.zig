const target = @import("../target.zig");

/// Whether Hopper+ (`sm_90+`) Programmatic Dependent Launch (`griddepcontrol`) is supported.
pub const supported: bool = target.check(.sm, .gte, 90);

/// Signals dependent grids that they may begin launching.
/// Compile-time no-op on targets older than `sm_90`.
pub inline fn launchDependents() void {
    if (comptime supported) {
        target.require(.ptx, .gte, 78);
        asm volatile ("griddepcontrol.launch_dependents;");
    }
}

/// Waits for prior grids in the stream to complete before proceeding.
/// Compile-time no-op on targets older than `sm_90`.
pub inline fn wait() void {
    if (comptime supported) {
        target.require(.ptx, .gte, 78);
        asm volatile ("griddepcontrol.wait;" ::: .{ .memory = true });
    }
}
