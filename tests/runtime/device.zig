const std = @import("std");

const cuda = @import("cuda");

test "Device.properties and Device.attribute query hardware limits" {
    const drv = try cuda.host.Driver.init();
    const dev = try cuda.host.Device.init(drv, 0);

    const props = try dev.properties();
    try std.testing.expect(props.name().len > 0);
    try std.testing.expectEqual(@as(u32, 32), props.warp_size);
    try std.testing.expect(props.sm_count > 0);
    try std.testing.expect(props.compute_capability.major >= 8);
    try std.testing.expect(props.max_threads_per_block >= 1024);
    try std.testing.expect(props.max_shared_mem_per_block > 0);
    try std.testing.expect(props.max_shared_mem_per_block_optin >= props.max_shared_mem_per_block);
    try std.testing.expect(props.max_shared_mem_per_sm >= props.max_shared_mem_per_block);
    try std.testing.expect(props.total_mem_bytes > 0);

    try std.testing.expectEqual(@as(i32, 32), try dev.attribute(.warp_size));
    try std.testing.expectEqual(@as(i32, @intCast(props.sm_count)), try dev.attribute(.multiprocessor_count));
}
