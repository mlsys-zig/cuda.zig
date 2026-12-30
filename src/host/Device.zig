const std = @import("std");

const Driver = @import("Driver.zig");
const c = Driver.c;

const Device = @This();

raw: c.CUdevice,

pub const ComputeCapability = struct {
    major: u32,
    minor: u32,
};

const attribute_names = [_][]const u8{
    "max_threads_per_block",
    "max_block_dim_x",
    "max_block_dim_y",
    "max_block_dim_z",
    "max_grid_dim_x",
    "max_grid_dim_y",
    "max_grid_dim_z",
    "max_shared_memory_per_block",
    "total_constant_memory",
    "warp_size",
    "max_registers_per_block",
    "clock_rate",
    "multiprocessor_count",
    "concurrent_kernels",
    "ecc_enabled",
    "pci_bus_id",
    "pci_device_id",
    "pci_domain_id",
    "memory_clock_rate",
    "global_memory_bus_width",
    "l2_cache_size",
    "max_threads_per_multiprocessor",
    "async_engine_count",
    "unified_addressing",
    "compute_capability_major",
    "compute_capability_minor",
    "stream_priorities_supported",
    "max_shared_memory_per_multiprocessor",
    "max_registers_per_multiprocessor",
    "managed_memory",
    "cooperative_launch",
    "max_shared_memory_per_block_optin",
    "virtual_memory_management_supported",
    "max_blocks_per_multiprocessor",
    "max_persisting_l2_cache_size",
    "reserved_shared_memory_per_block",
    "memory_pools_supported",
    "cluster_launch",
    "tensor_map_access_supported",
    "multicast_supported",
};

/// CUDA device attribute enum populated conditionally from the installed `cuda.h`.
pub const Attribute = blk: {
    @setEvalBranchQuota(10_000);
    var names: [attribute_names.len][]const u8 = undefined;
    var values: [attribute_names.len]c.CUdevice_attribute = undefined;
    var count: usize = 0;
    for (attribute_names) |attr_name| {
        var upper: [attr_name.len]u8 = undefined;
        for (attr_name, &upper) |ch, *dst| dst.* = std.ascii.toUpper(ch);
        const c_name = "CU_DEVICE_ATTRIBUTE_" ++ upper;
        if (@hasDecl(c, c_name)) {
            names[count] = attr_name;
            values[count] = @field(c, c_name);
            count += 1;
        }
    }
    break :blk @Enum(c.CUdevice_attribute, .nonexhaustive, names[0..count], values[0..count]);
};

pub const Properties = struct {
    name_buf: [256]u8,
    name_len: usize,
    compute_capability: ComputeCapability,
    sm_count: u32,
    warp_size: u32,
    max_threads_per_block: u32,
    max_shared_mem_per_block: u32,
    max_shared_mem_per_block_optin: u32,
    max_shared_mem_per_sm: u32,
    l2_cache_bytes: u32,
    total_mem_bytes: usize,

    pub fn name(self: *const Properties) []const u8 {
        return self.name_buf[0..self.name_len];
    }
};

pub fn init(_: Driver, ordinal: u32) Driver.Error!Device {
    const ord = std.math.cast(c_int, ordinal) orelse return Driver.Error.InvalidDevice;
    var raw_dev: c.CUdevice = 0;
    try Driver.check(c.cuDeviceGet(&raw_dev, ord));
    return .{ .raw = raw_dev };
}

pub fn attribute(self: Device, attr: Attribute) Driver.Error!i32 {
    var val: c_int = 0;
    try Driver.check(c.cuDeviceGetAttribute(&val, @backingInt(attr), self.raw));
    return val;
}

pub fn properties(self: Device) Driver.Error!Properties {
    var name_buf: [256]u8 = @splat(0);
    try Driver.check(c.cuDeviceGetName(&name_buf, name_buf.len, self.raw));
    const name_len = std.mem.indexOfScalar(u8, &name_buf, 0) orelse name_buf.len;

    var total_mem: usize = 0;
    try Driver.check(c.cuDeviceTotalMem(&total_mem, self.raw));

    return .{
        .name_buf = name_buf,
        .name_len = name_len,
        .compute_capability = .{
            .major = @intCast(try self.attribute(.compute_capability_major)),
            .minor = @intCast(try self.attribute(.compute_capability_minor)),
        },
        .sm_count = @intCast(try self.attribute(.multiprocessor_count)),
        .warp_size = @intCast(try self.attribute(.warp_size)),
        .max_threads_per_block = @intCast(try self.attribute(.max_threads_per_block)),
        .max_shared_mem_per_block = @intCast(try self.attribute(.max_shared_memory_per_block)),
        .max_shared_mem_per_block_optin = @intCast(try self.attribute(.max_shared_memory_per_block_optin)),
        .max_shared_mem_per_sm = @intCast(try self.attribute(.max_shared_memory_per_multiprocessor)),
        .l2_cache_bytes = @intCast(try self.attribute(.l2_cache_size)),
        .total_mem_bytes = total_mem,
    };
}

test "Device.Attribute maps to CUDA driver enum values" {
    try std.testing.expectEqual(@as(c.CUdevice_attribute, c.CU_DEVICE_ATTRIBUTE_WARP_SIZE), @backingInt(Attribute.warp_size));
    try std.testing.expectEqual(@as(c.CUdevice_attribute, c.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT), @backingInt(Attribute.multiprocessor_count));
}
