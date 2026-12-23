const std = @import("std");
const builtin = @import("builtin");

const SmInfo = struct {
    sm: u32,
    arch_specific: bool,
};

fn parseSmModel(name: []const u8) ?SmInfo {
    if (!std.mem.startsWith(u8, name, "sm_")) return null;
    const rest = name["sm_".len..];
    var ver: u32 = 0;
    var i: usize = 0;
    while (i < rest.len and rest[i] >= '0' and rest[i] <= '9') : (i += 1) {
        ver = ver * 10 + (rest[i] - '0');
    }
    if (i == 0) return null;
    const suffix = rest[i..];
    const is_arch_specific = if (suffix.len == 0 or std.mem.eql(u8, suffix, "f"))
        false
    else if (std.mem.eql(u8, suffix, "a"))
        true
    else
        return null;
    return .{ .sm = ver, .arch_specific = is_arch_specific };
}

fn parsePtxFeatureName(name: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, name, "ptx")) return null;
    const suffix = name["ptx".len..];
    if (suffix.len == 0) return null;
    var ver: u32 = 0;
    for (suffix) |ch| {
        if (ch < '0' or ch > '9') return null;
        ver = ver * 10 + (ch - '0');
    }
    return ver;
}

const sm_info: SmInfo = parseSmModel(builtin.cpu.model.name) orelse
    @compileError("unsupported nvptx CPU model: " ++ builtin.cpu.model.name);

pub const sm: u32 = sm_info.sm;

pub const ptx: ?u32 = blk: {
    var best: ?u32 = null;
    for (@typeInfo(std.Target.nvptx.Feature).@"enum".field_names) |name| {
        const ver = parsePtxFeatureName(name) orelse continue;
        const feat = @field(std.Target.nvptx.Feature, name);
        if (std.Target.nvptx.featureSetHas(builtin.cpu.features, feat)) {
            if (best == null or ver > best.?) {
                best = ver;
            }
        }
    }
    break :blk best;
};

pub const arch_specific: bool = sm_info.arch_specific;

pub const Axis = enum { sm, ptx };

fn checkTarget(
    sm_ver: u32,
    ptx_ver: ?u32,
    axis: Axis,
    op: std.math.CompareOperator,
    ver: u32,
) bool {
    const actual: u32 = switch (axis) {
        .sm => sm_ver,
        .ptx => ptx_ver orelse return false,
    };
    return std.math.compare(actual, op, ver);
}

pub fn check(
    comptime axis: Axis,
    comptime op: std.math.CompareOperator,
    comptime ver: u32,
) bool {
    return comptime checkTarget(sm, ptx, axis, op, ver);
}

fn compareOpSymbol(comptime op: std.math.CompareOperator) []const u8 {
    return switch (op) {
        .lt => "<",
        .lte => "<=",
        .eq => "==",
        .neq => "!=",
        .gt => ">",
        .gte => ">=",
    };
}

pub fn require(
    comptime axis: Axis,
    comptime op: std.math.CompareOperator,
    comptime ver: u32,
) void {
    comptime {
        if (!check(axis, op, ver)) {
            switch (axis) {
                .sm => @compileError(std.fmt.comptimePrint(
                    "PTX instruction requires sm {s} {d}, but target is {s} (sm_{d})",
                    .{ compareOpSymbol(op), ver, builtin.cpu.model.name, sm },
                )),
                .ptx => if (ptx) |actual| {
                    @compileError(std.fmt.comptimePrint(
                        "PTX instruction requires explicit ptx_feature {s} ptx{d}, but enabled target feature is ptx{d}",
                        .{ compareOpSymbol(op), ver, actual },
                    ));
                } else {
                    @compileError(std.fmt.comptimePrint(
                        "PTX instruction requires explicit ptx_feature {s} ptx{d} (e.g. .ptx_feature = \"ptx{d}\"), but no +ptxNN feature is enabled",
                        .{ compareOpSymbol(op), ver, ver },
                    ));
                },
            }
        }
    }
}

pub fn requireArchSpecific(comptime required_sm: u32) void {
    comptime {
        if (sm != required_sm or !arch_specific) {
            @compileError(std.fmt.comptimePrint(
                "PTX instruction requires architecture-specific target sm_{d}a, but target is {s}",
                .{ required_sm, builtin.cpu.model.name },
            ));
        }
    }
}

test "parseSmModel parses baseline, arch-specific, and family-specific models" {
    try std.testing.expectEqual(SmInfo{ .sm = 80, .arch_specific = false }, parseSmModel("sm_80").?);
    try std.testing.expectEqual(SmInfo{ .sm = 86, .arch_specific = false }, parseSmModel("sm_86").?);
    try std.testing.expectEqual(SmInfo{ .sm = 90, .arch_specific = true }, parseSmModel("sm_90a").?);
    try std.testing.expectEqual(SmInfo{ .sm = 100, .arch_specific = true }, parseSmModel("sm_100a").?);
    try std.testing.expectEqual(SmInfo{ .sm = 100, .arch_specific = false }, parseSmModel("sm_100f").?);
    try std.testing.expectEqual(@as(?SmInfo, null), parseSmModel("generic"));
    try std.testing.expectEqual(@as(?SmInfo, null), parseSmModel("sm_"));
    try std.testing.expectEqual(@as(?SmInfo, null), parseSmModel("sm_90x"));
}

test "parsePtxFeatureName extracts numeric PTX ISA versions" {
    try std.testing.expectEqual(@as(?u32, 74), parsePtxFeatureName("ptx74"));
    try std.testing.expectEqual(@as(?u32, 87), parsePtxFeatureName("ptx87"));
    try std.testing.expectEqual(@as(?u32, null), parsePtxFeatureName("ptx"));
    try std.testing.expectEqual(@as(?u32, null), parsePtxFeatureName("sm_86"));
    try std.testing.expectEqual(@as(?u32, null), parsePtxFeatureName("ptx80a"));
}

test "checkTarget evaluates sm and ptx comparisons and null ptx" {
    try std.testing.expect(checkTarget(86, 87, .sm, .gte, 80));
    try std.testing.expect(!checkTarget(75, 87, .sm, .gte, 80));
    try std.testing.expect(checkTarget(86, 87, .sm, .eq, 86));
    try std.testing.expect(checkTarget(86, 87, .ptx, .gte, 74));
    try std.testing.expect(!checkTarget(86, 70, .ptx, .gte, 74));
    try std.testing.expect(!checkTarget(86, null, .ptx, .gte, 74));
    try std.testing.expect(!checkTarget(86, null, .ptx, .lt, 90));
}
