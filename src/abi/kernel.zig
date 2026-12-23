const std = @import("std");
const builtin = @import("builtin");

const abi = @import("../abi.zig");

/// Hardware parameter buffer limit for `cuLaunchKernel` on CUDA 12.1+ (`sm_70+`).
pub const max_param_bytes: usize = 32764;

const ParamError = struct {
    path: []const u8,
    type_name: []const u8,
    description: []const u8,
    detail: []const u8,
};

fn formatParamError(comptime err: ParamError) []const u8 {
    return "Kernel parameter '" ++ err.path ++ "' uses unsupported " ++
        err.description ++ " type '" ++ err.type_name ++ "' (" ++ err.detail ++ ")";
}

fn isPlatformInt(comptime T: type) bool {
    return T == usize or T == isize or
        T == c_char or
        T == c_short or T == c_ushort or
        T == c_int or T == c_uint or
        T == c_long or T == c_ulong or
        T == c_longlong or T == c_ulonglong;
}

fn checkFieldType(comptime T: type, comptime path: []const u8) ?ParamError {
    if (isPlatformInt(T)) {
        return .{
            .path = path,
            .type_name = @typeName(T),
            .description = "platform-sized integer",
            .detail = "use fixed-width i8..i64 or u8..u64",
        };
    }
    switch (@typeInfo(T)) {
        .int => |int| {
            const is_fixed = int.bits >= 8 and int.bits <= 64 and std.math.isPowerOfTwo(int.bits);
            if (!is_fixed) {
                return .{
                    .path = path,
                    .type_name = @typeName(T),
                    .description = "integer",
                    .detail = "only fixed-width 8/16/32/64-bit signed or unsigned integers are ABI-safe",
                };
            }
            return null;
        },
        .float => {
            const is_fixed = (T == f16 or T == f32 or T == f64);
            if (!is_fixed) {
                return .{
                    .path = path,
                    .type_name = @typeName(T),
                    .description = "float",
                    .detail = "only f16, f32, and f64 are ABI-safe",
                };
            }
            return null;
        },
        .bool => {
            return .{
                .path = path,
                .type_name = @typeName(T),
                .description = "bool",
                .detail = "no guaranteed host/device ABI; use u8 or u32",
            };
        },
        .pointer => {
            return .{
                .path = path,
                .type_name = @typeName(T),
                .description = "raw pointer or slice",
                .detail = "use cuda.abi.GlobalPtr(T) or cuda.abi.GlobalConstPtr(T)",
            };
        },
        .array => |arr| {
            if (arr.len == 0) {
                return .{
                    .path = path,
                    .type_name = @typeName(T),
                    .description = "zero-length array",
                    .detail = "array length must be > 0",
                };
            }
            return checkFieldType(arr.child, path ++ "[]");
        },
        .@"struct" => |s| {
            if (s.layout != .@"extern") {
                return .{
                    .path = path,
                    .type_name = @typeName(T),
                    .description = "non-extern struct",
                    .detail = "use `extern struct`",
                };
            }
            if (abi.isGlobalPtr(T)) {
                return null;
            }
            if (s.field_types.len == 0 or @sizeOf(T) == 0) {
                return .{
                    .path = path,
                    .type_name = @typeName(T),
                    .description = "empty struct",
                    .detail = "struct must have non-zero size",
                };
            }
            inline for (s.field_names, s.field_types) |field_name, field_type| {
                if (checkFieldType(field_type, path ++ "." ++ field_name)) |err| {
                    return err;
                }
            }
            return null;
        },
        .@"enum" => |e| {
            return checkFieldType(e.tag_type, path ++ " (enum tag)");
        },
        .optional => {
            return .{
                .path = path,
                .type_name = @typeName(T),
                .description = "optional",
                .detail = "optional layout is not ABI-safe across targets",
            };
        },
        .@"union" => {
            return .{
                .path = path,
                .type_name = @typeName(T),
                .description = "union",
                .detail = "unions are not allowed in kernel parameters",
            };
        },
        else => {
            return .{
                .path = path,
                .type_name = @typeName(T),
                .description = "cross-target ABI",
                .detail = "type has no guaranteed host/device layout",
            };
        },
    }
}

fn checkParams(comptime P: type) ?ParamError {
    if (P == void) return null;
    if (abi.isGlobalPtr(P)) {
        return .{
            .path = @typeName(P),
            .type_name = @typeName(P),
            .description = "bare GlobalPtr",
            .detail = "wrap GlobalPtr in an `extern struct`",
        };
    }
    if (@typeInfo(P) != .@"struct") {
        return .{
            .path = @typeName(P),
            .type_name = @typeName(P),
            .description = "top-level parameter",
            .detail = "must be `void` or an `extern struct`",
        };
    }
    if (checkFieldType(P, @typeName(P))) |err| {
        return err;
    }
    if (@sizeOf(P) > max_param_bytes) {
        return .{
            .path = @typeName(P),
            .type_name = @typeName(P),
            .description = "oversized parameter buffer",
            .detail = std.fmt.comptimePrint(
                "size ({d} bytes) exceeds {d}-byte CUDA parameter space limit",
                .{ @sizeOf(P), max_param_bytes },
            ),
        };
    }
    return null;
}

pub fn assertParams(comptime P: type) void {
    if (comptime checkParams(P)) |err| {
        @compileError(formatParamError(err));
    }
}

const SpecMarker = struct {};

pub fn isSpec(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"struct" => @hasDecl(T, "is_kernel_spec") and
            @TypeOf(T.is_kernel_spec) == type and
            T.is_kernel_spec == SpecMarker,
        else => false,
    };
}

pub const SpecOptions = struct {
    /// When set, `Module.getKernel` opts the function into this dynamic shared memory limit.
    max_dynamic_smem_bytes: ?u32 = null,
};

pub fn Spec(
    comptime kernel_name: [:0]const u8,
    comptime ParamsType: type,
    comptime opts: SpecOptions,
) type {
    if (kernel_name.len == 0) {
        @compileError("abi.kernel.Spec requires a non-empty kernel symbol name");
    }
    assertParams(ParamsType);

    return struct {
        pub const is_kernel_spec = SpecMarker;
        pub const name: [:0]const u8 = kernel_name;
        pub const Params = ParamsType;
        pub const max_dynamic_smem_bytes: ?u32 = opts.max_dynamic_smem_bytes;

        /// Exports a plain `fn (Params) void` as a `callconv(.kernel)` symbol on `nvptx64`
        /// and validates its signature on host.
        pub fn exportFn(comptime user_fn: anytype) void {
            const expected = if (Params == void) fn () void else fn (Params) void;
            if (@TypeOf(user_fn) != expected) {
                @compileError(std.fmt.comptimePrint(
                    "Kernel '{s}' has signature '{s}', expected '{s}'",
                    .{ name, @typeName(@TypeOf(user_fn)), @typeName(expected) },
                ));
            }
            // `callconv(.kernel)` is only valid on GPU targets (`nvptx64`).
            if (builtin.cpu.arch != .nvptx64) return;
            if (Params == void) {
                const Entry = struct {
                    fn entry() callconv(.kernel) void {
                        @call(.always_inline, user_fn, .{});
                    }
                };
                @export(&Entry.entry, .{ .name = name });
            } else {
                const Entry = struct {
                    fn entry(params: Params) callconv(.kernel) void {
                        @call(.always_inline, user_fn, .{params});
                    }
                };
                @export(&Entry.entry, .{ .name = name });
            }
        }
    };
}

test "assertParams accepts fixed-width scalars, GlobalPtr, arrays, extern structs, and backed enums" {
    const Mode = enum(u8) { a = 0, b = 1 };
    const OpenFlags = enum(u32) { none = 0, _ };
    const Nested = extern struct {
        scale: f16,
        bias: f32,
        accum: f64,
    };
    const Valid = extern struct {
        s8: i8,
        u8v: u8,
        s16: i16,
        u16v: u16,
        s32: i32,
        u32v: u32,
        s64: i64,
        u64v: u64,
        in_ptr: abi.GlobalConstPtr(f16),
        out_ptr: abi.GlobalPtr(f32),
        dims: [4]u32,
        nested: Nested,
        mode: Mode,
        flags: OpenFlags,
    };
    const MaxSized = extern struct {
        words: [max_param_bytes / 4]u32,
    };

    comptime {
        assertParams(void);
        assertParams(Valid);
        assertParams(MaxSized);
    }
}

test "assertParams rejects non-ABI-safe types" {
    const WithUsize = extern struct { n: usize };
    const WithIsize = extern struct { n: isize };
    const WithCLong = extern struct { n: c_long };
    const WithCULong = extern struct { n: c_ulong };
    const WithRawPtr = extern struct { p: *u32 };
    const WithRawManyPtr = extern struct { p: [*]const f32 };
    const NonExtern = struct { n: u32 };
    const UnbackedEnum = enum { a, b };
    const UsizeEnum = enum(usize) { a = 0 };
    const TaggedUnion = union(enum) { a: u32, b: f32 };
    const ExternUnion = extern union { a: u32, b: f32 };

    try std.testing.expect((comptime checkParams(WithUsize)) != null);
    try std.testing.expect((comptime checkParams(WithIsize)) != null);
    try std.testing.expect((comptime checkParams(WithCLong)) != null);
    try std.testing.expect((comptime checkParams(WithCULong)) != null);
    try std.testing.expect((comptime checkParams(WithRawPtr)) != null);
    try std.testing.expect((comptime checkParams(WithRawManyPtr)) != null);
    try std.testing.expect((comptime checkParams(NonExtern)) != null);
    try std.testing.expect((comptime checkParams(abi.GlobalPtr(f16))) != null);
    try std.testing.expect((comptime checkParams(abi.GlobalConstPtr(f16))) != null);

    try std.testing.expect((comptime checkFieldType(bool, "flag")) != null);
    try std.testing.expect((comptime checkFieldType(u3, "bits")) != null);
    try std.testing.expect((comptime checkFieldType(i24, "i24")) != null);
    try std.testing.expect((comptime checkFieldType(u128, "u128")) != null);
    try std.testing.expect((comptime checkFieldType(f128, "f128")) != null);
    try std.testing.expect((comptime checkFieldType([]const u8, "slice")) != null);
    try std.testing.expect((comptime checkFieldType(?u32, "opt")) != null);
    try std.testing.expect((comptime checkFieldType(UnbackedEnum, "e")) != null);
    try std.testing.expect((comptime checkFieldType(UsizeEnum, "eu")) != null);
    try std.testing.expect((comptime checkFieldType(TaggedUnion, "tu")) != null);
    try std.testing.expect((comptime checkFieldType(ExternUnion, "eu")) != null);
    try std.testing.expect((comptime checkFieldType(NonExtern, "ne")) != null);
}

test "assertParams rejects empty structs, zero-length arrays, and oversized parameter buffers" {
    const Empty = extern struct {};
    const TooLarge = extern struct { words: [max_param_bytes / 4 + 1]u32 };

    try std.testing.expect((comptime checkParams(Empty)) != null);
    try std.testing.expect((comptime checkParams(TooLarge)) != null);
    try std.testing.expect((comptime checkFieldType([0]u32, "zarr")) != null);
}

test "Spec.exportFn validates kernel signature on host without analyzing device body" {
    const P = extern struct {
        a: abi.GlobalConstPtr(f16),
        b: abi.GlobalPtr(f32),
        n: u32,
    };
    const MySpec = Spec("test_gemm", P, .{ .max_dynamic_smem_bytes = 65536 });
    const VoidSpec = Spec("test_void", void, .{});

    const Dummy = struct {
        fn kernel(p: P) void {
            _ = p;
            @compileError("device body must not be analyzed on host");
        }
        fn voidKernel() void {
            @compileError("device body must not be analyzed on host");
        }
    };

    comptime {
        MySpec.exportFn(Dummy.kernel);
        VoidSpec.exportFn(Dummy.voidKernel);
    }
}

test "isSpec rejects non-Spec and forged marker types" {
    const P = extern struct { n: u32 };
    try std.testing.expect(isSpec(Spec("k", P, .{})));
    try std.testing.expect(isSpec(Spec("v", void, .{})));
    try std.testing.expect(!isSpec(u32));
    try std.testing.expect(!isSpec(struct {
        pub const is_kernel_spec = true;
    }));
}
