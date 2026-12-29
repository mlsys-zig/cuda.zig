const abi = @import("abi");
const Bf16 = abi.dtype.Bf16;

pub const Scope = enum { cta, gpu, sys };

extern fn @"llvm.nvvm.membar.cta"() callconv(.c) void;
extern fn @"llvm.nvvm.membar.gl"() callconv(.c) void;
extern fn @"llvm.nvvm.membar.sys"() callconv(.c) void;

extern fn @"llvm.nvvm.atomic.add.gen.f.cta.f32.p1"(*addrspace(.global) f32, f32) callconv(.c) f32;
extern fn @"llvm.nvvm.atomic.add.gen.f.cta.f32.p3"(*addrspace(.shared) f32, f32) callconv(.c) f32;
extern fn @"llvm.nvvm.atomic.add.gen.f.sys.f32.p1"(*addrspace(.global) f32, f32) callconv(.c) f32;
extern fn @"llvm.nvvm.atomic.add.gen.i.cta.i32.p1"(*addrspace(.global) i32, i32) callconv(.c) i32;
extern fn @"llvm.nvvm.atomic.add.gen.i.cta.i32.p3"(*addrspace(.shared) i32, i32) callconv(.c) i32;
extern fn @"llvm.nvvm.atomic.add.gen.i.sys.i32.p1"(*addrspace(.global) i32, i32) callconv(.c) i32;
extern fn @"llvm.nvvm.atomic.add.gen.i.cta.i64.p1"(*addrspace(.global) i64, i64) callconv(.c) i64;
extern fn @"llvm.nvvm.atomic.add.gen.i.cta.i64.p3"(*addrspace(.shared) i64, i64) callconv(.c) i64;
extern fn @"llvm.nvvm.atomic.add.gen.i.sys.i64.p1"(*addrspace(.global) i64, i64) callconv(.c) i64;

extern fn @"llvm.nvvm.ldg.global.i.i8.p1"(*addrspace(.global) const i8, i32) callconv(.c) i8;
extern fn @"llvm.nvvm.ldg.global.i.i16.p1"(*addrspace(.global) const i16, i32) callconv(.c) i16;
extern fn @"llvm.nvvm.ldg.global.i.i32.p1"(*addrspace(.global) const i32, i32) callconv(.c) i32;
extern fn @"llvm.nvvm.ldg.global.i.i64.p1"(*addrspace(.global) const i64, i32) callconv(.c) i64;
extern fn @"llvm.nvvm.ldg.global.i.v2i32.p1"(*addrspace(.global) const @Vector(2, i32), i32) callconv(.c) @Vector(2, i32);
extern fn @"llvm.nvvm.ldg.global.i.v4i32.p1"(*addrspace(.global) const @Vector(4, i32), i32) callconv(.c) @Vector(4, i32);
extern fn @"llvm.nvvm.ldg.global.f.f32.p1"(*addrspace(.global) const f32, i32) callconv(.c) f32;
extern fn @"llvm.nvvm.ldg.global.f.f64.p1"(*addrspace(.global) const f64, i32) callconv(.c) f64;
extern fn @"llvm.nvvm.ldg.global.f.v2f32.p1"(*addrspace(.global) const @Vector(2, f32), i32) callconv(.c) @Vector(2, f32);
extern fn @"llvm.nvvm.ldg.global.f.v4f32.p1"(*addrspace(.global) const @Vector(4, f32), i32) callconv(.c) @Vector(4, f32);

/// Scoped global-memory atomic fetch-add returning the previous value at `ptr`.
pub inline fn add(comptime scope: Scope, comptime T: type, ptr: *addrspace(.global) T, val: T) T {
    if (comptime scope == .gpu) {
        return @atomicRmw(T, ptr, .Add, val, .monotonic);
    }
    return switch (T) {
        f32 => switch (scope) {
            .cta => @"llvm.nvvm.atomic.add.gen.f.cta.f32.p1"(ptr, val),
            .sys => @"llvm.nvvm.atomic.add.gen.f.sys.f32.p1"(ptr, val),
            .gpu => unreachable,
        },
        i32 => switch (scope) {
            .cta => @"llvm.nvvm.atomic.add.gen.i.cta.i32.p1"(ptr, val),
            .sys => @"llvm.nvvm.atomic.add.gen.i.sys.i32.p1"(ptr, val),
            .gpu => unreachable,
        },
        u32 => @bitCast(add(scope, i32, @ptrCast(ptr), @bitCast(val))),
        i64 => switch (scope) {
            .cta => @"llvm.nvvm.atomic.add.gen.i.cta.i64.p1"(ptr, val),
            .sys => @"llvm.nvvm.atomic.add.gen.i.sys.i64.p1"(ptr, val),
            .gpu => unreachable,
        },
        u64 => @bitCast(add(scope, i64, @ptrCast(ptr), @bitCast(val))),
        else => @compileError("atomic.add supports f32, i32, u32, i64, and u64"),
    };
}

/// CTA-scoped shared-memory atomic fetch-add returning the previous value at `ptr`.
pub inline fn addShared(comptime T: type, ptr: *addrspace(.shared) T, val: T) T {
    return switch (T) {
        f32 => @"llvm.nvvm.atomic.add.gen.f.cta.f32.p3"(ptr, val),
        i32 => @"llvm.nvvm.atomic.add.gen.i.cta.i32.p3"(ptr, val),
        u32 => @bitCast(addShared(i32, @ptrCast(ptr), @bitCast(val))),
        i64 => @"llvm.nvvm.atomic.add.gen.i.cta.i64.p3"(ptr, val),
        u64 => @bitCast(addShared(i64, @ptrCast(ptr), @bitCast(val))),
        else => @compileError("atomic.addShared supports f32, i32, u32, i64, and u64"),
    };
}

/// Fire-and-forget global atomic reduction add (no return value).
pub inline fn redAdd(comptime T: type, ptr: *addrspace(.global) T, val: T) void {
    switch (T) {
        f32 => asm volatile ("red.global.add.f32 [%[ptr]], %[val];"
            :
            : [ptr] "l" (@intFromPtr(ptr)),
              [val] "f" (val),
            : .{ .memory = true }),
        u32 => asm volatile ("red.global.add.u32 [%[ptr]], %[val];"
            :
            : [ptr] "l" (@intFromPtr(ptr)),
              [val] "r" (val),
            : .{ .memory = true }),
        i32 => asm volatile ("red.global.add.s32 [%[ptr]], %[val];"
            :
            : [ptr] "l" (@intFromPtr(ptr)),
              [val] "r" (val),
            : .{ .memory = true }),
        u64 => asm volatile ("red.global.add.u64 [%[ptr]], %[val];"
            :
            : [ptr] "l" (@intFromPtr(ptr)),
              [val] "l" (val),
            : .{ .memory = true }),
        else => @compileError("atomic.redAdd supports f32, u32, i32, and u64"),
    }
}

/// CTA-scoped memory fence ordering prior memory operations with respect to threads in the same block.
pub inline fn fenceCta() void {
    @"llvm.nvvm.membar.cta"();
}

/// GPU-scoped memory fence ordering prior memory operations with respect to all threads on the device.
pub inline fn fenceGpu() void {
    @"llvm.nvvm.membar.gl"();
}

/// System-scoped memory fence ordering prior memory operations across device and host peers.
pub inline fn fenceSys() void {
    @"llvm.nvvm.membar.sys"();
}

/// Non-coherent read-only cached global load.
pub inline fn ldg(comptime T: type, ptr: *addrspace(.global) const T) T {
    const align_i32: i32 = @intCast(@alignOf(T));
    return switch (T) {
        i8 => @"llvm.nvvm.ldg.global.i.i8.p1"(ptr, align_i32),
        u8 => @bitCast(@"llvm.nvvm.ldg.global.i.i8.p1"(@ptrCast(ptr), align_i32)),
        i16 => @"llvm.nvvm.ldg.global.i.i16.p1"(ptr, align_i32),
        u16 => @bitCast(@"llvm.nvvm.ldg.global.i.i16.p1"(@ptrCast(ptr), align_i32)),
        f16 => @bitCast(@"llvm.nvvm.ldg.global.i.i16.p1"(@ptrCast(ptr), align_i32)),
        Bf16 => .{ .bits = @bitCast(@"llvm.nvvm.ldg.global.i.i16.p1"(@ptrCast(ptr), align_i32)) },
        i32 => @"llvm.nvvm.ldg.global.i.i32.p1"(ptr, align_i32),
        u32 => @bitCast(@"llvm.nvvm.ldg.global.i.i32.p1"(@ptrCast(ptr), align_i32)),
        i64 => @"llvm.nvvm.ldg.global.i.i64.p1"(ptr, align_i32),
        u64 => @bitCast(@"llvm.nvvm.ldg.global.i.i64.p1"(@ptrCast(ptr), align_i32)),
        f32 => @"llvm.nvvm.ldg.global.f.f32.p1"(ptr, align_i32),
        f64 => @"llvm.nvvm.ldg.global.f.f64.p1"(ptr, align_i32),
        @Vector(2, i32) => @"llvm.nvvm.ldg.global.i.v2i32.p1"(ptr, align_i32),
        @Vector(2, u32) => @bitCast(@"llvm.nvvm.ldg.global.i.v2i32.p1"(@ptrCast(ptr), align_i32)),
        @Vector(4, i32) => @"llvm.nvvm.ldg.global.i.v4i32.p1"(ptr, align_i32),
        @Vector(4, u32) => @bitCast(@"llvm.nvvm.ldg.global.i.v4i32.p1"(@ptrCast(ptr), align_i32)),
        @Vector(2, f32) => @"llvm.nvvm.ldg.global.f.v2f32.p1"(ptr, align_i32),
        @Vector(4, f32) => @"llvm.nvvm.ldg.global.f.v4f32.p1"(ptr, align_i32),
        else => @compileError("atomic.ldg does not support type " ++ @typeName(T)),
    };
}
