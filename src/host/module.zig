const std = @import("std");

const abi = @import("../abi.zig");
const Context = @import("context.zig").Context;
const drv = @import("driver.zig");
const Stream = @import("stream.zig").Stream;

pub const LaunchConfig = struct {
    grid: abi.Dim3,
    block: abi.Dim3,
    shared_mem_bytes: u32 = 0,
};

fn assertKernelSpec(comptime Spec: type) void {
    if (comptime !abi.kernel.isSpec(Spec)) {
        @compileError("Module.getKernel expects a `cuda.abi.kernel.Spec(...)` type, got '" ++ @typeName(Spec) ++ "'");
    }
}

fn specParams(comptime Spec: type) type {
    assertKernelSpec(Spec);
    return Spec.Params;
}

pub const Module = struct {
    raw: drv.CUmodule,

    pub fn loadCubin(ctx: Context, cubin: []const u8) drv.Error!Module {
        if (cubin.len == 0) return drv.Error.InvalidImage;
        try ctx.bindToThread();
        var raw_mod: drv.CUmodule = null;
        try ctx.driver.check(ctx.driver.vt.cuModuleLoadData(&raw_mod, cubin.ptr));
        return .{ .raw = raw_mod };
    }

    pub fn unload(self: Module, ctx: Context) void {
        if (self.raw == null) return;
        ctx.bindToThread() catch return;
        _ = ctx.driver.vt.cuModuleUnload(self.raw);
    }

    pub fn getKernel(
        self: Module,
        ctx: Context,
        comptime Spec: type,
    ) drv.Error!Kernel(specParams(Spec)) {
        assertKernelSpec(Spec);
        try ctx.bindToThread();
        var raw_fn: drv.CUfunction = null;
        try ctx.driver.check(ctx.driver.vt.cuModuleGetFunction(&raw_fn, self.raw, Spec.name.ptr));
        const kernel: Kernel(Spec.Params) = .{ .raw = raw_fn };
        if (Spec.max_dynamic_smem_bytes) |smem| {
            try kernel.setMaxDynamicSharedBytes(ctx, smem);
        }
        return kernel;
    }
};

const FuncAttribute = enum(c_int) {
    max_dynamic_shared_size_bytes = 8,
};

pub fn Kernel(comptime Params: type) type {
    abi.kernel.assertParams(Params);
    return struct {
        const Self = @This();

        raw: drv.CUfunction,

        /// Required when `shared_mem_bytes > 49152` on Ampere (`sm_86`).
        pub fn setMaxDynamicSharedBytes(self: Self, ctx: Context, bytes: u32) drv.Error!void {
            const val = std.math.cast(c_int, bytes) orelse return drv.Error.InvalidValue;
            try ctx.bindToThread();
            try ctx.driver.check(ctx.driver.vt.cuFuncSetAttribute(
                self.raw,
                @backingInt(FuncAttribute.max_dynamic_shared_size_bytes),
                val,
            ));
        }

        pub fn launch(
            self: Self,
            ctx: Context,
            stream: Stream,
            cfg: LaunchConfig,
            params: Params,
        ) drv.Error!void {
            try ctx.bindToThread();
            if (Params == void) {
                try ctx.driver.check(ctx.driver.vt.cuLaunchKernel(
                    self.raw,
                    cfg.grid.x,
                    cfg.grid.y,
                    cfg.grid.z,
                    cfg.block.x,
                    cfg.block.y,
                    cfg.block.z,
                    cfg.shared_mem_bytes,
                    stream.raw,
                    null,
                    null,
                ));
            } else {
                var p = params;
                var args = [1]*anyopaque{@ptrCast(&p)};
                try ctx.driver.check(ctx.driver.vt.cuLaunchKernel(
                    self.raw,
                    cfg.grid.x,
                    cfg.grid.y,
                    cfg.grid.z,
                    cfg.block.x,
                    cfg.block.y,
                    cfg.block.z,
                    cfg.shared_mem_bytes,
                    stream.raw,
                    &args,
                    null,
                ));
            }
        }
    };
}
