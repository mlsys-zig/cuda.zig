const std = @import("std");
const builtin = @import("builtin");

const abi = @import("abi");

const CurrentContext = @import("context.zig").CurrentContext;
const Driver = @import("Driver.zig");
const c = Driver.c;
const Stream = @import("stream.zig").Stream;

pub const LaunchConfig = struct {
    grid: abi.Dim3,
    block: abi.Dim3,
    shared_mem_bytes: u32 = 0,
    /// Enables Hopper+ (`sm_90+`) Programmatic Dependent Launch stream serialization.
    /// No-op on pre-`sm_90` GPUs; uses `cuLaunchKernelEx` when true.
    programmatic_serialization: bool = false,
    /// Optional thread block cluster dimensions (`sm_90+`). Uses `cuLaunchKernelEx` when non-null.
    cluster_dim: ?abi.Dim3 = null,
};

fn assertKernelSpec(comptime Spec: type) void {
    if (comptime !abi.kernel.isSpec(Spec)) {
        @compileError("Module.getKernel expects a `cuda.abi.kernel.Spec(...)` type, got '" ++ @typeName(Spec) ++ "'");
    }
}

fn SpecParams(comptime Spec: type) type {
    assertKernelSpec(Spec);
    return Spec.Params;
}

pub const Module = struct {
    raw: c.CUmodule,

    pub fn loadCubin(_: CurrentContext, cubin: []const u8) Driver.Error!Module {
        if (cubin.len == 0) return Driver.Error.InvalidImage;
        var raw_mod: c.CUmodule = null;
        try Driver.check(c.cuModuleLoadData(&raw_mod, cubin.ptr));
        return .{ .raw = raw_mod };
    }

    pub fn unload(self: Module, _: CurrentContext) void {
        if (self.raw == null) return;
        _ = c.cuModuleUnload(self.raw);
    }

    pub fn getKernel(
        self: Module,
        ctx: CurrentContext,
        comptime Spec: type,
    ) Driver.Error!Kernel(SpecParams(Spec)) {
        var raw_fn: c.CUfunction = null;
        try Driver.check(c.cuModuleGetFunction(&raw_fn, self.raw, Spec.name.ptr));
        const kernel = Kernel(Spec.Params){ .raw = raw_fn };
        if (Spec.max_dynamic_smem_bytes) |smem| {
            try kernel.setMaxDynamicSharedBytes(ctx, smem);
        }
        return kernel;
    }
};

pub fn Kernel(comptime Params: type) type {
    abi.kernel.assertParams(Params);
    return struct {
        const Self = @This();

        raw: c.CUfunction,

        /// Required when `shared_mem_bytes > 49152` on Ampere (`sm_86`).
        pub fn setMaxDynamicSharedBytes(self: Self, _: CurrentContext, bytes: u32) Driver.Error!void {
            const val = std.math.cast(c_int, bytes) orelse return Driver.Error.InvalidValue;
            try Driver.check(c.cuFuncSetAttribute(
                self.raw,
                c.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                val,
            ));
        }

        pub fn maxActiveBlocksPerSm(
            self: Self,
            _: CurrentContext,
            block_threads: u32,
            dynamic_smem_bytes: usize,
        ) Driver.Error!u32 {
            const threads = std.math.cast(c_int, block_threads) orelse return Driver.Error.InvalidValue;
            var num_blocks: c_int = 0;
            try Driver.check(c.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &num_blocks,
                self.raw,
                threads,
                dynamic_smem_bytes,
            ));
            return @intCast(num_blocks);
        }

        pub fn launch(
            self: Self,
            stream: Stream,
            cfg: LaunchConfig,
            params: Params,
        ) Driver.Error!void {
            if (comptime builtin.mode.runtimeSafety()) {
                var stream_ctx: c.CUcontext = null;
                var cur_ctx: c.CUcontext = null;
                if (c.cuStreamGetCtx(stream.raw, &stream_ctx) == c.CUDA_SUCCESS and
                    c.cuCtxGetCurrent(&cur_ctx) == c.CUDA_SUCCESS and
                    cur_ctx != null)
                {
                    std.debug.assert(stream_ctx == cur_ctx);
                }
            }
            if (!cfg.programmatic_serialization and cfg.cluster_dim == null) {
                if (Params == void) {
                    try Driver.check(c.cuLaunchKernel(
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
                    var args = [1]?*anyopaque{@ptrCast(&p)};
                    try Driver.check(c.cuLaunchKernel(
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
                return;
            }

            var attrs: [2]c.CUlaunchAttribute = undefined;
            var num_attrs: c_uint = 0;
            if (cfg.programmatic_serialization) {
                attrs[num_attrs] = std.mem.zeroes(c.CUlaunchAttribute);
                attrs[num_attrs].id = c.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
                attrs[num_attrs].value.programmaticStreamSerializationAllowed = 1;
                num_attrs += 1;
            }
            if (cfg.cluster_dim) |cluster| {
                attrs[num_attrs] = std.mem.zeroes(c.CUlaunchAttribute);
                attrs[num_attrs].id = c.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
                attrs[num_attrs].value.clusterDim = .{
                    .x = cluster.x,
                    .y = cluster.y,
                    .z = cluster.z,
                };
                num_attrs += 1;
            }
            var launch_cfg = c.CUlaunchConfig{
                .gridDimX = cfg.grid.x,
                .gridDimY = cfg.grid.y,
                .gridDimZ = cfg.grid.z,
                .blockDimX = cfg.block.x,
                .blockDimY = cfg.block.y,
                .blockDimZ = cfg.block.z,
                .sharedMemBytes = cfg.shared_mem_bytes,
                .hStream = stream.raw,
                .attrs = &attrs,
                .numAttrs = num_attrs,
            };
            if (Params == void) {
                try Driver.check(c.cuLaunchKernelEx(&launch_cfg, self.raw, null, null));
            } else {
                var p = params;
                var args = [1]?*anyopaque{@ptrCast(&p)};
                try Driver.check(c.cuLaunchKernelEx(&launch_cfg, self.raw, &args, null));
            }
        }
    };
}
