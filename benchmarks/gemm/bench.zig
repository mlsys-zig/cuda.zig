const std = @import("std");

const cuda = @import("cuda");
const gemm_tiled = @import("gemm_tiled");

const BenchState = struct {
    ctx: cuda.host.CurrentContext,
    mod: cuda.host.Module,
    kernel: gemm_tiled.PreparedKernel,
};

const SpinLock = struct {
    locked: std.atomic.Value(bool) = .init(false),

    fn lock(self: *SpinLock) void {
        while (self.locked.swap(true, .acquire)) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *SpinLock) void {
        self.locked.store(false, .release);
    }
};

const BenchLifecycle = struct {
    lock: SpinLock = .{},
    state: ?BenchState = null,

    fn ensureReady(self: *BenchLifecycle) !BenchState {
        self.lock.lock();
        defer self.lock.unlock();

        const ctx = try cuda.host.Context.current();
        if (self.state) |s| {
            if (s.ctx.raw != ctx.raw) return error.ContextMismatch;
            return s;
        }

        const cubin = @embedFile("gemm_tiled.cubin");
        const mod = try cuda.host.Module.loadCubin(ctx, cubin);
        errdefer mod.unload(ctx);
        const kernel = try gemm_tiled.PreparedKernel.init(mod);
        const s = BenchState{
            .ctx = ctx,
            .mod = mod,
            .kernel = kernel,
        };
        self.state = s;
        return s;
    }
};

var g_lifecycle = BenchLifecycle{};

/// C-ABI zero-copy entry point for PyTorch benchmarking on the active CUDA stream.
/// Never destroys PyTorch's borrowed stream or context.
export fn cuda_zig_gemm_tn_f16(
    a_ptr: cuda.abi.GlobalConstPtr(f16),
    b_ptr: cuda.abi.GlobalConstPtr(f16),
    c_ptr: cuda.abi.GlobalPtr(f16),
    m: u32,
    n: u32,
    k: u32,
    raw_stream: ?*anyopaque,
) callconv(.c) c_int {
    const stream = cuda.host.Stream.fromRaw(raw_stream);
    const state = g_lifecycle.ensureReady() catch return -1;
    state.kernel.launch(stream, a_ptr, b_ptr, c_ptr, m, n, k) catch return -1;
    return 0;
}
