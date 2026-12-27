const std = @import("std");

pub const c = @import("cuda_c");

const Driver = @This();

const log = std.log.scoped(.cuda);

comptime {
    if (@sizeOf(c.CUdeviceptr) != @sizeOf(u64) or @alignOf(c.CUdeviceptr) != @alignOf(u64)) {
        @compileError("CUdeviceptr must match u64 layout");
    }
}

pub const Error = error{
    LengthMismatch,
    InvalidValue,
    OutOfMemory,
    NotInitialized,
    Deinitialized,
    NoDevice,
    InvalidDevice,
    InvalidImage,
    InvalidContext,
    NoBinaryForGpu,
    InvalidPtx,
    InvalidHandle,
    NotFound,
    NotReady,
    IllegalAddress,
    LaunchOutOfResources,
    IllegalInstruction,
    MisalignedAddress,
    InvalidAddressSpace,
    LaunchFailed,
    UnknownCudaError,
};

pub fn errorName(res: c.CUresult) ?[:0]const u8 {
    var p: [*c]const u8 = null;
    if (c.cuGetErrorName(res, &p) != c.CUDA_SUCCESS) return null;
    return if (p) |ptr| std.mem.span(ptr) else null;
}

pub fn errorString(res: c.CUresult) ?[:0]const u8 {
    var p: [*c]const u8 = null;
    if (c.cuGetErrorString(res, &p) != c.CUDA_SUCCESS) return null;
    return if (p) |ptr| std.mem.span(ptr) else null;
}

pub inline fn check(res: c.CUresult) Error!void {
    if (res == c.CUDA_SUCCESS) return else {
        @branchHint(.cold);
        return mapError(res);
    }
}

fn mapError(res: c.CUresult) Error {
    @branchHint(.cold);
    return switch (res) {
        c.CUDA_SUCCESS => unreachable,
        c.CUDA_ERROR_INVALID_VALUE => Error.InvalidValue,
        c.CUDA_ERROR_OUT_OF_MEMORY => Error.OutOfMemory,
        c.CUDA_ERROR_NOT_INITIALIZED => Error.NotInitialized,
        c.CUDA_ERROR_DEINITIALIZED => Error.Deinitialized,
        c.CUDA_ERROR_NO_DEVICE => Error.NoDevice,
        c.CUDA_ERROR_INVALID_DEVICE => Error.InvalidDevice,
        c.CUDA_ERROR_INVALID_IMAGE => Error.InvalidImage,
        c.CUDA_ERROR_INVALID_CONTEXT => Error.InvalidContext,
        c.CUDA_ERROR_NO_BINARY_FOR_GPU => Error.NoBinaryForGpu,
        c.CUDA_ERROR_INVALID_PTX => Error.InvalidPtx,
        c.CUDA_ERROR_INVALID_HANDLE => Error.InvalidHandle,
        c.CUDA_ERROR_NOT_FOUND => Error.NotFound,
        c.CUDA_ERROR_NOT_READY => Error.NotReady,
        c.CUDA_ERROR_ILLEGAL_ADDRESS => Error.IllegalAddress,
        c.CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES => Error.LaunchOutOfResources,
        c.CUDA_ERROR_ILLEGAL_INSTRUCTION => Error.IllegalInstruction,
        c.CUDA_ERROR_MISALIGNED_ADDRESS => Error.MisalignedAddress,
        c.CUDA_ERROR_INVALID_ADDRESS_SPACE => Error.InvalidAddressSpace,
        c.CUDA_ERROR_LAUNCH_FAILED => Error.LaunchFailed,
        else => {
            const name_str: []const u8 = errorName(res) orelse "unknown";
            const desc_str: []const u8 = errorString(res) orelse "no description";
            log.err("unexpected CUDA error ({d}): {s} - {s}", .{
                res,
                name_str,
                desc_str,
            });
            return Error.UnknownCudaError;
        },
    };
}

/// Initializes the CUDA driver API for the current process (idempotent and thread-safe).
/// Returns a zero-sized capability token proving `cuInit(0)` succeeded.
pub fn init() Error!Driver {
    try check(c.cuInit(0));
    return .{};
}

pub fn deviceCount(_: Driver) Error!u32 {
    var count: c_int = 0;
    try check(c.cuDeviceGetCount(&count));
    return @intCast(count);
}
