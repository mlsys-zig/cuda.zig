const std = @import("std");

pub const Arch = enum {
    sm_80,
    sm_86,
    sm_89,
    sm_90,
};

pub const DeviceTargetOptions = struct {
    arch: Arch,
    ptx_feature: ?[]const u8 = null,
    optimize: std.builtin.OptimizeMode = .ReleaseFast,
    strip: bool = true,
    verbose: bool = false,
};

pub const CubinOptions = struct {
    name: []const u8,
    root_source_file: std.Build.LazyPath,
    imports: []const std.Build.Module.Import = &.{},
};

pub const CubinArtifact = struct {
    name: []const u8,
    ptx: std.Build.LazyPath,
    cubin: std.Build.LazyPath,

    /// Exposes `@embedFile("<name>.cubin")` on `host_mod`.
    pub fn embed(self: CubinArtifact, host_mod: *std.Build.Module) void {
        host_mod.addAnonymousImport(host_mod.owner.fmt("{s}.cubin", .{self.name}), .{
            .root_source_file = self.cubin,
        });
    }

    pub fn addSassDump(self: CubinArtifact, b: *std.Build) *std.Build.Step.Run {
        const dump = b.addSystemCommand(&.{ "cuobjdump", "--dump-sass" });
        dump.addFileArg(self.cubin);
        return dump;
    }
};

pub const DeviceTarget = struct {
    b: *std.Build,
    arch: Arch,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    verbose: bool,
    cuda_module: *std.Build.Module,

    pub fn init(b: *std.Build, cuda_dep: *std.Build.Dependency, opts: DeviceTargetOptions) DeviceTarget {
        return initRoot(
            b,
            cuda_dep.path("src/root.zig"),
            cuda_dep.module("abi"),
            cuda_dep.module("cute"),
            opts,
        );
    }

    fn validatePtxFeature(ptx: []const u8) void {
        if (!std.mem.startsWith(u8, ptx, "ptx") or ptx.len <= "ptx".len) {
            std.debug.panic("invalid ptx_feature '{s}': expected a single bare ptxNN tag (e.g. \"ptx80\")", .{ptx});
        }
        for (ptx["ptx".len..]) |ch| {
            if (ch < '0' or ch > '9') {
                std.debug.panic("invalid ptx_feature '{s}': expected a single bare ptxNN tag (e.g. \"ptx80\")", .{ptx});
            }
        }
    }

    fn initRoot(
        b: *std.Build,
        cuda_root: std.Build.LazyPath,
        abi_mod: *std.Build.Module,
        cute_mod: *std.Build.Module,
        opts: DeviceTargetOptions,
    ) DeviceTarget {
        const cpu_features = if (opts.ptx_feature) |ptx| blk: {
            validatePtxFeature(ptx);
            break :blk b.fmt("{s}+{s}", .{ @tagName(opts.arch), ptx });
        } else @tagName(opts.arch);

        const query = std.Target.Query.parse(.{
            .arch_os_abi = "nvptx64-cuda-none",
            .cpu_features = cpu_features,
        }) catch |err| std.debug.panic(
            "invalid nvptx64 target query '{s}': {s}",
            .{ cpu_features, @errorName(err) },
        );
        const dev_target = b.resolveTargetQuery(query);

        const cuda_mod = b.createModule(.{
            .root_source_file = cuda_root,
            .target = dev_target,
            .optimize = opts.optimize,
            .strip = opts.strip,
            .link_libc = false,
        });
        cuda_mod.addImport("abi", abi_mod);
        cuda_mod.addImport("cute", cute_mod);

        return .{
            .b = b,
            .arch = opts.arch,
            .target = dev_target,
            .optimize = opts.optimize,
            .strip = opts.strip,
            .verbose = opts.verbose,
            .cuda_module = cuda_mod,
        };
    }

    pub fn createModule(self: DeviceTarget, root_source_file: std.Build.LazyPath) *std.Build.Module {
        const mod = self.b.createModule(.{
            .root_source_file = root_source_file,
            .target = self.target,
            .optimize = self.optimize,
            .strip = self.strip,
        });
        mod.addImport("cuda", self.cuda_module);
        return mod;
    }

    pub fn addCubin(self: DeviceTarget, opts: CubinOptions) CubinArtifact {
        const b = self.b;

        const root_mod = self.createModule(opts.root_source_file);
        for (opts.imports) |imp| {
            root_mod.addImport(imp.name, imp.module);
        }

        const obj = b.addObject(.{
            .name = opts.name,
            .root_module = root_mod,
        });
        const ptx = obj.getEmittedAsm();

        const ptxas = b.addSystemCommand(&.{
            "ptxas",
            b.fmt("-arch={s}", .{@tagName(self.arch)}),
        });
        if (self.verbose) ptxas.addArg("-v");
        ptxas.addFileArg(ptx);
        ptxas.addArg("-o");
        const cubin = ptxas.addOutputFileArg(b.fmt("{s}.cubin", .{opts.name}));

        return .{
            .name = opts.name,
            .ptx = ptx,
            .cubin = cubin,
        };
    }

    pub fn embedCubin(self: DeviceTarget, host_mod: *std.Build.Module, opts: CubinOptions) CubinArtifact {
        const artifact = self.addCubin(opts);
        artifact.embed(host_mod);
        return artifact;
    }
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const abi_mod = b.addModule("abi", .{
        .root_source_file = b.path("src/abi.zig"),
    });

    const cute_mod = b.addModule("cute", .{
        .root_source_file = b.path("src/cute.zig"),
    });

    const cuda_home = b.option([]const u8, "cuda-home", "Path to CUDA toolkit") orelse "/usr/local/cuda";

    const cuda_c = b.addTranslateC(.{
        .root_source_file = .{ .cwd_relative = b.fmt("{s}/include/cuda.h", .{cuda_home}) },
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    cuda_c.addIncludePath(.{ .cwd_relative = b.fmt("{s}/include", .{cuda_home}) });
    const cuda_c_mod = cuda_c.createModule();
    const cuda_stubs = std.Build.LazyPath{ .cwd_relative = b.fmt("{s}/lib64/stubs", .{cuda_home}) };

    const host_mod = b.addModule("host", .{
        .root_source_file = b.path("src/host.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    host_mod.addImport("abi", abi_mod);
    host_mod.addImport("cuda_c", cuda_c_mod);
    host_mod.addLibraryPath(cuda_stubs);
    host_mod.linkSystemLibrary("cuda", .{});

    const cuda_mod = b.addModule("cuda", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    cuda_mod.addImport("abi", abi_mod);
    cuda_mod.addImport("cute", cute_mod);
    cuda_mod.addImport("host", host_mod);

    const test_step = b.step("test", "Run unit and GPU tests");
    test_step.dependOn(addUnitTests(b, abi_mod, cute_mod, cuda_c_mod, target, optimize));
    test_step.dependOn(addGpuTests(b, cuda_mod, abi_mod, cute_mod, target, optimize));
}

fn addUnitTests(
    b: *std.Build,
    abi_mod: *std.Build.Module,
    cute_mod: *std.Build.Module,
    cuda_c_mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Step {
    const abi_tests = b.addTest(.{
        .name = "abi-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/abi.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = false,
        }),
    });

    const cute_tests = b.addTest(.{
        .name = "cute-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/cute.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = false,
        }),
    });

    const host_test_mod = b.createModule(.{
        .root_source_file = b.path("src/host.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    host_test_mod.addImport("abi", abi_mod);
    host_test_mod.addImport("cuda_c", cuda_c_mod);
    const host_tests = b.addTest(.{
        .name = "host-tests",
        .root_module = host_test_mod,
    });

    const device_test_mod = b.createModule(.{
        .root_source_file = b.path("src/device.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = false,
    });
    device_test_mod.addImport("abi", abi_mod);
    device_test_mod.addImport("cute", cute_mod);
    const device_tests = b.addTest(.{
        .name = "device-tests",
        .root_module = device_test_mod,
    });

    const unit_step = b.step("test-unit", "Run host unit tests");
    unit_step.dependOn(&b.addRunArtifact(abi_tests).step);
    unit_step.dependOn(&b.addRunArtifact(cute_tests).step);
    unit_step.dependOn(&b.addRunArtifact(host_tests).step);
    unit_step.dependOn(&b.addRunArtifact(device_tests).step);
    return unit_step;
}

fn addGpuTests(
    b: *std.Build,
    cuda_mod: *std.Build.Module,
    abi_mod: *std.Build.Module,
    cute_mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Step {
    const arch = b.option(Arch, "cuda-arch", "Target CUDA SM for GPU tests") orelse .sm_80;
    const ptx_feature = b.option([]const u8, "cuda-ptx", "PTX ISA feature (e.g. ptx80, ptx87)") orelse "ptx80";
    const ptxas_verbose = b.option(bool, "ptxas-verbose", "Pass -v to ptxas") orelse false;
    const nv = DeviceTarget.initRoot(b, b.path("src/root.zig"), abi_mod, cute_mod, .{
        .arch = arch,
        .ptx_feature = ptx_feature,
        .verbose = ptxas_verbose,
    });

    const gemm_mod = b.createModule(.{
        .root_source_file = b.path("tests/gemm.zig"),
        .target = target,
        .optimize = optimize,
    });
    gemm_mod.addImport("cuda", cuda_mod);
    const gemm_cubin = nv.embedCubin(gemm_mod, .{
        .name = "gemm",
        .root_source_file = b.path("tests/gemm.zig"),
    });
    b.step("sass-gemm", "Dump SASS for gemm test").dependOn(&gemm_cubin.addSassDump(b).step);

    const gemm_tests = b.addTest(.{
        .name = "gemm-test",
        .root_module = gemm_mod,
    });

    const gemm_tiled_mod = b.createModule(.{
        .root_source_file = b.path("tests/gemm_tiled.zig"),
        .target = target,
        .optimize = optimize,
    });
    gemm_tiled_mod.addImport("cuda", cuda_mod);
    const gemm_tiled_cubin = nv.embedCubin(gemm_tiled_mod, .{
        .name = "gemm_tiled",
        .root_source_file = b.path("tests/gemm_tiled.zig"),
    });
    b.step("sass-gemm-tiled", "Dump SASS for gemm_tiled reference kernel").dependOn(&gemm_tiled_cubin.addSassDump(b).step);

    const gemm_tiled_tests = b.addTest(.{
        .name = "gemm-tiled-test",
        .root_module = gemm_tiled_mod,
    });

    const runtime_mod = b.createModule(.{
        .root_source_file = b.path("tests/runtime.zig"),
        .target = target,
        .optimize = optimize,
    });
    runtime_mod.addImport("cuda", cuda_mod);
    const runtime_tests = b.addTest(.{
        .name = "runtime-test",
        .root_module = runtime_mod,
    });

    const bench_mod = b.createModule(.{
        .root_source_file = b.path("benchmarks/gemm/bench.zig"),
        .target = target,
        .optimize = .ReleaseFast,
    });
    bench_mod.addImport("cuda", cuda_mod);
    bench_mod.addImport("gemm_tiled", gemm_tiled_mod);
    gemm_tiled_cubin.embed(bench_mod);

    const bench_lib = b.addLibrary(.{
        .name = "gemm_bench",
        .linkage = .dynamic,
        .root_module = bench_mod,
    });
    const install_bench = b.addInstallArtifact(bench_lib, .{});
    b.step("bench-gemm", "Build libgemm_bench.so for PyTorch cuBLAS benchmark").dependOn(&install_bench.step);

    const gpu_step = b.step("test-gpu", "Run GPU tests");
    gpu_step.dependOn(&b.addRunArtifact(runtime_tests).step);
    gpu_step.dependOn(&b.addRunArtifact(gemm_tests).step);
    gpu_step.dependOn(&b.addRunArtifact(gemm_tiled_tests).step);
    return gpu_step;
}
