const std = @import("std");

const CurrentContext = @import("context.zig").CurrentContext;
const Driver = @import("Driver.zig");
const c = Driver.c;
const Stream = @import("stream.zig").Stream;

pub const CaptureMode = enum(c_uint) {
    global = c.CU_STREAM_CAPTURE_MODE_GLOBAL,
    thread_local = c.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    relaxed = c.CU_STREAM_CAPTURE_MODE_RELAXED,
};

pub const Graph = struct {
    raw: c.CUgraph,

    /// RAII stream capture guard. Use `errdefer cap.abort();` so failed ops never leave
    /// the stream in capture mode.
    pub const Capture = struct {
        stream: Stream,
        active: bool = true,

        pub fn end(self: *Capture) Driver.Error!Graph {
            std.debug.assert(self.active);
            self.active = false;
            var raw_graph: c.CUgraph = null;
            try Driver.check(c.cuStreamEndCapture(self.stream.raw, &raw_graph));
            return .{ .raw = raw_graph };
        }

        pub fn abort(self: *Capture) void {
            if (!self.active) return;
            self.active = false;
            var raw_graph: c.CUgraph = null;
            if (c.cuStreamEndCapture(self.stream.raw, &raw_graph) == c.CUDA_SUCCESS and raw_graph != null) {
                _ = c.cuGraphDestroy(raw_graph);
            }
        }
    };

    /// Begins stream capture on `stream`.
    pub fn beginCapture(stream: Stream, mode: CaptureMode) Driver.Error!Capture {
        try Driver.check(c.cuStreamBeginCapture(stream.raw, @backingInt(mode)));
        return .{ .stream = stream };
    }

    pub fn deinit(self: Graph) void {
        if (self.raw == null) return;
        _ = c.cuGraphDestroy(self.raw);
    }

    pub fn instantiate(self: Graph, _: CurrentContext) Driver.Error!GraphExec {
        var raw_exec: c.CUgraphExec = null;
        try Driver.check(c.cuGraphInstantiate(&raw_exec, self.raw, 0));
        return .{ .raw = raw_exec };
    }
};

pub const GraphExec = struct {
    raw: c.CUgraphExec,

    pub const UpdateResult = enum {
        success,
        topology_changed,
        node_type_changed,
        function_changed,
        parameters_changed,
        not_supported,
        unsupported_function_change,
        attributes_changed,
    };

    pub fn deinit(self: GraphExec) void {
        if (self.raw == null) return;
        _ = c.cuGraphExecDestroy(self.raw);
    }

    pub fn launch(self: GraphExec, stream: Stream) Driver.Error!void {
        try Driver.check(c.cuGraphLaunch(self.raw, stream.raw));
    }

    pub fn update(self: GraphExec, graph: Graph) Driver.Error!UpdateResult {
        var info = std.mem.zeroes(c.CUgraphExecUpdateResultInfo);
        const res = c.cuGraphExecUpdate(self.raw, graph.raw, &info);
        if (res != c.CUDA_SUCCESS and res != c.CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE) {
            try Driver.check(res);
            unreachable;
        }
        return switch (info.result) {
            c.CU_GRAPH_EXEC_UPDATE_SUCCESS => .success,
            c.CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED => .topology_changed,
            c.CU_GRAPH_EXEC_UPDATE_ERROR_NODE_TYPE_CHANGED => .node_type_changed,
            c.CU_GRAPH_EXEC_UPDATE_ERROR_FUNCTION_CHANGED => .function_changed,
            c.CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED => .parameters_changed,
            c.CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED => .not_supported,
            c.CU_GRAPH_EXEC_UPDATE_ERROR_UNSUPPORTED_FUNCTION_CHANGE => .unsupported_function_change,
            c.CU_GRAPH_EXEC_UPDATE_ERROR_ATTRIBUTES_CHANGED => .attributes_changed,
            else => Driver.Error.UnknownCudaError,
        };
    }
};
