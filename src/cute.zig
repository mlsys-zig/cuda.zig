const algebra = @import("cute/algebra.zig");
pub const coalesce = algebra.coalesce;
pub const compose = algebra.compose;
pub const logicalDivide = algebra.logicalDivide;
pub const zippedDivide = algebra.zippedDivide;
pub const localTile = algebra.localTile;
pub const localPartition = algebra.localPartition;
pub const upcast = algebra.upcast;
pub const downcast = algebra.downcast;
const composed_layout = @import("cute/composed_layout.zig");
pub const ComposedLayout = composed_layout.ComposedLayout;
pub const makeComposedLayout = composed_layout.makeComposedLayout;
const int = @import("cute/int.zig");
pub const Int = int.Int;
pub const intVal = int.intVal;
pub const All = int.All;
pub const all = int.all;
const layout = @import("cute/layout.zig");
pub const Layout = layout.Layout;
pub const StaticLayout = layout.StaticLayout;
pub const StaticRowMajor = layout.StaticRowMajor;
pub const StaticColMajor = layout.StaticColMajor;
pub const makeLayout = layout.makeLayout;
pub const makeRowMajor = layout.makeRowMajor;
pub const makeColMajor = layout.makeColMajor;
const smem = @import("cute/smem.zig");
pub const SmemAllocator = smem.SmemAllocator;
pub const SmemSlot = smem.SmemSlot;
const swizzle = @import("cute/swizzle.zig");
pub const Swizzle = swizzle.Swizzle;
const tensor = @import("cute/tensor.zig");
pub const Tensor = tensor.Tensor;
pub const makeTensor = tensor.makeTensor;

pub const traits = struct {
    pub const isInt = int.isIntType;
    pub const isLayout = layout.isLayoutType;
    pub const isComposedLayout = composed_layout.isComposedLayout;
    pub const isTensor = tensor.isTensorType;

    pub fn InnerLayout(comptime L: type) type {
        return if (isComposedLayout(L)) L.InnerType else L;
    }
};

test {
    _ = int;
    _ = layout;
    _ = algebra;
    _ = swizzle;
    _ = smem;
    _ = composed_layout;
    _ = tensor;
}
