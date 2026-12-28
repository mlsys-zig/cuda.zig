const std = @import("std");

inline fn rneShiftRight(val: u32, shift: u5) u32 {
    const q = val >> shift;
    const rem_mask = (@as(u32, 1) << shift) - 1;
    const rem = val & rem_mask;
    const half = @as(u32, 1) << (shift - 1);
    const round_up = @intFromBool(rem > half or (rem == half and (q & 1) != 0));
    return q + round_up;
}

/// IEEE 754 bfloat16 (1 sign, 8 exponent, 7 mantissa).
pub const Bf16 = extern struct {
    bits: u16,

    pub inline fn toF32(self: Bf16) f32 {
        return @bitCast(@as(u32, self.bits) << 16);
    }

    pub inline fn fromF32(x: f32) Bf16 {
        const raw: u32 = @bitCast(x);
        if ((raw & 0x7FFF_FFFF) > 0x7F80_0000) {
            return .{ .bits = @truncate((raw >> 16) | 0x0040) };
        }
        const bias = 0x7FFF + ((raw >> 16) & 1);
        return .{ .bits = @truncate((raw + bias) >> 16) };
    }
};

/// IEEE-style FP8 E5M2 (1 sign, 5 exponent, 2 mantissa):
/// - Infinity: all-ones exponent with zero mantissa (`0x7C` / `0xFC`).
/// - NaN: all-ones exponent with non-zero mantissa.
pub const Fp8E5M2 = extern struct {
    bits: u8,

    pub inline fn toF32(self: Fp8E5M2) f32 {
        const raw: u32 = self.bits;
        const sign = (raw >> 7) << 31;
        const exp = (raw >> 2) & 0x1F;
        const mant = raw & 0x03;

        if (exp == 0) {
            if (mant == 0) return @bitCast(sign);
            const shift: u5 = @intCast(@clz(mant) - 29);
            return @bitCast(sign | ((113 - @as(u32, shift)) << 23) | (((mant << shift) & 0x03) << 21));
        }
        if (exp == 0x1F) return @bitCast(sign | (0xFF << 23) | (mant << 21));
        return @bitCast(sign | ((exp + 112) << 23) | (mant << 21));
    }

    pub inline fn fromF32(x: f32) Fp8E5M2 {
        const raw: u32 = @bitCast(x);
        const sign: u8 = @intCast((raw >> 31) << 7);
        const exp: i32 = @intCast((raw >> 23) & 0xFF);
        const mant = raw & 0x7F_FFFF;

        if (exp == 0xFF) return .{ .bits = sign | if (mant == 0) @as(u8, 0x7C) else 0x7E };
        if (exp == 0) return .{ .bits = sign };

        const dst_exp = exp - 112;
        if (dst_exp <= 0) {
            const shift = 21 + (1 - dst_exp);
            if (shift >= 25) return .{ .bits = sign };
            return .{ .bits = sign | @as(u8, @intCast(rneShiftRight((1 << 23) | mant, @intCast(shift)))) };
        }

        var out_mant = rneShiftRight(mant, 21);
        var out_exp = dst_exp;
        if (out_mant > 0x03) {
            out_mant = 0;
            out_exp += 1;
        }
        if (out_exp >= 0x1F) return .{ .bits = sign | 0x7C };
        return .{ .bits = sign | @as(u8, @intCast((@as(u32, @intCast(out_exp)) << 2) | out_mant)) };
    }
};

/// OCP FP8 E4M3FN (1 sign, 4 exponent, 3 mantissa):
/// - No Infinity.
/// - NaN: all-ones exponent and all-ones mantissa (`0x7F` / `0xFF`).
/// - Saturating encode: overflow and `±Inf` clamp to `±448.0` (`0x7E` / `0xFE`).
pub const Fp8E4M3 = extern struct {
    bits: u8,

    pub inline fn toF32(self: Fp8E4M3) f32 {
        const raw: u32 = self.bits;
        const sign = (raw >> 7) << 31;
        const exp = (raw >> 3) & 0x0F;
        const mant = raw & 0x07;

        if (exp == 0) {
            if (mant == 0) return @bitCast(sign);
            const shift: u5 = @intCast(@clz(mant) - 28);
            return @bitCast(sign | ((121 - @as(u32, shift)) << 23) | (((mant << shift) & 0x07) << 20));
        }
        if (exp == 0x0F and mant == 0x07) return @bitCast(sign | 0x7FC0_0000);
        return @bitCast(sign | ((exp + 120) << 23) | (mant << 20));
    }

    pub inline fn fromF32(x: f32) Fp8E4M3 {
        const raw: u32 = @bitCast(x);
        const sign: u8 = @intCast((raw >> 31) << 7);
        const exp: i32 = @intCast((raw >> 23) & 0xFF);
        const mant = raw & 0x7F_FFFF;

        if (exp == 0xFF) return .{ .bits = sign | if (mant == 0) @as(u8, 0x7E) else 0x7F };
        if (exp == 0) return .{ .bits = sign };

        const dst_exp = exp - 120;
        if (dst_exp <= 0) {
            const shift = 20 + (1 - dst_exp);
            if (shift >= 25) return .{ .bits = sign };
            return .{ .bits = sign | @as(u8, @intCast(rneShiftRight((1 << 23) | mant, @intCast(shift)))) };
        }

        var out_mant = rneShiftRight(mant, 20);
        var out_exp = dst_exp;
        if (out_mant > 0x07) {
            out_mant = 0;
            out_exp += 1;
        }
        if (out_exp > 0x0F or (out_exp == 0x0F and out_mant == 0x07)) return .{ .bits = sign | 0x7E };
        return .{ .bits = sign | @as(u8, @intCast((@as(u32, @intCast(out_exp)) << 3) | out_mant)) };
    }
};

/// Packed pair of OCP E2M1 values.
pub const Fp4x2E2M1 = packed struct(u8) {
    first: u4,
    second: u4,

    const lut: [16]f32 = .{
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };

    pub inline fn toF32x2(self: Fp4x2E2M1) @Vector(2, f32) {
        return .{ lut[self.first], lut[self.second] };
    }
};

comptime {
    if (@sizeOf(Bf16) != 2 or @alignOf(Bf16) != 2) @compileError("Bf16 must be 2-byte sized and aligned");
    if (@sizeOf(Fp8E5M2) != 1 or @alignOf(Fp8E5M2) != 1) @compileError("Fp8E5M2 must be 1-byte sized and aligned");
    if (@sizeOf(Fp8E4M3) != 1 or @alignOf(Fp8E4M3) != 1) @compileError("Fp8E4M3 must be 1-byte sized and aligned");
    if (@sizeOf(Fp4x2E2M1) != 1 or @alignOf(Fp4x2E2M1) != 1) @compileError("Fp4x2E2M1 must be 1-byte sized and aligned");
}

test "Bf16 signed zero and normal round-trip" {
    const pos_zero = Bf16.fromF32(0.0);
    const neg_zero = Bf16.fromF32(-0.0);
    try std.testing.expectEqual(@as(u16, 0x0000), pos_zero.bits);
    try std.testing.expectEqual(@as(u16, 0x8000), neg_zero.bits);
    try std.testing.expectEqual(@as(u32, 0x00000000), @as(u32, @bitCast(pos_zero.toF32())));
    try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(neg_zero.toF32())));

    try std.testing.expectEqual(@as(u16, 0x3F80), Bf16.fromF32(1.0).bits);
    try std.testing.expectEqual(@as(f32, 1.0), (Bf16{ .bits = 0x3F80 }).toF32());
    try std.testing.expectEqual(@as(f32, -2.5), Bf16.fromF32(-2.5).toF32());
}

test "Bf16 RNE tie-to-even rounding" {
    const tie_even: f32 = @bitCast(@as(u32, 0x3F80_8000));
    try std.testing.expectEqual(@as(u16, 0x3F80), Bf16.fromF32(tie_even).bits);

    const tie_odd: f32 = @bitCast(@as(u32, 0x3F81_8000));
    try std.testing.expectEqual(@as(u16, 0x3F82), Bf16.fromF32(tie_odd).bits);
}

test "Bf16 subnormals, Inf, and NaN" {
    const sub = Bf16{ .bits = 0x0001 };
    try std.testing.expectEqual(@as(u32, 0x0001_0000), @as(u32, @bitCast(sub.toF32())));
    try std.testing.expectEqual(@as(u16, 0x0001), Bf16.fromF32(sub.toF32()).bits);

    const max_fin = Bf16{ .bits = 0x7F7F };
    try std.testing.expectEqual(max_fin.bits, Bf16.fromF32(max_fin.toF32()).bits);
    try std.testing.expectEqual(@as(u16, 0x7F80), Bf16.fromF32(std.math.floatMax(f32)).bits);
    try std.testing.expectEqual(@as(u16, 0x7F80), Bf16.fromF32(std.math.inf(f32)).bits);
    try std.testing.expectEqual(@as(u16, 0xFF80), Bf16.fromF32(-std.math.inf(f32)).bits);
    try std.testing.expect(std.math.isInf((Bf16{ .bits = 0x7F80 }).toF32()));

    const snan_low: f32 = @bitCast(@as(u32, 0x7F80_0001));
    try std.testing.expect(std.math.isNan(Bf16.fromF32(snan_low).toF32()));
    try std.testing.expect(std.math.isNan(Bf16.fromF32(std.math.nan(f32)).toF32()));
}

test "Fp8E5M2 signed zero and subnormals" {
    try std.testing.expectEqual(@as(u8, 0x00), Fp8E5M2.fromF32(0.0).bits);
    try std.testing.expectEqual(@as(u8, 0x80), Fp8E5M2.fromF32(-0.0).bits);
    try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast((Fp8E5M2{ .bits = 0x80 }).toF32())));

    const min_sub = Fp8E5M2{ .bits = 0x01 };
    try std.testing.expectEqual(@as(f32, 1.0 / 65536.0), min_sub.toF32());
    try std.testing.expectEqual(@as(u8, 0x01), Fp8E5M2.fromF32(1.0 / 65536.0).bits);
    try std.testing.expectEqual(@as(u8, 0x00), Fp8E5M2.fromF32(1.0 / 131072.0).bits);
}

test "Fp8E5M2 overflow to Inf and NaN" {
    try std.testing.expectEqual(@as(f32, 57344.0), (Fp8E5M2{ .bits = 0x7B }).toF32());
    try std.testing.expectEqual(@as(u8, 0x7B), Fp8E5M2.fromF32(57344.0).bits);
    try std.testing.expectEqual(@as(u8, 0x7C), Fp8E5M2.fromF32(65536.0).bits);
    try std.testing.expectEqual(@as(u8, 0xFC), Fp8E5M2.fromF32(-std.math.inf(f32)).bits);
    try std.testing.expect(std.math.isInf((Fp8E5M2{ .bits = 0x7C }).toF32()));

    try std.testing.expect(std.math.isNan(Fp8E5M2.fromF32(std.math.nan(f32)).toF32()));
    try std.testing.expect(std.math.isNan((Fp8E5M2{ .bits = 0x7D }).toF32()));
}

test "Fp8E4M3 signed zero, subnormals, and carry to normal" {
    try std.testing.expectEqual(@as(u8, 0x00), Fp8E4M3.fromF32(0.0).bits);
    try std.testing.expectEqual(@as(u8, 0x80), Fp8E4M3.fromF32(-0.0).bits);
    try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast((Fp8E4M3{ .bits = 0x80 }).toF32())));

    try std.testing.expectEqual(@as(f32, 1.0 / 512.0), (Fp8E4M3{ .bits = 0x01 }).toF32());
    try std.testing.expectEqual(@as(f32, 7.0 / 512.0), (Fp8E4M3{ .bits = 0x07 }).toF32());
    try std.testing.expectEqual(@as(u8, 0x01), Fp8E4M3.fromF32(1.0 / 512.0).bits);
    try std.testing.expectEqual(@as(u8, 0x00), Fp8E4M3.fromF32(1.0 / 1024.0).bits);
    try std.testing.expectEqual(@as(u8, 0x08), Fp8E4M3.fromF32(15.0 / 1024.0).bits);
}

test "Fp8E4M3 normals, saturation, and NaN" {
    try std.testing.expectEqual(@as(u8, 0x38), Fp8E4M3.fromF32(1.0).bits);
    try std.testing.expectEqual(@as(f32, 1.0), (Fp8E4M3{ .bits = 0x38 }).toF32());
    try std.testing.expectEqual(@as(f32, 448.0), (Fp8E4M3{ .bits = 0x7E }).toF32());
    try std.testing.expectEqual(@as(u8, 0x7E), Fp8E4M3.fromF32(448.0).bits);

    try std.testing.expectEqual(@as(u8, 0x7E), Fp8E4M3.fromF32(465.0).bits);
    try std.testing.expectEqual(@as(u8, 0x7E), Fp8E4M3.fromF32(1000.0).bits);
    try std.testing.expectEqual(@as(u8, 0xFE), Fp8E4M3.fromF32(-1000.0).bits);
    try std.testing.expectEqual(@as(u8, 0x7E), Fp8E4M3.fromF32(std.math.inf(f32)).bits);
    try std.testing.expectEqual(@as(u8, 0xFE), Fp8E4M3.fromF32(-std.math.inf(f32)).bits);

    try std.testing.expectEqual(@as(u8, 0x7F), Fp8E4M3.fromF32(std.math.nan(f32)).bits);
    try std.testing.expect(std.math.isNan((Fp8E4M3{ .bits = 0x7F }).toF32()));
    try std.testing.expect(std.math.isNan((Fp8E4M3{ .bits = 0xFF }).toF32()));
}

test "Fp4x2E2M1 unpacks all 16 OCP E2M1 values" {
    const expected = [16]f32{
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    for (0..8) |i| {
        const first: u4 = @intCast(i);
        const second: u4 = @intCast(i + 8);
        const pair = Fp4x2E2M1{ .first = first, .second = second };
        try std.testing.expectEqual(@as(u8, first) | (@as(u8, second) << 4), @as(u8, @bitCast(pair)));
        const v = pair.toF32x2();
        try std.testing.expectEqual(@as(u32, @bitCast(expected[first])), @as(u32, @bitCast(v[0])));
        try std.testing.expectEqual(@as(u32, @bitCast(expected[second])), @as(u32, @bitCast(v[1])));
    }
}
