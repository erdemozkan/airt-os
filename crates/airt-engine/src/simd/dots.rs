// Included by each instruction-set module of simd/mod.rs: every format's row
// dot product, written once over that module's 32-value vector `V` and its
// helpers (ld, nib16, nib32, sub, or, bit1, bits2, dot, dot2) and its
// `kernel!` macro, which adds the module's target features.
//
// In every function `x` holds blocks of 32 quantized inputs: `xq` the bytes,
// `xd` the scales, `xs` the sums of the bytes.

kernel! {
    /// Dot product of one row in `dtype` with the quantized vector `x`
    /// (lengths checked by `simd::dot_row`). Each format is a function of its
    /// own, not inlined, so that each hot loop is a small block of its own.
    #[inline]
    pub(super) unsafe fn dot_row(dtype: DType, row: &[u8], x: &Q8Vec) -> f32 {
        match dtype {
            DType::Q4_0 => q4_0(row, x),
            DType::Q4_1 => q4_1(row, x),
            DType::Q5_0 => q5_0(row, x),
            DType::Q5_1 => q5_1(row, x),
            DType::Q4K => k4::<false>(row, x),
            DType::Q5K => k4::<true>(row, x),
            DType::Q6K => q6_k(row, x),
            _ => unreachable!("simd::dot_row: {dtype} is not handled here"),
        }
    }

    /// d * (q4 - 8)
    #[inline(never)]
    unsafe fn q4_0(row: &[u8], x: &Q8Vec) -> f32 {
        let (r, xq, xd) = (row.as_ptr(), x.qs.as_ptr() as *const u8, x.d.as_ptr());
        let mut s = 0f32;
        for b in 0..x.d.len() {
            let blk = r.add(18 * b);
            let w = sub(nib16(blk.add(2)), 8);
            s += f16p(blk) * *xd.add(b) * dot(w, ld(xq.add(32 * b))) as f32;
        }
        s
    }

    /// d * q4 + m
    #[inline(never)]
    unsafe fn q4_1(row: &[u8], x: &Q8Vec) -> f32 {
        let (r, xq, xd, xs) = (row.as_ptr(), x.qs.as_ptr() as *const u8, x.d.as_ptr(), x.qsum.as_ptr());
        let mut s = 0f32;
        for b in 0..x.d.len() {
            let blk = r.add(20 * b);
            let p = dot(nib16(blk.add(4)), ld(xq.add(32 * b)));
            s += *xd.add(b) * (f16p(blk) * p as f32 + f16p(blk.add(2)) * *xs.add(b) as f32);
        }
        s
    }

    /// d * (q5 - 16), the fifth bits in 32 bits after the scale
    #[inline(never)]
    unsafe fn q5_0(row: &[u8], x: &Q8Vec) -> f32 {
        let (r, xq, xd) = (row.as_ptr(), x.qs.as_ptr() as *const u8, x.d.as_ptr());
        let mut s = 0f32;
        for b in 0..x.d.len() {
            let blk = r.add(22 * b);
            let hb = high_bits(rd_u32(blk.add(2)));
            let w = sub(or(nib16(blk.add(6)), ld(hb.as_ptr() as *const u8)), 16);
            s += f16p(blk) * *xd.add(b) * dot(w, ld(xq.add(32 * b))) as f32;
        }
        s
    }

    /// d * q5 + m
    #[inline(never)]
    unsafe fn q5_1(row: &[u8], x: &Q8Vec) -> f32 {
        let (r, xq, xd, xs) = (row.as_ptr(), x.qs.as_ptr() as *const u8, x.d.as_ptr(), x.qsum.as_ptr());
        let mut s = 0f32;
        for b in 0..x.d.len() {
            let blk = r.add(24 * b);
            let hb = high_bits(rd_u32(blk.add(4)));
            let p = dot(or(nib16(blk.add(8)), ld(hb.as_ptr() as *const u8)), ld(xq.add(32 * b)));
            s += *xd.add(b) * (f16p(blk) * p as f32 + f16p(blk.add(2)) * *xs.add(b) as f32);
        }
        s
    }

    /// Q4_K (FIVE = false) and Q5_K: d * sc[j] * q - dmin * m[j] over 8
    /// sub-blocks of 32 per super-block of 256.
    #[inline(never)]
    unsafe fn k4<const FIVE: bool>(row: &[u8], x: &Q8Vec) -> f32 {
        let (r, xq, xd, xs) = (row.as_ptr(), x.qs.as_ptr() as *const u8, x.d.as_ptr(), x.qsum.as_ptr());
        let bytes = if FIVE { 176 } else { 144 };
        let mut s = 0f32;
        for sb in 0..x.d.len() / 8 {
            let blk = r.add(bytes * sb);
            let (scales, min_q) = scales_mins_k4(blk.add(4));
            let (qh, qs) = if FIVE { (blk.add(16), blk.add(48)) } else { (blk, blk.add(16)) };
            let (mut sum, mut mins) = (0f32, 0f32);
            for c in 0..4 {
                let (mut lo, mut hi) = nib32(qs.add(32 * c));
                if FIVE {
                    lo = or(lo, bit1(qh, 2 * c as u32));
                    hi = or(hi, bit1(qh, 2 * c as u32 + 1));
                }
                let i = 8 * sb + 2 * c;
                let (d0, d1) = (*xd.add(i), *xd.add(i + 1));
                sum += d0 * (scales[2 * c] as i32 * dot(lo, ld(xq.add(32 * i)))) as f32
                    + d1 * (scales[2 * c + 1] as i32 * dot(hi, ld(xq.add(32 * i + 32)))) as f32;
                mins += d0 * (min_q[2 * c] as i32 * *xs.add(i)) as f32 + d1 * (min_q[2 * c + 1] as i32 * *xs.add(i + 1)) as f32;
            }
            s += f16p(blk) * sum - f16p(blk.add(2)) * mins;
        }
        s
    }

    /// d * sc[j] * (q6 - 32) over 16 sub-blocks of 16 per super-block of 256.
    #[inline(never)]
    unsafe fn q6_k(row: &[u8], x: &Q8Vec) -> f32 {
        let (r, xq, xd) = (row.as_ptr(), x.qs.as_ptr() as *const u8, x.d.as_ptr());
        let mut s = 0f32;
        for sb in 0..x.d.len() / 8 {
            let blk = r.add(210 * sb);
            let mut sum = 0f32;
            for h in 0..2 {
                let (ql, qh, sc) = (blk.add(64 * h), blk.add(128 + 32 * h), blk.add(192 + 8 * h) as *const i8);
                let (lo_a, hi_a) = nib32(ql);
                let (lo_b, hi_b) = nib32(ql.add(32));
                let ws = [
                    sub(or(lo_a, bits2(qh, 0)), 32),
                    sub(or(lo_b, bits2(qh, 2)), 32),
                    sub(or(hi_a, bits2(qh, 4)), 32),
                    sub(or(hi_b, bits2(qh, 6)), 32),
                ];
                for (g, &w) in ws.iter().enumerate() {
                    let i = 8 * sb + 4 * h + g;
                    let (a, b) = dot2(w, ld(xq.add(32 * i)));
                    sum += *xd.add(i) * (*sc.add(2 * g) as i32 * a + *sc.add(2 * g + 1) as i32 * b) as f32;
                }
            }
            s += f16p(blk.add(208)) * sum;
        }
        s
    }
}
