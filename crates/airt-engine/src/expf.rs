//! e^x for f32, correctly rounded: the f32 nearest to the true e^x, for every
//! input. The engine's softmaxes and SiLU use it instead of `f32::exp`,
//! which calls the platform's libm (and so gave different bits on macOS,
//! musl and elsewhere), and it runs four lanes at a time on NEON, SSE2, AVX2
//! and WebAssembly SIMD with the same result, to the bit, as the scalar
//! function.
//!
//! Only the basic f32 and f64 operations (`+ - * /`, conversions, which IEEE
//! 754 rounds exactly) and bit operations are used, never a fused
//! multiply-add, so every target computes the same numbers.
//!
//! **Fast path**, for |x| <= 87 (results that are normal f32s): k = round(x *
//! 128/ln 2) (in f32: k only has to be near), r = x - k ln2/128 in f64
//! (|r| <= 0.00272), and e^x = 2^(k/128) e^r, with 2^(j/128), j = k mod 128,
//! from a table and e^r by its Taylor polynomial of degree 3. The relative
//! error is below 2^-38.6 (the polynomial's remainder; the rest is below
//! 2^-45), under 2^14.5 units in the last place of the f64 result y. Rounding y
//! to f32 is then correct unless y is within that of a midpoint between two
//! f32s: when the 29 bits that rounding drops are within `TOL` = 2^16 of
//! half, the lane goes to the accurate path (one value in about 4000, for
//! values spread over a few binades).
//!
//! **Accurate path**, for those and for everything else (NaN, infinities,
//! overflow, subnormal results): the same reduction in f64 with ln2/128 in two
//! parts (k * L_HI exact, x - k * L_HI exact), e^r by its Taylor polynomial of
//! degree 6, and 2^(j/128) as two f64s; the result is an f64 pair hi + e
//! (Fast2Sum, |e| at most half hi's last place), relative error below 2^-59.
//! hi is rounded to odd by e's sign (to the neighbour on e's side whose last
//! bit is set, when e != 0), scaled by 2^(k div 128), and
//! rounded to f32: rounding an odd-rounded value at 53 bits to 24 bits (or to
//! the subnormal grid) is the same as rounding the exact pair, so the result
//! is correct unless the true value and the pair lie on two sides of a
//! midpoint. The exhaustive test (`every_input_is_correctly_rounded`, ignored
//! by default) checks all 2^32 inputs on every path against a 120-bit
//! fixed-point reference: none does.
//!
//! NaN gives the same NaN made quiet; e^-0 = 1; results below 2^-150 are 0
//! (x < -103.97), and those past the largest f32 inf (x > 88.72).

/// Four-lane versions (and the scalar one) for slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Scalar,
    Neon,
    Sse2,
    Avx2,
    Simd128,
}

impl Path {
    pub const ALL: [Path; 5] = [Path::Scalar, Path::Neon, Path::Sse2, Path::Avx2, Path::Simd128];

    /// Whether this CPU (and build) can run it.
    pub fn available(self) -> bool {
        match self {
            Path::Scalar => true,
            Path::Neon => cfg!(all(target_arch = "aarch64", target_endian = "little")),
            #[cfg(target_arch = "x86_64")]
            Path::Sse2 => true,
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 => is_x86_feature_detected!("avx2"),
            #[cfg(not(target_arch = "x86_64"))]
            Path::Sse2 | Path::Avx2 => false,
            Path::Simd128 => cfg!(all(target_arch = "wasm32", target_feature = "simd128")),
        }
    }

    /// The fastest available one.
    pub fn best() -> Path {
        [Path::Neon, Path::Avx2, Path::Simd128, Path::Sse2].into_iter().find(|p| p.available()).unwrap_or(Path::Scalar)
    }
}

/// `v[i] = e^(v[i] - sub)` for each i (the subtraction in f32).
pub fn exp_sub(v: &mut [f32], sub: f32) {
    exp_sub_on(Path::best(), v, sub)
}

/// `g[i] = g[i] / (1 + e^-g[i]) * u[i]`: SiLU of the gate times the up projection.
pub fn swiglu(g: &mut [f32], u: &[f32]) {
    swiglu_on(Path::best(), g, u)
}

/// `exp_sub` on `path`, which must be available.
pub fn exp_sub_on(path: Path, v: &mut [f32], sub: f32) {
    assert!(path.available(), "expf: {path:?} is not available here");
    let n = match path {
        Path::Scalar => 0,
        // SAFETY: the path is available (checked above); the loops stay inside `v`.
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Path::Neon => unsafe { neon::exp_sub(v, sub) },
        #[cfg(target_arch = "x86_64")]
        Path::Sse2 => unsafe { x86::exp_sub_sse2(v, sub) },
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => unsafe { x86::exp_sub_avx2(v, sub) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Path::Simd128 => simd128::exp_sub(v, sub),
        #[allow(unreachable_patterns)]
        _ => unreachable!(),
    };
    for x in &mut v[n..] {
        *x = exp_f32(*x - sub);
    }
}

/// `swiglu` on `path`, which must be available.
pub fn swiglu_on(path: Path, g: &mut [f32], u: &[f32]) {
    assert!(path.available(), "expf: {path:?} is not available here");
    assert_eq!(g.len(), u.len(), "swiglu: lengths");
    let n = match path {
        Path::Scalar => 0,
        // SAFETY: the path is available (checked above); the loops stay inside `g` and `u`.
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        Path::Neon => unsafe { neon::swiglu(g, u) },
        #[cfg(target_arch = "x86_64")]
        Path::Sse2 => unsafe { x86::swiglu_sse2(g, u) },
        #[cfg(target_arch = "x86_64")]
        Path::Avx2 => unsafe { x86::swiglu_avx2(g, u) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Path::Simd128 => simd128::swiglu(g, u),
        #[allow(unreachable_patterns)]
        _ => unreachable!(),
    };
    for (g, &u) in g[n..].iter_mut().zip(&u[n..]) {
        *g = *g / (1.0 + exp_f32(-*g)) * u;
    }
}

/// e^x, correctly rounded (see the module's notes).
#[inline]
pub fn exp_f32(x: f32) -> f32 {
    if x.abs() <= FAST_MAX {
        let (f, near) = fast(x);
        if !near {
            return f;
        }
    }
    accurate(x)
}

/// Largest |x| of the fast path.
const FAST_MAX: f32 = 87.0;
/// e^x rounds to 0 below this (e^-104 < 2^-150).
const ZERO_BELOW: f32 = -104.0;
/// About 128/ln 2, in f32 (it only picks k).
const INV_N32: f32 = 184.664_96;
/// 1.5 * 2^23: adding it rounds |t| < 2^22 to an integer, in the low bits.
const SHIFT32: f32 = 12_582_912.0;
/// ln2/128, rounded to nearest.
const LN2_N: f64 = f64::from_bits(0x3f76_2e42_fefa_39ef);
const C2: f64 = 0.5;
const C3: f64 = 1.0 / 6.0;
/// The f32 midpoint in the 29 bits rounding to f32 drops, and the distance to
/// it within which the fast path's result is not trusted (in f64 units in
/// the last place; its error is below 2^14.5 of them).
const MID: u64 = 1 << 28;
const TOL: u64 = 1 << 16;
const LOW29: u64 = (1 << 29) - 1;

/// The fast path for |x| <= 87: the result, and whether it is near a
/// midpoint (then wrong possibly). Every vector version does these
/// operations in this order.
#[inline(always)]
fn fast(x: f32) -> (f32, bool) {
    let ts = x * INV_N32 + SHIFT32;
    let kf = ts - SHIFT32;
    let tb = ts.to_bits();
    let r = x as f64 - kf as f64 * LN2_N;
    let p = 1.0 + r * (1.0 + r * (C2 + r * C3));
    let y = TH[(tb & 127) as usize] * p;
    let near = (y.to_bits() & LOW29).wrapping_sub(MID - TOL) <= 2 * TOL;
    // 2^(k div 128) into the exponent: the low bits of `tb` are k + 2^22.
    (f32::from_bits((y as f32).to_bits().wrapping_add((tb & !127) << 16)), near)
}

/// About 128/ln 2, in f64.
const INV_N64: f64 = f64::from_bits(0x4067_1547_652b_82fe);
/// 1.5 * 2^52.
const SHIFT64: f64 = 6_755_399_441_055_744.0;
/// ln2/128 = L_HI + L_LO: L_HI has 38 bits, so k * L_HI is exact for |k| < 2^15.
const L_HI: f64 = f64::from_bits(0x3f76_2e42_fefa_0000);
const L_LO: f64 = f64::from_bits(0x3d0c_f79a_bc9e_3b3a);
const D2: f64 = 1.0 / 2.0;
const D3: f64 = 1.0 / 6.0;
const D4: f64 = 1.0 / 24.0;
const D5: f64 = 1.0 / 120.0;
const D6: f64 = 1.0 / 720.0;

/// The accurate path, for any input.
#[inline(never)]
fn accurate(x: f32) -> f32 {
    if x.is_nan() {
        return f32::from_bits(x.to_bits() | 0x0040_0000);
    }
    // e^89 overflows f32 and e^-104 rounds to 0.
    let z = (x as f64).clamp(ZERO_BELOW as f64, 89.0);
    let ts = z * INV_N64 + SHIFT64;
    let kf = ts - SHIFT64;
    let tb = ts.to_bits();
    // Both exact: |k| < 2^15, and z and k * L_HI are multiples of 2^-45 (when k
    // != 0, |z| >= 2^-9) whose difference is below 2^-8.
    let r = (z - kf * L_HI) - kf * L_LO;
    let q = r * r * (D2 + r * (D3 + r * (D4 + r * (D5 + r * D6))));
    let s = r + q;
    let j = (tb & 127) as usize;
    let (th, tl) = (TH[j], TL[j]);
    let lo = th * s + tl;
    let hi = th + lo;
    let e = lo - (hi - th);
    // Round hi + e to odd: hi + e lies strictly between hi and its neighbour
    // on e's side, and of those two the one with the last bit set is taken.
    let mut b = hi.to_bits();
    if e < 0.0 {
        b -= 1;
    }
    if e != 0.0 {
        b |= 1;
    }
    // Times 2^(k div 128) (the low bits of `tb` are k + 2^51): exact, the
    // result stays a normal f64.
    f64::from_bits(b.wrapping_add((tb & !127) << 45)) as f32
}

/// 2^(j/128) = TH[j] + TL[j], TH rounded to nearest.
static TH: [f64; 128] = {
    let mut t = [0.0; 128];
    let mut i = 0;
    while i < 128 {
        t[i] = f64::from_bits(T[i].0);
        i += 1;
    }
    t
};
static TL: [f64; 128] = {
    let mut t = [0.0; 128];
    let mut i = 0;
    while i < 128 {
        t[i] = f64::from_bits(T[i].1);
        i += 1;
    }
    t
};

/// The bits of TH[j] and TL[j] (checked by `the_table_is_2_to_the_j_over_128`).
static T: [(u64, u64); 128] = [
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000), (0x3ff0_163d_a9fb_3335, 0x3c9b_6129_9ab8_cdb7),
    (0x3ff0_2c9a_3e77_8061, 0xbc71_9083_535b_085d), (0x3ff0_4315_e86e_7f85, 0xbc90_a31c_1977_c96e),
    (0x3ff0_59b0_d315_8574, 0x3c8d_73e2_a475_b465), (0x3ff0_706b_29dd_f6de, 0xbc8c_91df_e2b1_3c27),
    (0x3ff0_8745_1875_9bc8, 0x3c61_86be_4bb2_84ff), (0x3ff0_9e3e_cac6_f383, 0x3c91_4878_1831_6136),
    (0x3ff0_b558_6cf9_890f, 0x3c98_a62e_4adc_610b), (0x3ff0_cc92_2b72_47f7, 0x3c90_1edc_16e2_4f71),
    (0x3ff0_e3ec_32d3_d1a2, 0x3c40_3a17_27c5_7b53), (0x3ff0_fb66_affe_d31b, 0xbc6b_9bed_c44e_bd7b),
    (0x3ff1_1301_d012_5b51, 0xbc96_c510_3944_9b3a), (0x3ff1_2abd_c06c_31cc, 0xbc51_b514_b36c_a5c7),
    (0x3ff1_429a_aea9_2de0, 0xbc93_2fbf_9af1_369e), (0x3ff1_5a98_c8a5_8e51, 0x3c82_406a_b9ee_ab0a),
    (0x3ff1_72b8_3c7d_517b, 0xbc81_9041_b9d7_8a76), (0x3ff1_8af9_388c_8dea, 0xbc91_1023_d197_0f6c),
    (0x3ff1_a35b_eb6f_cb75, 0x3c8e_5b4c_7b49_68e4), (0x3ff1_bbe0_8404_5cd4, 0xbc99_5386_352e_f607),
    (0x3ff1_d487_3168_b9aa, 0x3c9e_016e_00a2_643c), (0x3ff1_ed50_22fc_d91d, 0xbc91_df98_027b_b78c),
    (0x3ff2_063b_8862_8cd6, 0x3c8d_c775_814a_8495), (0x3ff2_1f49_917d_dc96, 0x3c82_a97e_9494_a5ee),
    (0x3ff2_387a_6e75_6238, 0x3c99_b07e_b6c7_0573), (0x3ff2_51ce_4fb2_a63f, 0x3c8a_c155_bef4_f4a4),
    (0x3ff2_6b45_65e2_7cdd, 0x3c82_bd33_9940_e9d9), (0x3ff2_84df_e1f5_6381, 0xbc9a_4c3a_8c3f_0d7e),
    (0x3ff2_9e9d_f51f_dee1, 0x3c86_12e8_afad_1255), (0x3ff2_b87f_d0da_d990, 0xbc41_0adc_d638_1aa4),
    (0x3ff2_d285_a6e4_030b, 0x3c90_0247_54db_41d5), (0x3ff2_ecaf_a93e_2f56, 0x3c71_ca0f_45d5_2383),
    (0x3ff3_06fe_0a31_b715, 0x3c86_f46a_d231_82e4), (0x3ff3_2170_fc4c_d831, 0x3c8a_9ce7_8e18_047c),
    (0x3ff3_3c08_b264_16ff, 0x3c93_2721_8436_59a6), (0x3ff3_56c5_5f92_9ff1, 0xbc8b_5cee_5c4e_4628),
    (0x3ff3_71a7_373a_a9cb, 0xbc96_3aea_bf42_eae2), (0x3ff3_8cae_6d05_d866, 0xbc9e_958d_3c99_04bd),
    (0x3ff3_a7db_34e5_9ff7, 0xbc75_e436_d661_f5e3), (0x3ff3_c32d_c313_a8e5, 0xbc9e_fff8_375d_29c3),
    (0x3ff3_dea6_4c12_3422, 0x3c8a_da09_11f0_9ebc), (0x3ff3_fa45_04ac_801c, 0xbc97_d023_f956_f9f3),
    (0x3ff4_160a_21f7_2e2a, 0xbc5e_f369_1c30_9278), (0x3ff4_31f5_d950_a897, 0xbc81_c7dd_e35f_7999),
    (0x3ff4_4e08_6061_892d, 0x3c48_9b7a_04ef_80d0), (0x3ff4_6a41_ed1d_0057, 0x3c9c_944b_d164_8a76),
    (0x3ff4_86a2_b5c1_3cd0, 0x3c73_c1a3_b690_62f0), (0x3ff4_a32a_f0d7_d3de, 0x3c99_cb62_f3d1_be56),
    (0x3ff4_bfda_d536_2a27, 0x3c7d_4397_afec_42e2), (0x3ff4_dcb2_99fd_dd0d, 0x3c98_ecdb_bc6a_7833),
    (0x3ff4_f9b2_769d_2ca7, 0xbc94_b309_d259_57e3), (0x3ff5_16da_a2cf_6642, 0xbc8f_7685_69bd_93ef),
    (0x3ff5_342b_569d_4f82, 0xbc80_7abe_1db1_3cad), (0x3ff5_51a4_ca5d_920f, 0xbc8d_689c_efed_e59b),
    (0x3ff5_6f47_36b5_27da, 0x3c99_bb2c_011d_93ad), (0x3ff5_8d12_d497_c7fd, 0x3c82_95e1_5b9a_1de8),
    (0x3ff5_ab07_dd48_5429, 0x3c96_324c_0546_47ad), (0x3ff5_c926_8a59_46b7, 0x3c3c_4b1b_8169_86a2),
    (0x3ff5_e76f_15ad_2148, 0x3c9b_a6f9_3080_e65e), (0x3ff6_05e1_b976_dc09, 0xbc93_e242_9b56_de47),
    (0x3ff6_247e_b03a_5585, 0xbc93_83c1_7e40_b497), (0x3ff6_4346_34cc_c320, 0xbc8c_483c_759d_8933),
    (0x3ff6_6238_8255_2225, 0xbc9b_b609_8759_1c34), (0x3ff6_8155_d44c_a973, 0x3c60_38ae_44f7_3e65),
    (0x3ff6_a09e_667f_3bcd, 0xbc9b_dd34_13b2_6456), (0x3ff6_c012_750b_dabf, 0xbc72_8956_67ff_0b0d),
    (0x3ff6_dfb2_3c65_1a2f, 0xbc6b_be3a_683c_88ab), (0x3ff6_ff7d_f951_9484, 0xbc88_3c0f_2586_0ef6),
    (0x3ff7_1f75_e8ec_5f74, 0xbc81_6e47_8688_7a99), (0x3ff7_3f9a_48a5_8174, 0xbc90_a8d9_6c65_d53c),
    (0x3ff7_5feb_5642_67c9, 0xbc90_2459_5731_6dd3), (0x3ff7_8069_4fde_5d3f, 0x3c98_66b8_0a02_162d),
    (0x3ff7_a114_73eb_0187, 0xbc84_1577_ee04_992f), (0x3ff7_c1ed_0130_c132, 0x3c9f_124c_d116_4dd6),
    (0x3ff7_e2f3_36cf_4e62, 0x3c70_5d02_ba15_797e), (0x3ff8_0427_543e_1a12, 0xbc92_7c86_626d_972b),
    (0x3ff8_2589_994c_ce13, 0xbc9d_4c1d_d415_32d8), (0x3ff8_471a_4623_c7ad, 0xbc88_d684_a341_cdfb),
    (0x3ff8_68d9_9b44_92ed, 0xbc9f_c6f8_9bd4_f6ba), (0x3ff8_8ac7_d98a_6699, 0x3c99_94c2_f37c_b53a),
    (0x3ff8_ace5_422a_a0db, 0x3c96_e9f1_5686_4b27), (0x3ff8_cf32_16b5_448c, 0xbc70_d55e_32e9_e3aa),
    (0x3ff8_f1ae_9915_7736, 0x3c85_cc13_a2e3_976c), (0x3ff9_145b_0b91_ffc6, 0xbc9d_d679_2e58_2524),
    (0x3ff9_3737_b0cd_c5e5, 0xbc67_5fc7_81b5_7ebc), (0x3ff9_5a44_cbc8_520f, 0xbc76_4b7c_96a5_f039),
    (0x3ff9_7d82_9fde_4e50, 0xbc9d_185b_7c1b_85d1), (0x3ff9_a0f1_70ca_07ba, 0xbc91_73bd_91ce_e632),
    (0x3ff9_c491_82a3_f090, 0x3c7c_7c46_b071_f2be), (0x3ff9_e863_19e3_2323, 0x3c78_24ca_78e6_4c6e),
    (0x3ffa_0c66_7b5d_e565, 0xbc93_5949_5d1c_d533), (0x3ffa_309b_ec4a_2d33, 0x3c96_305c_7ddc_36ab),
    (0x3ffa_5503_b23e_255d, 0xbc9d_2f6e_db8d_41e1), (0x3ffa_799e_1330_b358, 0x3c9b_cb7e_cac5_63c7),
    (0x3ffa_9e6b_5579_fdbf, 0x3c90_fac9_0ef7_fd31), (0x3ffa_c36b_bfd3_f37a, 0xbc8f_9234_cae7_6cd0),
    (0x3ffa_e89f_995a_d3ad, 0x3c97_a1cd_345d_cc81), (0x3ffb_0e07_298d_b666, 0xbc9b_def5_4c80_e425),
    (0x3ffb_33a2_b84f_15fb, 0xbc62_805e_3084_d708), (0x3ffb_5972_8de5_593a, 0xbc9c_71df_bbba_6de3),
    (0x3ffb_7f76_f2fb_5e47, 0xbc75_584f_7e54_ac3b), (0x3ffb_a5b0_30a1_064a, 0xbc9e_fcd3_0e54_292e),
    (0x3ffb_cc1e_904b_c1d2, 0x3c82_3dd0_7a2d_9e84), (0x3ffb_f2c2_5bd7_1e09, 0xbc9e_fdca_3f6b_9c73),
    (0x3ffc_199b_dd85_529c, 0x3c81_1065_8950_48dd), (0x3ffc_40ab_5fff_d07a, 0x3c9b_4537_e083_c60a),
    (0x3ffc_67f1_2e57_d14b, 0x3c92_884d_ff48_3cad), (0x3ffc_8f6d_9406_e7b5, 0x3c71_acbc_4880_5c44),
    (0x3ffc_b720_dcef_9069, 0x3c75_03cb_d1e9_49db), (0x3ffc_df0b_555d_c3fa, 0xbc8d_d83b_5382_9d72),
    (0x3ffd_072d_4a07_897c, 0xbc9c_bc37_4379_7a9c), (0x3ffd_2f87_080d_89f2, 0xbc9d_487b_719d_8578),
    (0x3ffd_5818_dcfb_a487, 0x3c82_ed02_d75b_3707), (0x3ffd_80e3_16c9_8398, 0xbc91_1ec1_8bed_dfe8),
    (0x3ffd_a9e6_03db_3285, 0x3c9c_2300_696d_b532), (0x3ffd_d321_f301_b460, 0x3c92_da57_78f0_18c3),
    (0x3ffd_fc97_337b_9b5f, 0xbc91_a5cd_4f18_4b5c), (0x3ffe_2646_14f5_a129, 0xbc97_b627_817a_1496),
    (0x3ffe_502e_e78b_3ff6, 0x3c83_9e89_80a9_cc8f), (0x3ffe_7a51_fbc7_4c83, 0x3c92_d522_ca0c_8de2),
    (0x3ffe_a4af_a2a4_90da, 0xbc9e_9c23_179c_2893), (0x3ffe_cf48_2d8e_67f1, 0xbc9c_93f3_b411_ad8c),
    (0x3ffe_fa1b_ee61_5a27, 0x3c9d_c7f4_86a4_b6b0), (0x3fff_252b_376b_ba97, 0x3c93_a1a5_bf0d_8e43),
    (0x3fff_5076_5b6e_4540, 0x3c99_d3e1_2dd8_a18b), (0x3fff_7bfd_ad9c_be14, 0xbc9d_bb12_d006_350a),
    (0x3fff_a7c1_819e_90d8, 0x3c87_4853_f3a5_931e), (0x3fff_d3c2_2b8f_71f1, 0x3c62_eb74_9665_79e7),
];
/// Groups per block of `by_groups`.
#[cfg(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
const BLOCK: usize = 128;

/// Runs `group(i)` for each group of `L` values at `i` (i < n, a multiple
/// of L), which returns a mask of the lanes it left to `exp_f32` (lane l
/// when bit `l * S` is set); after each block of groups, `fix(i)` for each
/// such lane. The vector loop so has no call in it.
#[cfg(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn by_groups<const L: usize, const S: usize>(n: usize, mut group: impl FnMut(usize) -> u64, mut fix: impl FnMut(usize)) {
    let mut marks = [0u64; BLOCK];
    let groups = n / L;
    let mut g0 = 0;
    while g0 < groups {
        let g1 = (g0 + BLOCK).min(groups);
        let marks = &mut marks[..g1 - g0];
        let mut any = 0;
        for (k, m) in marks.iter_mut().enumerate() {
            *m = group(L * (g0 + k));
            any |= *m;
        }
        if any != 0 {
            for (k, &m) in marks.iter().enumerate() {
                for l in 0..L {
                    if m & (1 << (l * S)) != 0 {
                        fix(L * (g0 + k) + l);
                    }
                }
            }
        }
        g0 = g1;
    }
}

/// `fast` lane by lane, for |x| <= 87; lanes below `ZERO_BELOW` give 0,
/// the others (NaN, out of range, near a midpoint) are left to `exp_f32`.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    /// Two vectors of four at a time, a byte of mask each.
    const L: usize = 8;
    const S: usize = 8;

    /// e^x in the fast lanes, and the mask (all ones) of the others.
    #[inline(always)]
    unsafe fn exp4(x: float32x4_t) -> (float32x4_t, uint32x4_t) {
        unsafe {
            let shift = vdupq_n_f32(SHIFT32);
            let ts = vaddq_f32(vmulq_f32(x, vdupq_n_f32(INV_N32)), shift);
            let kf = vsubq_f32(ts, shift);
            let tb = vreinterpretq_u32_f32(ts);
            let (z0, z1) = (vcvt_f64_f32(vget_low_f32(x)), vcvt_high_f64_f32(x));
            let (k0, k1) = (vcvt_f64_f32(vget_low_f32(kf)), vcvt_high_f64_f32(kf));
            let ln2n = vdupq_n_f64(LN2_N);
            let r0 = vsubq_f64(z0, vmulq_f64(k0, ln2n));
            let r1 = vsubq_f64(z1, vmulq_f64(k1, ln2n));
            let (one, c2, c3) = (vdupq_n_f64(1.0), vdupq_n_f64(C2), vdupq_n_f64(C3));
            let p0 = vaddq_f64(one, vmulq_f64(r0, vaddq_f64(one, vmulq_f64(r0, vaddq_f64(c2, vmulq_f64(r0, c3))))));
            let p1 = vaddq_f64(one, vmulq_f64(r1, vaddq_f64(one, vmulq_f64(r1, vaddq_f64(c2, vmulq_f64(r1, c3))))));
            let j = vandq_u32(tb, vdupq_n_u32(127));
            let th = TH.as_ptr();
            let t0 = vld1q_lane_f64::<1>(th.add(vgetq_lane_u32::<1>(j) as usize), vld1q_dup_f64(th.add(vgetq_lane_u32::<0>(j) as usize)));
            let t1 = vld1q_lane_f64::<1>(th.add(vgetq_lane_u32::<3>(j) as usize), vld1q_dup_f64(th.add(vgetq_lane_u32::<2>(j) as usize)));
            let y0 = vmulq_f64(t0, p0);
            let y1 = vmulq_f64(t1, p1);
            // The low 32 bits of each y, in lane order.
            let w = vuzp1q_u32(vreinterpretq_u32_f64(y0), vreinterpretq_u32_f64(y1));
            let near = vcleq_u32(vsubq_u32(vandq_u32(w, vdupq_n_u32(LOW29 as u32)), vdupq_n_u32((MID - TOL) as u32)), vdupq_n_u32(2 * TOL as u32));
            let f = vcvt_high_f32_f64(vcvt_f32_f64(y0), y1);
            let scaled = vaddq_u32(vreinterpretq_u32_f32(f), vshlq_n_u32::<16>(vandq_u32(tb, vdupq_n_u32(!127))));
            let inr = vcaleq_f32(x, vdupq_n_f32(FAST_MAX));
            let low = vcltq_f32(x, vdupq_n_f32(ZERO_BELOW));
            (vreinterpretq_f32_u32(vbicq_u32(scaled, low)), vbicq_u32(vornq_u32(near, inr), low))
        }
    }

    /// The lanes of `a` and `b` as a byte each.
    #[inline(always)]
    unsafe fn bits(a: uint32x4_t, b: uint32x4_t) -> u64 {
        unsafe { vget_lane_u64::<0>(vreinterpret_u64_u8(vmovn_u16(vcombine_u16(vmovn_u32(a), vmovn_u32(b))))) }
    }

    /// `exp_sub` for whole groups of eight; returns how many values it did.
    pub(super) unsafe fn exp_sub(v: &mut [f32], sub: f32) -> usize {
        let n = v.len() / L * L;
        let p = v.as_mut_ptr();
        let s = unsafe { vdupq_n_f32(sub) };
        // The lanes left to `exp_f32` keep x.
        let group = |i: usize| unsafe {
            let (x0, x1) = (vsubq_f32(vld1q_f32(p.add(i)), s), vsubq_f32(vld1q_f32(p.add(i + 4)), s));
            let ((e0, s0), (e1, s1)) = (exp4(x0), exp4(x1));
            vst1q_f32(p.add(i), vbslq_f32(s0, x0, e0));
            vst1q_f32(p.add(i + 4), vbslq_f32(s1, x1, e1));
            bits(s0, s1)
        };
        by_groups::<L, S>(n, group, |i| unsafe { *p.add(i) = exp_f32(*p.add(i)) });
        n
    }

    /// `swiglu` for whole groups of eight; returns how many values it did.
    pub(super) unsafe fn swiglu(g: &mut [f32], u: &[f32]) -> usize {
        let n = g.len() / L * L;
        let (p, q) = (g.as_mut_ptr(), u.as_ptr());
        let one = unsafe { vdupq_n_f32(1.0) };
        let silu = |gv: float32x4_t, e: float32x4_t, u: float32x4_t| unsafe { vmulq_f32(vdivq_f32(gv, vaddq_f32(one, e)), u) };
        // The lanes left to `exp_f32` keep g.
        let group = |i: usize| unsafe {
            let (g0, g1) = (vld1q_f32(p.add(i)), vld1q_f32(p.add(i + 4)));
            let ((e0, s0), (e1, s1)) = (exp4(vnegq_f32(g0)), exp4(vnegq_f32(g1)));
            vst1q_f32(p.add(i), vbslq_f32(s0, g0, silu(g0, e0, vld1q_f32(q.add(i)))));
            vst1q_f32(p.add(i + 4), vbslq_f32(s1, g1, silu(g1, e1, vld1q_f32(q.add(i + 4)))));
            bits(s0, s1)
        };
        by_groups::<L, S>(n, group, |i| unsafe { *p.add(i) = *p.add(i) / (1.0 + exp_f32(-*p.add(i))) * *q.add(i) });
        n
    }
}

/// `fast` lane by lane on SSE2 (two f64 vectors per four lanes) and AVX2 (one,
/// with a gather), as `neon`.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    const L: usize = 4;
    const S: usize = 1;

    /// The f32 steps of four lanes: k's bits (`tb`), and k as f32.
    #[inline(always)]
    unsafe fn reduce(x: __m128) -> (__m128i, __m128) {
        unsafe {
            let shift = _mm_set1_ps(SHIFT32);
            let ts = _mm_add_ps(_mm_mul_ps(x, _mm_set1_ps(INV_N32)), shift);
            (_mm_castps_si128(ts), _mm_sub_ps(ts, shift))
        }
    }

    /// The f32 steps after the f64 ones: scaling and the range checks. `near`
    /// is a 4-bit mask; returns e^x in the fast lanes and the mask (vector
    /// and bits) of the others.
    #[inline(always)]
    unsafe fn finish(x: __m128, tb: __m128i, f: __m128, near: i32) -> (__m128, __m128, u32) {
        unsafe {
            let scaled = _mm_add_epi32(_mm_castps_si128(f), _mm_slli_epi32::<16>(_mm_and_si128(tb, _mm_set1_epi32(!127))));
            let abs = _mm_and_ps(x, _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff)));
            let inr = _mm_movemask_ps(_mm_cmple_ps(abs, _mm_set1_ps(FAST_MAX)));
            let lowv = _mm_cmplt_ps(x, _mm_set1_ps(ZERO_BELOW));
            let low = _mm_movemask_ps(lowv);
            let slow = ((near | !inr) & !low & 15) as u32;
            // The mask as a vector: lane l all ones when bit l is set.
            let sv = _mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(slow as i32), _mm_setr_epi32(1, 2, 4, 8)), _mm_setr_epi32(1, 2, 4, 8)));
            (_mm_andnot_ps(lowv, _mm_castsi128_ps(scaled)), sv, slow)
        }
    }

    #[inline(always)]
    unsafe fn poly2(r: __m128d) -> __m128d {
        unsafe {
            let one = _mm_set1_pd(1.0);
            _mm_add_pd(one, _mm_mul_pd(r, _mm_add_pd(one, _mm_mul_pd(r, _mm_add_pd(_mm_set1_pd(C2), _mm_mul_pd(r, _mm_set1_pd(C3)))))))
        }
    }

    /// All ones in the low halves of the lanes where `y` is near a midpoint.
    #[inline(always)]
    unsafe fn near2(y: __m128d) -> __m128i {
        unsafe {
            let d = _mm_and_si128(_mm_castpd_si128(y), _mm_set_epi32(0, LOW29 as i32, 0, LOW29 as i32));
            let v = _mm_sub_epi32(d, _mm_set1_epi32((MID - TOL) as i32));
            _mm_andnot_si128(_mm_cmpgt_epi32(v, _mm_set1_epi32(2 * TOL as i32)), _mm_cmpgt_epi32(v, _mm_set1_epi32(-1)))
        }
    }

    #[inline(always)]
    unsafe fn exp4_sse2(x: __m128) -> (__m128, __m128, u32) {
        unsafe {
            let (tb, kf) = reduce(x);
            let (z0, z1) = (_mm_cvtps_pd(x), _mm_cvtps_pd(_mm_movehl_ps(x, x)));
            let (k0, k1) = (_mm_cvtps_pd(kf), _mm_cvtps_pd(_mm_movehl_ps(kf, kf)));
            let ln2n = _mm_set1_pd(LN2_N);
            let p0 = poly2(_mm_sub_pd(z0, _mm_mul_pd(k0, ln2n)));
            let p1 = poly2(_mm_sub_pd(z1, _mm_mul_pd(k1, ln2n)));
            let mut j = [0u32; 4];
            _mm_storeu_si128(j.as_mut_ptr() as *mut __m128i, _mm_and_si128(tb, _mm_set1_epi32(127)));
            let th = TH.as_ptr();
            let y0 = _mm_mul_pd(_mm_set_pd(*th.add(j[1] as usize), *th.add(j[0] as usize)), p0);
            let y1 = _mm_mul_pd(_mm_set_pd(*th.add(j[3] as usize), *th.add(j[2] as usize)), p1);
            let near = _mm_movemask_ps(_mm_shuffle_ps::<0b10_00_10_00>(_mm_castsi128_ps(near2(y0)), _mm_castsi128_ps(near2(y1))));
            let f = _mm_movelh_ps(_mm_cvtpd_ps(y0), _mm_cvtpd_ps(y1));
            finish(x, tb, f, near)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn exp4_avx2(x: __m128) -> (__m128, __m128, u32) {
        unsafe {
            let (tb, kf) = reduce(x);
            let one = _mm256_set1_pd(1.0);
            let r = _mm256_sub_pd(_mm256_cvtps_pd(x), _mm256_mul_pd(_mm256_cvtps_pd(kf), _mm256_set1_pd(LN2_N)));
            let p = _mm256_add_pd(one, _mm256_mul_pd(r, _mm256_add_pd(one, _mm256_mul_pd(r, _mm256_add_pd(_mm256_set1_pd(C2), _mm256_mul_pd(r, _mm256_set1_pd(C3)))))));
            let t = _mm256_i32gather_pd::<8>(TH.as_ptr(), _mm_and_si128(tb, _mm_set1_epi32(127)));
            let y = _mm256_mul_pd(t, p);
            let d = _mm256_and_si256(_mm256_castpd_si256(y), _mm256_set1_epi64x(LOW29 as i64));
            let v = _mm256_sub_epi64(d, _mm256_set1_epi64x((MID - TOL) as i64));
            let nearv = _mm256_andnot_si256(_mm256_cmpgt_epi64(v, _mm256_set1_epi64x(2 * TOL as i64)), _mm256_cmpgt_epi64(v, _mm256_set1_epi64x(-1)));
            let near = _mm256_movemask_pd(_mm256_castsi256_pd(nearv));
            finish(x, tb, _mm256_cvtpd_ps(y), near)
        }
    }

    /// a where `m` is set, else b.
    #[inline(always)]
    unsafe fn select(m: __m128, a: __m128, b: __m128) -> __m128 {
        unsafe { _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b)) }
    }

    /// `exp_sub` with `exp4`; the lanes left to `exp_f32` keep x.
    #[inline(always)]
    unsafe fn exp_sub_with(v: &mut [f32], sub: f32, exp4: impl Fn(__m128) -> (__m128, __m128, u32)) -> usize {
        let n = v.len() / 4 * 4;
        let p = v.as_mut_ptr();
        let s = unsafe { _mm_set1_ps(sub) };
        let group = |i: usize| unsafe {
            let x = _mm_sub_ps(_mm_loadu_ps(p.add(i)), s);
            let (e, sv, slow) = exp4(x);
            _mm_storeu_ps(p.add(i), select(sv, x, e));
            slow as u64
        };
        by_groups::<L, S>(n, group, |i| unsafe { *p.add(i) = exp_f32(*p.add(i)) });
        n
    }

    /// `swiglu` with `exp4`; the lanes left to `exp_f32` keep g.
    #[inline(always)]
    unsafe fn swiglu_with(g: &mut [f32], u: &[f32], exp4: impl Fn(__m128) -> (__m128, __m128, u32)) -> usize {
        let n = g.len() / 4 * 4;
        let (p, q) = (g.as_mut_ptr(), u.as_ptr());
        let group = |i: usize| unsafe {
            let gv = _mm_loadu_ps(p.add(i));
            let (e, sv, slow) = exp4(_mm_xor_ps(gv, _mm_set1_ps(-0.0)));
            let r = _mm_mul_ps(_mm_div_ps(gv, _mm_add_ps(_mm_set1_ps(1.0), e)), _mm_loadu_ps(q.add(i)));
            _mm_storeu_ps(p.add(i), select(sv, gv, r));
            slow as u64
        };
        by_groups::<L, S>(n, group, |i| unsafe { *p.add(i) = *p.add(i) / (1.0 + exp_f32(-*p.add(i))) * *q.add(i) });
        n
    }

    pub(super) unsafe fn exp_sub_sse2(v: &mut [f32], sub: f32) -> usize {
        unsafe { exp_sub_with(v, sub, |x| exp4_sse2(x)) }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn exp_sub_avx2(v: &mut [f32], sub: f32) -> usize {
        unsafe { exp_sub_with(v, sub, |x| exp4_avx2(x)) }
    }

    pub(super) unsafe fn swiglu_sse2(g: &mut [f32], u: &[f32]) -> usize {
        unsafe { swiglu_with(g, u, |x| exp4_sse2(x)) }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn swiglu_avx2(g: &mut [f32], u: &[f32]) -> usize {
        unsafe { swiglu_with(g, u, |x| exp4_avx2(x)) }
    }
}

/// `fast` lane by lane on WebAssembly SIMD, as `neon`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128 {
    use super::*;
    use core::arch::wasm32::*;

    const L: usize = 4;
    const S: usize = 1;

    #[inline(always)]
    fn poly2(r: v128) -> v128 {
        let one = f64x2_splat(1.0);
        f64x2_add(one, f64x2_mul(r, f64x2_add(one, f64x2_mul(r, f64x2_add(f64x2_splat(C2), f64x2_mul(r, f64x2_splat(C3)))))))
    }

    #[inline(always)]
    fn near2(y: v128) -> v128 {
        let v = i64x2_sub(v128_and(y, i64x2_splat(LOW29 as i64)), i64x2_splat((MID - TOL) as i64));
        v128_and(i64x2_ge(v, i64x2_splat(0)), i64x2_le(v, i64x2_splat(2 * TOL as i64)))
    }

    #[inline(always)]
    fn th(j: u32) -> f64 {
        // SAFETY: j < 128.
        unsafe { *TH.as_ptr().add(j as usize) }
    }

    /// e^x in the fast lanes, and the mask of the others.
    #[inline(always)]
    fn exp4(x: v128) -> (v128, v128) {
        let shift = f32x4_splat(SHIFT32);
        let ts = f32x4_add(f32x4_mul(x, f32x4_splat(INV_N32)), shift);
        let kf = f32x4_sub(ts, shift);
        let hi = |v: v128| f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(v, v));
        let (z0, z1) = (f64x2_promote_low_f32x4(x), hi(x));
        let (k0, k1) = (f64x2_promote_low_f32x4(kf), hi(kf));
        let ln2n = f64x2_splat(LN2_N);
        let p0 = poly2(f64x2_sub(z0, f64x2_mul(k0, ln2n)));
        let p1 = poly2(f64x2_sub(z1, f64x2_mul(k1, ln2n)));
        let j = v128_and(ts, u32x4_splat(127));
        let y0 = f64x2_mul(f64x2(th(u32x4_extract_lane::<0>(j)), th(u32x4_extract_lane::<1>(j))), p0);
        let y1 = f64x2_mul(f64x2(th(u32x4_extract_lane::<2>(j)), th(u32x4_extract_lane::<3>(j))), p1);
        let near = i32x4_shuffle::<0, 2, 4, 6>(near2(y0), near2(y1));
        let f = i32x4_shuffle::<0, 1, 4, 5>(f32x4_demote_f64x2_zero(y0), f32x4_demote_f64x2_zero(y1));
        let scaled = i32x4_add(f, i32x4_shl(v128_and(ts, u32x4_splat(!127)), 16));
        let inr = f32x4_le(f32x4_abs(x), f32x4_splat(FAST_MAX));
        let low = f32x4_lt(x, f32x4_splat(ZERO_BELOW));
        (v128_andnot(scaled, low), v128_andnot(v128_or(near, v128_not(inr)), low))
    }

    /// `exp_sub` for whole groups of four; the lanes left to `exp_f32` keep x.
    pub(super) fn exp_sub(v: &mut [f32], sub: f32) -> usize {
        let n = v.len() / 4 * 4;
        let p = v.as_mut_ptr();
        let s = f32x4_splat(sub);
        // SAFETY: i + 4 <= n <= v.len() (`by_groups`); unaligned loads and stores.
        let group = |i: usize| unsafe {
            let x = f32x4_sub(v128_load(p.add(i) as *const v128), s);
            let (e, slow) = exp4(x);
            v128_store(p.add(i) as *mut v128, v128_bitselect(x, e, slow));
            i32x4_bitmask(slow) as u64
        };
        // SAFETY: i < n.
        by_groups::<L, S>(n, group, |i| unsafe { *p.add(i) = exp_f32(*p.add(i)) });
        n
    }

    /// `swiglu` for whole groups of four; the lanes left to `exp_f32` keep g.
    pub(super) fn swiglu(g: &mut [f32], u: &[f32]) -> usize {
        let n = g.len() / 4 * 4;
        let (p, q) = (g.as_mut_ptr(), u.as_ptr());
        let one = f32x4_splat(1.0);
        // SAFETY: i + 4 <= n <= g.len() == u.len(); unaligned loads and stores.
        let group = |i: usize| unsafe {
            let gv = v128_load(p.add(i) as *const v128);
            let (e, slow) = exp4(f32x4_neg(gv));
            let r = f32x4_mul(f32x4_div(gv, f32x4_add(one, e)), v128_load(q.add(i) as *const v128));
            v128_store(p.add(i) as *mut v128, v128_bitselect(gv, r, slow));
            i32x4_bitmask(slow) as u64
        };
        // SAFETY: i < n.
        by_groups::<L, S>(n, group, |i| unsafe { *p.add(i) = *p.add(i) / (1.0 + exp_f32(-*p.add(i))) * *q.add(i) });
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A reference that is correct by construction: e^x in 120-bit fixed point
    // (integers only), with a bound on its error, rounded to f32 by its bits.
    // An input whose value is within the bound of a midpoint would fail the
    // test rather than be guessed (none is).

    /// Fraction bits of the fixed-point numbers.
    const FB: u32 = 120;
    /// A bound on the reference's error, in units of 2^-120 of e^r (the
    /// analysis below gives under 2^11).
    const REF_ERR: u128 = 1 << 14;

    /// floor(a * b / 2^120), for a, b < 2^122.
    fn mul_fx(a: u128, b: u128) -> u128 {
        let (a1, a0) = (a >> 64, a & u64::MAX as u128);
        let (b1, b0) = (b >> 64, b & u64::MAX as u128);
        let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
        let mid = (p00 >> 64) + (p01 & u64::MAX as u128) + (p10 & u64::MAX as u128);
        let lo = (mid << 64) | (p00 & u64::MAX as u128);
        let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
        (hi << (128 - FB)) | (lo >> FB)
    }

    struct Fx {
        /// ln 2 * 2^120, at most 3 below the true value (floors only).
        ln2: u128,
        /// floor(2^120 / n!), within 2 of the true value.
        inv_fact: Vec<u128>,
    }

    /// Terms of e^r's series, r < ln 2: 0.7^35/35! < 2^-150.
    const TERMS: usize = 35;

    impl Fx {
        fn new() -> Fx {
            // ln 2 = 2 atanh(1/3) = 2 sum 1/((2n+1) 3^(2n+1)), at 2^-126 then
            // cut to 2^-120: each floor loses under one unit at 2^-126.
            let mut t = (1u128 << 126) / 3;
            let (mut s, mut n) = (t, 1u128);
            loop {
                t /= 9;
                if t == 0 {
                    break;
                }
                s += t / (2 * n + 1);
                n += 1;
            }
            let ln2 = (2 * s) >> 6;
            // The first 120 bits of ln 2, as published.
            assert!(0x00b1_7217_f7d1_cf79_abc9_e3b3_9803_f2f6u128 - ln2 <= 3, "ln 2: {ln2:x}");
            let mut inv_fact = vec![1u128 << FB];
            for n in 1..=TERMS as u128 {
                let last = *inv_fact.last().unwrap();
                inv_fact.push(last / n);
            }
            Fx { ln2, inv_fact }
        }

        /// e^r * 2^120 for 0 <= r < ln 2 (r in units of 2^-120): the Horner
        /// sum of the series, each step's floor and each coefficient off by
        /// at most 2 units, carried with factor r < 0.7: under 10 units.
        fn exp(&self, r: u128) -> u128 {
            let mut p = self.inv_fact[TERMS];
            for n in (0..TERMS).rev() {
                p = self.inv_fact[n] + mul_fx(p, r);
            }
            p
        }
    }

    /// e^x correctly rounded, or None when the reference cannot tell.
    fn reference(fx: &Fx, x: f32) -> Option<f32> {
        if x.is_nan() {
            return Some(f32::NAN);
        }
        // e^x is increasing, and e^120 overflows, e^-120 rounds to 0
        // (`the_reference_saturates` checks both).
        if x > 120.0 {
            return Some(f32::INFINITY);
        }
        if x < -120.0 {
            return Some(0.0);
        }
        // For 0 < x < 2^-26, 1 < e^x < 1 + 2^-26 + 2^-52, below the midpoint
        // 1 + 2^-24; for -2^-26 < x <= 0, 1 - 2^-26 < e^x <= 1, above 1 - 2^-25.
        if x.abs() < 1.0 / (1u64 << 26) as f32 {
            return Some(1.0);
        }
        // x = m 2^e exactly, e >= -49 here, so x * 2^120 is an integer.
        let bits = x.to_bits();
        let ex = ((bits >> 23) & 0xff) as i32;
        let m = ((bits & 0x7f_ffff) | 0x80_0000) as i128;
        let e = ex - 150;
        let mut xf = m << (e + FB as i32);
        if x < 0.0 {
            xf = -xf;
        }
        // r = x - k ln 2 in [0, ln 2); the error of k ln 2 is at most 3|k| <= 540.
        let mut k = (x as f64 / std::f64::consts::LN_2).floor() as i128;
        let ln2 = fx.ln2 as i128;
        let mut r = xf - k * ln2;
        while r < 0 {
            k -= 1;
            r += ln2;
        }
        while r >= ln2 {
            k += 1;
            r -= ln2;
        }
        // v = e^r * 2^120 within 2 * 540 + 10 < 2^11 units: e^x = v 2^(k - 120).
        let v = fx.exp(r as u128);
        let b = 127 - v.leading_zeros() as i32;
        // f32 keeps 24 bits, or the bits down to 2^-149: drop `shift` bits of v.
        let k = k as i32;
        let shift = (b - 23).max(-(k + 29));
        let (q, rem, half) = if shift >= 128 {
            (0, v, 1u128 << 127)
        } else {
            (v >> shift, v & ((1u128 << shift) - 1), 1u128 << (shift - 1))
        };
        if rem.abs_diff(half) <= REF_ERR {
            return None;
        }
        let q = q + (rem > half) as u128;
        // q 2^(shift + k - 120), exact in f64; rounding it to f32 only
        // overflows (at 2^128).
        let p = shift + k - FB as i32;
        Some((q as f64 * f64::from_bits(((1023 + p) as u64) << 52)) as f32)
    }

    fn same(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// The NaN rule: the input made quiet.
    fn nan_ok(x: f32, e: f32) -> bool {
        e.to_bits() == x.to_bits() | 0x0040_0000
    }

    fn specials() -> Vec<f32> {
        let mut v = vec![
            0.0, -0.0, 1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN, f32::from_bits(0x7f80_0001), f32::from_bits(0xff80_1234),
            f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::from_bits(1), f32::from_bits(0x8000_0001), f32::MAX, f32::MIN,
            87.0, -87.0, 88.72283, 88.72284, 88.7229, 89.0, 89.5, -87.33654, -87.3366, -103.97, -103.972_08, -103.972_07, -104.0, -104.5, -120.0, 120.0,
        ];
        let edges = [87.0f32, -87.0, 88.722_84, -87.336_55, -103.972_08, -104.0, 1.0 / (1 << 24) as f32, -1.0 / (1 << 25) as f32];
        for e in edges {
            for d in -40i32..=40 {
                v.push(f32::from_bits(e.to_bits().wrapping_add_signed(d)));
            }
        }
        v
    }

    /// Every available path over `xs`, each value against the scalar one.
    fn paths_match(xs: &[f32]) {
        let want: Vec<f32> = xs.iter().map(|&x| exp_f32(x)).collect();
        for p in Path::ALL.into_iter().filter(|p| p.available()) {
            // Several offsets, so that each input is in every lane and in the tail.
            for off in 0..4 {
                let mut v = xs[off..].to_vec();
                exp_sub_on(p, &mut v, 0.0);
                for (i, (&g, &w)) in v.iter().zip(&want[off..]).enumerate() {
                    assert!(same(g, w), "{p:?}: e^{:e} ({:#x}) = {g:e}, scalar {w:e}", xs[off + i], xs[off + i].to_bits());
                }
            }
        }
    }

    #[test]
    fn the_table_is_2_to_the_j_over_128() {
        let fx = Fx::new();
        for j in 0..128u128 {
            // 2^(j/128) = e^(j ln2 / 128), within 20 units of 2^-120.
            let want = fx.exp(j * fx.ln2 / 128);
            // TH + TL in units of 2^-120 (TL's bits below 2^-120 dropped).
            let got = to_fx(TH[j as usize]) + to_fx(TL[j as usize]);
            assert!((got - want as i128).abs() < 1 << 18, "2^({j}/128): off by {} units of 2^-120", got - want as i128);
            // TH rounded to nearest: |TL| at most half its last place.
            assert!(TL[j as usize].abs() <= f64::from_bits(TH[j as usize].to_bits() & 0x7ff0_0000_0000_0000) * f64::EPSILON / 2.0);
        }
    }

    /// v in units of 2^-120, exactly when v's last bit is at 2^-120 or above.
    fn to_fx(v: f64) -> i128 {
        if v == 0.0 {
            return 0;
        }
        let b = v.to_bits();
        let e = ((b >> 52) & 0x7ff) as i32 - 1075 + FB as i32;
        let m = ((b & ((1 << 52) - 1)) | (1 << 52)) as i128;
        let m = if e >= 0 { m << e } else { m >> -e };
        if v < 0.0 { -m } else { m }
    }

    #[test]
    fn the_constants() {
        let fx = Fx::new();
        // ln2/128 = L_HI + L_LO (to L_LO's rounding, 2^-99), LN2_N to nearest
        // (2^-61), L_HI's last 15 bits zero.
        let l = (fx.ln2 >> 7) as i128;
        assert!((to_fx(L_HI) + to_fx(L_LO) - l).abs() < 1 << 22);
        assert!((to_fx(LN2_N) - l).abs() < 1 << 59);
        assert_eq!(L_HI.to_bits() & ((1 << 15) - 1), 0);
        assert!((INV_N64 * LN2_N - 1.0).abs() < 1e-15 && (INV_N32 as f64 * LN2_N - 1.0).abs() < 1e-7);
    }

    #[test]
    fn the_reference_saturates() {
        let fx = Fx::new();
        assert_eq!(reference(&fx, 120.0), Some(f32::INFINITY));
        assert_eq!(reference(&fx, -120.0), Some(0.0));
        assert_eq!(reference(&fx, 1.0), Some(std::f32::consts::E));
        assert_eq!(reference(&fx, 1.0 / (1u64 << 26) as f32), Some(1.0));
    }

    #[test]
    fn special_inputs() {
        let fx = Fx::new();
        for x in specials() {
            let e = exp_f32(x);
            if x.is_nan() {
                assert!(nan_ok(x, e), "e^{x:?} = {:#x}", e.to_bits());
                assert!(nan_ok(x, accurate(x)));
            } else {
                let want = reference(&fx, x).expect("decided");
                assert!(same(e, want), "e^{x:e} = {e:e}, want {want:e}");
                assert!(same(accurate(x), want), "accurate e^{x:e}");
            }
        }
        assert_eq!(exp_f32(0.0), 1.0);
        assert_eq!(exp_f32(-0.0), 1.0);
        assert_eq!(exp_f32(f32::NEG_INFINITY).to_bits(), 0);
        assert_eq!(exp_f32(-200.0).to_bits(), 0);
        assert_eq!(exp_f32(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp_f32(100.0), f32::INFINITY);
        paths_match(&specials());
    }

    /// A spread of inputs from -104 to 89 (every 509th f32 there, some
    /// million), and a sample against the reference.
    #[test]
    fn the_paths_agree_over_the_useful_range() {
        let fx = Fx::new();
        let mut xs = Vec::new();
        let (lo, hi) = (89.0f32.to_bits(), (-104.0f32).to_bits());
        let mut b = 0;
        while b <= hi - (1 << 31) {
            xs.push(f32::from_bits((1 << 31) + b));
            b += 509;
        }
        b = 0;
        while b <= lo {
            xs.push(f32::from_bits(b));
            b += 509;
        }
        xs.extend(specials());
        assert!(xs.len() > 4_000_000);
        paths_match(&xs);
        // Swiglu on every path, the same values as the scalar expression.
        let u: Vec<f32> = xs.iter().map(|&x| 1.0 - x / 64.0).collect();
        let want: Vec<f32> = xs.iter().zip(&u).map(|(&g, &u)| g / (1.0 + exp_f32(-g)) * u).collect();
        for p in Path::ALL.into_iter().filter(|p| p.available()) {
            let mut g = xs.clone();
            swiglu_on(p, &mut g, &u);
            assert!(g.iter().zip(&want).all(|(&a, &b)| same(a, b)), "{p:?}: swiglu");
        }
        for &x in xs.iter().step_by(97) {
            let want = reference(&fx, x).expect("decided");
            assert!(same(exp_f32(x), want), "e^{x:e} ({:#x}) = {:e}, want {want:e}", x.to_bits(), exp_f32(x));
        }
    }

    /// Every f32, on the scalar function, its accurate path alone and every
    /// available vector path, against the reference; and how many differ from
    /// the platform's `f32::exp` (for information). About a minute on 8 threads:
    /// `cargo test -p airt-engine --release -- --ignored every_input --nocapture`.
    #[test]
    #[ignore]
    fn every_input_is_correctly_rounded() {
        let fx = Fx::new();
        let start = std::time::Instant::now();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8) as u64;
        let chunks = 1u64 << 12;
        let next = std::sync::atomic::AtomicU64::new(0);
        let paths: Vec<Path> = Path::ALL.into_iter().filter(|&p| p != Path::Scalar && p.available()).collect();
        let (bad, libm, slow) = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads)
                .map(|_| {
                    s.spawn(|| {
                        let (mut bad, mut libm, mut slow) = (Vec::new(), 0u64, 0u64);
                        let mut buf = vec![0f32; ((1u64 << 32) / chunks) as usize];
                        loop {
                            let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if c >= chunks {
                                break;
                            }
                            let base = c * (1 << 32) / chunks;
                            let mut want = Vec::with_capacity(buf.len());
                            for i in 0..buf.len() as u64 {
                                let x = f32::from_bits((base + i) as u32);
                                let w = reference(&fx, x);
                                let e = exp_f32(x);
                                let ok = match w {
                                    None => false,
                                    Some(w) if x.is_nan() => nan_ok(x, e) && nan_ok(x, accurate(x)) && w.is_nan(),
                                    Some(w) => same(e, w) && same(accurate(x), w),
                                };
                                if !ok && bad.len() < 20 {
                                    bad.push((x.to_bits(), e.to_bits(), w.map(f32::to_bits)));
                                }
                                if !x.is_nan() && x.exp().to_bits() != e.to_bits() {
                                    libm += 1;
                                }
                                if x.abs() <= FAST_MAX && fast(x).1 {
                                    slow += 1;
                                }
                                want.push(e);
                            }
                            for &p in &paths {
                                for (i, v) in buf.iter_mut().enumerate() {
                                    *v = f32::from_bits((base + i as u64) as u32);
                                }
                                exp_sub_on(p, &mut buf, 0.0);
                                for (i, (&g, &w)) in buf.iter().zip(&want).enumerate() {
                                    if !same(g, w) && bad.len() < 20 {
                                        bad.push(((base + i as u64) as u32, g.to_bits(), Some(w.to_bits())));
                                    }
                                }
                            }
                        }
                        (bad, libm, slow)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).fold((Vec::new(), 0, 0), |mut a, b| {
                a.0.extend(b.0);
                (a.0, a.1 + b.1, a.2 + b.2)
            })
        });
        println!(
            "all 2^32 inputs, paths scalar, accurate {paths:?}, {:.0} s on {threads} threads: {} wrong; {libm} differ from this platform's f32::exp; {slow} fast-path inputs went to the accurate path",
            start.elapsed().as_secs_f64(),
            bad.len()
        );
        assert!(bad.is_empty(), "wrong (input, got, want): {:x?}", bad);
    }
}
