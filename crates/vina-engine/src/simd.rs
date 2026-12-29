//! Eight-lane `f32` vectors and run-time instruction-set selection.
//!
//! Kernels are written once, generic over [`V8`], and compiled for each
//! instruction set through [`multiversion!`].

/// Instruction sets with a dedicated code path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// AVX2 and FMA plus the 256-bit VNNI dot product (Intel 12th gen, Zen 5).
    AvxVnni,
    /// AVX2 and FMA (Intel since 2013, every Zen).
    Avx2,
    /// 128-bit NEON: every 64-bit ARM CPU.
    Neon,
    /// Plain Rust; whatever the compiler makes of it.
    Portable,
}

impl Isa {
    pub fn detect() -> Self {
        static ISA: std::sync::OnceLock<Isa> = std::sync::OnceLock::new();
        *ISA.get_or_init(|| {
            let wanted = std::env::var("VINA_ISA").unwrap_or_default();
            let best = Self::best();
            match wanted.as_str() {
                "portable" => Isa::Portable,
                "avx2" if best == Isa::AvxVnni => Isa::Avx2,
                _ => best,
            }
        })
    }

    #[cfg(target_arch = "x86_64")]
    fn best() -> Self {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            if is_x86_feature_detected!("avxvnni") {
                return Isa::AvxVnni;
            }
            return Isa::Avx2;
        }
        Isa::Portable
    }

    #[cfg(target_arch = "aarch64")]
    fn best() -> Self {
        Isa::Neon
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    fn best() -> Self {
        Isa::Portable
    }

    pub fn name(self) -> &'static str {
        match self {
            Isa::AvxVnni => "AVX2 + VNNI",
            Isa::Avx2 => "AVX2",
            Isa::Neon => "NEON",
            Isa::Portable => "portable",
        }
    }
}

/// Eight `f32` lanes.
///
/// # Safety
/// Every method requires the instruction set the implementation is named
/// after; pointers must be valid for eight values.
#[allow(clippy::missing_safety_doc)]
pub trait V8: Copy {
    unsafe fn splat(v: f32) -> Self;
    unsafe fn load(p: *const f32) -> Self;
    unsafe fn store(self, p: *mut f32);
    /// Eight bfloat16 values.
    unsafe fn load_half(p: *const u16) -> Self;
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn mul(self, o: Self) -> Self;
    unsafe fn div(self, o: Self) -> Self;
    unsafe fn max(self, o: Self) -> Self;
    unsafe fn min(self, o: Self) -> Self;
    /// `self * a + b`
    unsafe fn mul_add(self, a: Self, b: Self) -> Self;
    unsafe fn round(self) -> Self;
    /// `2^self` for integral lanes in `-126..=127`.
    unsafe fn exp2i(self) -> Self;
    unsafe fn sum(self) -> f32;
    /// Round to the nearest integer and write 32 lanes as bytes, each offset by
    /// `bias`. Lanes must lie in `-128..=127`.
    unsafe fn store_bytes(v: [Self; 4], bias: u8, p: *mut u8);
}

#[derive(Clone, Copy)]
pub struct Plain([f32; 8]);

macro_rules! lanes {
    ($f:expr) => {{
        let mut o = [0f32; 8];
        for (i, v) in o.iter_mut().enumerate() {
            *v = $f(i);
        }
        Plain(o)
    }};
}

impl V8 for Plain {
    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        Plain([v; 8])
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        Plain(std::ptr::read_unaligned(p.cast()))
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        std::ptr::write_unaligned(p.cast(), self.0)
    }
    #[inline(always)]
    unsafe fn load_half(p: *const u16) -> Self {
        lanes!(|i| f32::from_bits((p.add(i).read_unaligned() as u32) << 16))
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        lanes!(|i| self.0[i] + o.0[i])
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        lanes!(|i| self.0[i] - o.0[i])
    }
    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        lanes!(|i| self.0[i] * o.0[i])
    }
    #[inline(always)]
    unsafe fn div(self, o: Self) -> Self {
        lanes!(|i| self.0[i] / o.0[i])
    }
    #[inline(always)]
    unsafe fn max(self, o: Self) -> Self {
        lanes!(|i: usize| if self.0[i] > o.0[i] { self.0[i] } else { o.0[i] })
    }
    #[inline(always)]
    unsafe fn min(self, o: Self) -> Self {
        lanes!(|i: usize| if self.0[i] < o.0[i] { self.0[i] } else { o.0[i] })
    }
    #[inline(always)]
    unsafe fn mul_add(self, a: Self, b: Self) -> Self {
        lanes!(|i| self.0[i] * a.0[i] + b.0[i])
    }
    #[inline(always)]
    unsafe fn round(self) -> Self {
        // Adding 1.5 * 2^23 pushes the fraction out of the mantissa.
        const M: f32 = 12_582_912.0;
        lanes!(|i: usize| (self.0[i] + M) - M)
    }
    #[inline(always)]
    unsafe fn exp2i(self) -> Self {
        lanes!(|i: usize| f32::from_bits((((self.0[i] as i32) + 127) as u32) << 23))
    }
    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        self.0.iter().sum()
    }
    #[inline(always)]
    unsafe fn store_bytes(v: [Self; 4], bias: u8, p: *mut u8) {
        for (k, v) in v.into_iter().enumerate() {
            for (i, v) in v.round().0.into_iter().enumerate() {
                *p.add(k * 8 + i) = (v as i32 as u8).wrapping_add(bias);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::V8;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct Avx(__m256);

    impl V8 for Avx {
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            Avx(_mm256_set1_ps(v))
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            Avx(_mm256_loadu_ps(p))
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            _mm256_storeu_ps(p, self.0)
        }
        #[inline(always)]
        unsafe fn load_half(p: *const u16) -> Self {
            let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()));
            Avx(_mm256_castsi256_ps(_mm256_slli_epi32::<16>(v)))
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            Avx(_mm256_add_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            Avx(_mm256_sub_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            Avx(_mm256_mul_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn div(self, o: Self) -> Self {
            Avx(_mm256_div_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn max(self, o: Self) -> Self {
            Avx(_mm256_max_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn min(self, o: Self) -> Self {
            Avx(_mm256_min_ps(self.0, o.0))
        }
        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            Avx(_mm256_fmadd_ps(self.0, a.0, b.0))
        }
        #[inline(always)]
        unsafe fn round(self) -> Self {
            Avx(_mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0))
        }
        #[inline(always)]
        unsafe fn exp2i(self) -> Self {
            let e = _mm256_add_epi32(_mm256_cvtps_epi32(self.0), _mm256_set1_epi32(127));
            Avx(_mm256_castsi256_ps(_mm256_slli_epi32::<23>(e)))
        }
        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            let h = _mm_add_ps(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps::<1>(self.0));
            let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps::<1>(h, h)))
        }
        #[inline(always)]
        unsafe fn store_bytes(v: [Self; 4], bias: u8, p: *mut u8) {
            // The default rounding mode is to nearest, ties to even.
            let [a, b, c, d] = v.map(|v| _mm256_cvtps_epi32(v.0));
            let bytes = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
            // Packing works per 128-bit half; put the groups of four in order.
            let bytes = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256(p.cast(), _mm256_add_epi8(bytes, _mm256_set1_epi8(bias as i8)));
        }
    }
}
#[cfg(target_arch = "x86_64")]
pub use x86::Avx;

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::V8;
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub struct Neon(float32x4_t, float32x4_t);

    macro_rules! both {
        ($op:ident, $a:expr, $b:expr) => {
            Neon($op($a.0, $b.0), $op($a.1, $b.1))
        };
    }

    impl V8 for Neon {
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            Neon(vdupq_n_f32(v), vdupq_n_f32(v))
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            Neon(vld1q_f32(p), vld1q_f32(p.add(4)))
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            vst1q_f32(p, self.0);
            vst1q_f32(p.add(4), self.1)
        }
        #[inline(always)]
        unsafe fn load_half(p: *const u16) -> Self {
            let half = |v| vreinterpretq_f32_u32(vshll_n_u16::<16>(v));
            Neon(half(vld1_u16(p)), half(vld1_u16(p.add(4))))
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            both!(vaddq_f32, self, o)
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            both!(vsubq_f32, self, o)
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            both!(vmulq_f32, self, o)
        }
        #[inline(always)]
        unsafe fn div(self, o: Self) -> Self {
            both!(vdivq_f32, self, o)
        }
        #[inline(always)]
        unsafe fn max(self, o: Self) -> Self {
            both!(vmaxq_f32, self, o)
        }
        #[inline(always)]
        unsafe fn min(self, o: Self) -> Self {
            both!(vminq_f32, self, o)
        }
        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            Neon(vfmaq_f32(b.0, self.0, a.0), vfmaq_f32(b.1, self.1, a.1))
        }
        #[inline(always)]
        unsafe fn round(self) -> Self {
            Neon(vrndnq_f32(self.0), vrndnq_f32(self.1))
        }
        #[inline(always)]
        unsafe fn exp2i(self) -> Self {
            let f = |v| vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(v), vdupq_n_s32(127))));
            Neon(f(self.0), f(self.1))
        }
        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            vaddvq_f32(vaddq_f32(self.0, self.1))
        }
        #[inline(always)]
        unsafe fn store_bytes(v: [Self; 4], bias: u8, p: *mut u8) {
            let half = |v: Self| vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(v.0)), vqmovn_s32(vcvtnq_s32_f32(v.1)));
            for k in 0..2 {
                let bytes = vcombine_s8(vqmovn_s16(half(v[k * 2])), vqmovn_s16(half(v[k * 2 + 1])));
                vst1q_u8(p.add(k * 16), vaddq_u8(vreinterpretq_u8_s8(bytes), vdupq_n_u8(bias)));
            }
        }
    }
}
#[cfg(target_arch = "aarch64")]
pub use arm::Neon;

/// Define `pub fn name(args)` that runs the generic `unsafe fn imp<V: V8>` for
/// the instruction set found at run time.
macro_rules! multiversion {
    ($(#[$m:meta])* $vis:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? = $imp:ident;) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx($($a: $t),*) $(-> $r)? { $imp::<$crate::simd::Avx>($($a),*) }
                if matches!($crate::simd::Isa::detect(), $crate::simd::Isa::AvxVnni | $crate::simd::Isa::Avx2) {
                    // SAFETY: the features were detected.
                    return unsafe { avx($($a),*) };
                }
            }
            #[cfg(target_arch = "aarch64")]
            if $crate::simd::Isa::detect() == $crate::simd::Isa::Neon {
                // SAFETY: NEON is part of the aarch64 baseline.
                return unsafe { $imp::<$crate::simd::Neon>($($a),*) };
            }
            // SAFETY: plain Rust, no instruction-set requirement.
            unsafe { $imp::<$crate::simd::Plain>($($a),*) }
        }
    };
}
pub(crate) use multiversion;
