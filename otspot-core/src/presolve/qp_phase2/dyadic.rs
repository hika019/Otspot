//! Bounded exact arithmetic on binary64 input. Overflow leaves a row undecided.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(in crate::presolve) struct Dyadic(i128, i32);

impl Dyadic {
    pub const ZERO: Self = Self(0, 0);
    pub const ONE: Self = Self(1, 0);

    fn normalized(a: i128, e: i32) -> Option<Self> {
        if a == 0 {
            return Some(Self::ZERO);
        }
        let zeros = a.trailing_zeros();
        Some(Self(a >> zeros, e.checked_add(zeros as i32)?))
    }

    pub fn from_finite(x: f64) -> Self {
        debug_assert!(x.is_finite());
        let bits = x.to_bits();
        let raw = ((bits >> 52) & 2047) as i32;
        let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(raw != 0) << 52);
        let sign = if x.is_sign_negative() { -1 } else { 1 };
        Self::normalized(sign * i128::from(mantissa), raw.max(1) - 1023 - 52)
            .expect("binary64 exponent fits i32")
    }

    pub fn mul(self, other: Self) -> Option<Self> {
        if self == Self::ZERO || other == Self::ZERO {
            return Some(Self::ZERO);
        }
        Some(Self(
            self.0.checked_mul(other.0)?,
            self.1.checked_add(other.1)?,
        ))
    }

    pub fn neg(self) -> Self {
        // Nonzero significands are odd, hence never i128::MIN.
        Self(-self.0, self.1)
    }

    pub fn add(self, other: Self) -> Option<Self> {
        if self == Self::ZERO {
            return Some(other);
        }
        if other == Self::ZERO {
            return Some(self);
        }
        let (lo, hi) = if self.1 <= other.1 {
            (self, other)
        } else {
            (other, self)
        };
        let shift = hi.1.checked_sub(lo.1)? as u32;
        let aligned = hi.0.checked_shl(shift)?;
        if aligned >> shift != hi.0 {
            return None;
        }
        Self::normalized(lo.0.checked_add(aligned)?, lo.1)
    }
}
