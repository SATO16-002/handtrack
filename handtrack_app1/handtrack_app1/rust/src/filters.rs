//! Stateful 1-Euro and point smoothing kernels.
//!
//! The Python API remains in `handtrack.filters`; this module owns only the
//! numerical state so a frame does not allocate temporary NumPy arrays.

use std::f64::consts::PI;

#[derive(Default)]
pub struct LowPass {
    y: Option<f64>,
}

impl LowPass {
    pub fn call(&mut self, x: f64, alpha: f64) -> f64 {
        self.y = Some(match self.y {
            None => x,
            Some(y) => alpha * x + (1.0 - alpha) * y,
        });
        self.y.unwrap()
    }

    pub fn reset(&mut self) {
        self.y = None;
    }
}

pub struct OneEuroFilter {
    freq: f64,
    min_cutoff: f64,
    beta: f64,
    d_cutoff: f64,
    x: LowPass,
    dx: LowPass,
    last: Option<f64>,
}

impl OneEuroFilter {
    pub fn new(freq: f64, min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self {
            freq,
            min_cutoff,
            beta,
            d_cutoff,
            x: LowPass::default(),
            dx: LowPass::default(),
            last: None,
        }
    }

    fn alpha(cutoff: f64, freq: f64) -> f64 {
        let tau = 1.0 / (2.0 * PI * cutoff);
        let te = 1.0 / freq.max(1e-6);
        1.0 / (1.0 + tau / te)
    }

    pub fn call(&mut self, x: f64, dt: f64, has_dt: bool) -> f64 {
        if has_dt && dt > 0.0 {
            self.freq = 1.0 / dt;
        }
        let prev = self.last.unwrap_or(x);
        let dx = (x - prev) * self.freq;
        let edx = self
            .dx
            .call(dx, Self::alpha(self.d_cutoff, self.freq));
        let cutoff = self.min_cutoff + self.beta * edx.abs();
        let out = self.x.call(x, Self::alpha(cutoff, self.freq));
        self.last = Some(x);
        out
    }

    pub fn reset(&mut self) {
        self.x.reset();
        self.dx.reset();
        self.last = None;
    }
}

pub struct PointSmoother {
    alpha: f64,
    max_jump: f64,
    use_one_euro: bool,
    fx: OneEuroFilter,
    fy: OneEuroFilter,
    ema_x: LowPass,
    ema_y: LowPass,
    prev: Option<(f64, f64)>,
}

impl PointSmoother {
    pub fn new(
        alpha: f64,
        max_jump: f64,
        use_one_euro: bool,
        min_cutoff: f64,
        beta: f64,
    ) -> Self {
        Self {
            alpha,
            max_jump,
            use_one_euro,
            fx: OneEuroFilter::new(30.0, min_cutoff, beta, 1.0),
            fy: OneEuroFilter::new(30.0, min_cutoff, beta, 1.0),
            ema_x: LowPass::default(),
            ema_y: LowPass::default(),
            prev: None,
        }
    }

    pub fn reset(&mut self) {
        self.fx.reset();
        self.fy.reset();
        self.ema_x.reset();
        self.ema_y.reset();
        self.prev = None;
    }

    pub fn call(&mut self, x: f64, y: f64, dt: f64, has_dt: bool) -> [f64; 3] {
        let mut jumped = false;
        if let Some((px, py)) = self.prev {
            if ((x - px).powi(2) + (y - py).powi(2)).sqrt() > self.max_jump {
                jumped = true;
                self.reset();
            }
        }
        self.prev = Some((x, y));

        let (sx, sy) = if self.use_one_euro {
            (self.fx.call(x, dt, has_dt), self.fy.call(y, dt, has_dt))
        } else {
            (
                self.ema_x.call(x, self.alpha),
                self.ema_y.call(y, self.alpha),
            )
        };
        [sx, sy, if jumped { 1.0 } else { 0.0 }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_pass_starts_at_input() {
        let mut f = LowPass::default();
        assert_eq!(f.call(4.0, 0.25), 4.0);
        assert_eq!(f.call(8.0, 0.25), 5.0);
    }

    #[test]
    fn point_smoother_marks_teleport() {
        let mut s = PointSmoother::new(0.4, 100.0, true, 1.2, 0.03);
        s.call(100.0, 100.0, 1.0 / 30.0, true);
        assert_eq!(s.call(600.0, 400.0, 1.0 / 30.0, true)[2], 1.0);
    }
}
