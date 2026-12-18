//! Small state machines and reductions used by the Python application loop.

/// Update the adaptive detection cadence without allocating or calling Python.
/// The returned values are slow streak, fast streak, detection interval and
/// an action: 1 = increase interval, -1 = decrease interval, 0 = no change.
pub fn adapt_update(
    adaptive: bool,
    frame_ms: f64,
    target_fps: f64,
    current_every: i32,
    base_every: i32,
    max_every: i32,
    mut slow_streak: i32,
    mut fast_streak: i32,
) -> [i32; 4] {
    if !adaptive {
        return [slow_streak, fast_streak, current_every, 0];
    }

    let budget = 1000.0 / target_fps;
    let mut current_every = current_every;
    let mut action = 0;
    if frame_ms > budget * 1.25 {
        slow_streak += 1;
        fast_streak = 0;
    } else if frame_ms < budget * 0.6 {
        fast_streak += 1;
        slow_streak = 0;
    } else {
        slow_streak = 0;
        fast_streak = 0;
    }

    if slow_streak >= 15 && current_every < max_every {
        current_every += 1;
        slow_streak = 0;
        action = 1;
    } else if fast_streak >= 90 && current_every > base_every {
        current_every -= 1;
        fast_streak = 0;
        action = -1;
    }
    [slow_streak, fast_streak, current_every, action]
}

/// Stateful adapter used by the application loop. Configuration is stored in
/// Rust so each frame needs only a handle, timestamp and current interval.
pub struct AdaptiveController {
    adaptive: bool,
    target_fps: f64,
    base_every: i32,
    max_every: i32,
    current_every: i32,
    slow_streak: i32,
    fast_streak: i32,
}

impl AdaptiveController {
    pub fn new(
        adaptive: bool,
        target_fps: f64,
        base_every: i32,
        max_every: i32,
        current_every: i32,
        slow_streak: i32,
        fast_streak: i32,
    ) -> Self {
        Self {
            adaptive, target_fps, base_every, max_every, current_every,
            slow_streak, fast_streak,
        }
    }

    pub fn call(&mut self, frame_ms: f64, current_every: i32) -> [i32; 4] {
        // Keep compatibility with code that changes the tracker's cadence
        // directly instead of going through _adapt().
        self.current_every = current_every;
        let result = adapt_update(
            self.adaptive, frame_ms, self.target_fps, self.current_every,
            self.base_every, self.max_every, self.slow_streak, self.fast_streak,
        );
        self.slow_streak = result[0];
        self.fast_streak = result[1];
        self.current_every = result[2];
        result
    }
}

/// Mean of finite FPS samples. Empty and all-invalid input produce 0, matching
/// the application's HUD behaviour. The caller owns the borrowed slice.
pub unsafe fn fps_mean(values: *const f64, len: usize) -> f64 {
    if len == 0 {
        return 0.0;
    }
    if values.is_null() {
        return f64::NAN;
    }
    let samples = unsafe { std::slice::from_raw_parts(values, len) };
    let mut sum = 0.0;
    let mut count = 0usize;
    for &value in samples {
        if value.is_finite() {
            sum += value;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

#[cfg(test)]
mod tests {
    use super::{adapt_update, fps_mean};

    #[test]
    fn adaptive_cadence_obeys_hysteresis() {
        let mut state = [0, 0, 1, 0];
        for _ in 0..15 {
            state = adapt_update(true, 100.0, 30.0, state[2], 1, 3, state[0], state[1]);
        }
        assert_eq!(state, [0, 0, 2, 1]);
        for _ in 0..90 {
            state = adapt_update(true, 1.0, 30.0, state[2], 1, 3, state[0], state[1]);
        }
        assert_eq!(state, [0, 0, 1, -1]);
    }

    #[test]
    fn fps_mean_ignores_non_finite_samples() {
        let values = [30.0, f64::NAN, f64::INFINITY, 40.0];
        let mean = unsafe { fps_mean(values.as_ptr(), values.len()) };
        assert!((mean - 35.0).abs() < 1e-12);
        assert_eq!(unsafe { fps_mean(values.as_ptr(), 0) }, 0.0);
    }
}
