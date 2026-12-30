//! C ABI for the Python/NumPy front end.
//!
//! No Python C API or third-party Rust crates are required. All pointers are
//! borrowed for the duration of a call; stateful filters use opaque handles.

mod app;
mod filters;
mod gestures;
mod hand;

use std::os::raw::{c_int, c_void};

#[repr(C)]
pub struct PointSmootherResult {
    pub x: f64,
    pub y: f64,
    pub jumped: c_int,
    pub status: c_int,
}

#[repr(C)]
pub struct HandMetricsResult {
    pub palm_size: f64,
    pub center_x: f64,
    pub center_y: f64,
    pub pinch_distance: f64,
    pub status: c_int,
}

#[repr(C)]
pub struct MlpPredictResult {
    pub index: c_int,
    pub probability: f32,
    pub status: c_int,
}

#[repr(C)]
pub struct AdaptiveResult {
    pub slow_streak: c_int,
    pub fast_streak: c_int,
    pub detect_every_n: c_int,
    pub action: c_int,
    pub status: c_int,
}

// ---- LowPass ----
#[no_mangle]
pub extern "C" fn ht_lowpass_create() -> *mut c_void {
    Box::into_raw(Box::new(filters::LowPass::default())) as *mut c_void
}

#[no_mangle]
pub unsafe extern "C" fn ht_lowpass_call(handle: *mut c_void, x: f64, alpha: f64) -> f64 {
    if handle.is_null() {
        return f64::NAN;
    }
    (*(handle as *mut filters::LowPass)).call(x, alpha)
}

#[no_mangle]
pub unsafe extern "C" fn ht_lowpass_reset(handle: *mut c_void) {
    if !handle.is_null() {
        (*(handle as *mut filters::LowPass)).reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn ht_lowpass_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut filters::LowPass));
    }
}

// ---- OneEuroFilter ----
#[no_mangle]
pub extern "C" fn ht_one_euro_create(freq: f64, min_cutoff: f64, beta: f64, d_cutoff: f64) -> *mut c_void {
    Box::into_raw(Box::new(filters::OneEuroFilter::new(freq, min_cutoff, beta, d_cutoff))) as *mut c_void
}

#[no_mangle]
pub unsafe extern "C" fn ht_one_euro_call(handle: *mut c_void, x: f64, dt: f64, has_dt: c_int) -> f64 {
    if handle.is_null() {
        return f64::NAN;
    }
    (*(handle as *mut filters::OneEuroFilter)).call(x, dt, has_dt != 0)
}

#[no_mangle]
pub unsafe extern "C" fn ht_one_euro_reset(handle: *mut c_void) {
    if !handle.is_null() {
        (*(handle as *mut filters::OneEuroFilter)).reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn ht_one_euro_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut filters::OneEuroFilter));
    }
}

// ---- PointSmoother ----
#[no_mangle]
pub extern "C" fn ht_point_smoother_create(alpha: f64, max_jump: f64, use_one_euro: c_int, min_cutoff: f64, beta: f64) -> *mut c_void {
    Box::into_raw(Box::new(filters::PointSmoother::new(alpha, max_jump, use_one_euro != 0, min_cutoff, beta))) as *mut c_void
}

#[no_mangle]
pub unsafe extern "C" fn ht_point_smoother_call_fast(handle: *mut c_void, x: f64, y: f64, dt: f64, has_dt: c_int) -> PointSmootherResult {
    if handle.is_null() {
        return PointSmootherResult { x: f64::NAN, y: f64::NAN, jumped: 0, status: -1 };
    }
    let result = (*(handle as *mut filters::PointSmoother)).call(x, y, dt, has_dt != 0);
    PointSmootherResult { x: result[0], y: result[1], jumped: result[2] as c_int, status: 0 }
}

#[no_mangle]
pub unsafe extern "C" fn ht_point_smoother_reset(handle: *mut c_void) {
    if !handle.is_null() {
        (*(handle as *mut filters::PointSmoother)).reset();
    }
}

#[no_mangle]
pub unsafe extern "C" fn ht_point_smoother_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut filters::PointSmoother));
    }
}

// ---- Hand ----
#[no_mangle]
pub extern "C" fn ht_hand_normalized(input: *const f32, output: *mut f32) -> c_int {
    hand::normalize(input, output)
}

#[no_mangle]
pub extern "C" fn ht_hand_fingers(input: *const f32, output: *mut i32) -> c_int {
    hand::fingers(input, output)
}

#[no_mangle]
pub extern "C" fn ht_hand_metrics_fast(input: *const f32) -> HandMetricsResult {
    let mut values = [0.0f64; 4];
    let status = hand::metrics(input, values.as_mut_ptr());
    HandMetricsResult {
        palm_size: values[0], center_x: values[1], center_y: values[2],
        pinch_distance: values[3], status,
    }
}

// ---- MLP ----
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn ht_mlp_predict_fast(features: *const f32, w1: *const f32, b1: *const f32, w2: *const f32, b2: *const f32, mean: *const f32, std: *const f32, input_size: usize, hidden_size: usize, output_size: usize) -> MlpPredictResult {
    if output_size == 0 {
        return MlpPredictResult { index: -1, probability: f32::NAN, status: -1 };
    }
    let mut probabilities = vec![0.0f32; output_size];
    let status = gestures::mlp_predict(features, w1, b1, w2, b2, mean, std, input_size, hidden_size, output_size, probabilities.as_mut_ptr());
    if status != 0 {
        return MlpPredictResult { index: -1, probability: f32::NAN, status };
    }
    let mut best = 0usize;
    for i in 1..output_size {
        if probabilities[i] > probabilities[best] {
            best = i;
        }
    }
    MlpPredictResult { index: best as c_int, probability: probabilities[best], status: 0 }
}

// ---- Application state machines ----
#[no_mangle]
pub extern "C" fn ht_adapt_create(
    adaptive: c_int,
    target_fps: f64,
    base_every: c_int,
    max_every: c_int,
    current_every: c_int,
    slow_streak: c_int,
    fast_streak: c_int,
) -> *mut c_void {
    if adaptive != 0 && target_fps == 0.0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(app::AdaptiveController::new(
        adaptive != 0, target_fps, base_every, max_every, current_every,
        slow_streak, fast_streak,
    ))) as *mut c_void
}

#[no_mangle]
pub unsafe extern "C" fn ht_adapt_call_fast(
    handle: *mut c_void,
    frame_ms: f64,
    current_every: c_int,
) -> AdaptiveResult {
    if handle.is_null() {
        return AdaptiveResult {
            slow_streak: 0, fast_streak: 0, detect_every_n: current_every,
            action: 0, status: -1,
        };
    }
    let result = (*(handle as *mut app::AdaptiveController)).call(frame_ms, current_every);
    AdaptiveResult {
        slow_streak: result[0], fast_streak: result[1], detect_every_n: result[2],
        action: result[3], status: 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn ht_adapt_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut app::AdaptiveController));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ht_fps_mean(values: *const f64, len: usize) -> f64 {
    app::fps_mean(values, len)
}
