//! Pose smoothing, upper-body measurements and hand/pose wrist fusion.

use crate::filters::OneEuroFilter;

pub const TRACKED: [usize; 9] = [0, 7, 8, 11, 12, 13, 14, 15, 16];
pub const L_SHOULDER: usize = 11;
pub const R_SHOULDER: usize = 12;
pub const L_ELBOW: usize = 13;
pub const R_ELBOW: usize = 14;
pub const L_WRIST: usize = 15;
pub const R_WRIST: usize = 16;

pub struct PoseSmoother {
    n: usize,
    fx: Vec<OneEuroFilter>,
    fy: Vec<OneEuroFilter>,
}

impl PoseSmoother {
    pub fn new(min_cutoff: f64, beta: f64, n: usize) -> Self {
        Self {
            n,
            fx: (0..n)
                .map(|_| OneEuroFilter::new(30.0, min_cutoff, beta, 1.0))
                .collect(),
            fy: (0..n)
                .map(|_| OneEuroFilter::new(30.0, min_cutoff, beta, 1.0))
                .collect(),
        }
    }

    pub fn reset(&mut self) {
        for f in &mut self.fx {
            f.reset();
        }
        for f in &mut self.fy {
            f.reset();
        }
    }

    pub fn call(
        &mut self,
        points: *const f32,
        visibility: *const f32,
        n: usize,
        dt: f64,
        has_dt: bool,
        output: *mut f32,
    ) -> i32 {
        if points.is_null() || visibility.is_null() || output.is_null() || n != self.n {
            return -1;
        }
        // SAFETY: binding supplies n*3 points, n visibilities and n*3 output.
        let p = unsafe { std::slice::from_raw_parts(points, n * 3) };
        let vis = unsafe { std::slice::from_raw_parts(visibility, n) };
        let out = unsafe { std::slice::from_raw_parts_mut(output, n * 3) };
        out.copy_from_slice(p);
        for &i in &TRACKED {
            if i >= n {
                continue;
            }
            if vis[i] < 0.3 {
                self.fx[i].reset();
                self.fy[i].reset();
                continue;
            }
            out[i * 3] = self.fx[i].call(p[i * 3] as f64, dt, has_dt) as f32;
            out[i * 3 + 1] = self.fy[i].call(p[i * 3 + 1] as f64, dt, has_dt) as f32;
        }
        0
    }
}

fn visible(vis: &[f32], idx: usize, threshold: f32) -> bool {
    idx < vis.len() && vis[idx] >= threshold
}

fn point(p: &[f32], idx: usize) -> (f64, f64) {
    (p[idx * 3] as f64, p[idx * 3 + 1] as f64)
}

fn distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}

fn midpoint(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5)
}

fn elbow_angle(p: &[f32], vis: &[f32], shoulder: usize, elbow: usize, wrist: usize, threshold: f32) -> f64 {
    if !visible(vis, shoulder, threshold) || !visible(vis, elbow, threshold) || !visible(vis, wrist, threshold) {
        return f64::NAN;
    }
    let (sx, sy) = point(p, shoulder);
    let (ex, ey) = point(p, elbow);
    let (wx, wy) = point(p, wrist);
    let ax = sx - ex;
    let ay = sy - ey;
    let bx = wx - ex;
    let by = wy - ey;
    let na = (ax * ax + ay * ay).sqrt();
    let nb = (bx * bx + by * by).sqrt();
    if na < 1e-6 || nb < 1e-6 {
        return f64::NAN;
    }
    let cosine = ((ax * bx + ay * by) / (na * nb)).clamp(-1.0, 1.0);
    cosine.acos().to_degrees()
}

/// Compute all geometry used by Pose properties in one native pass.
/// Output layout: neck xy, chest xy, shoulder width, shoulder tilt,
/// left/right elbow angles, then four arm midpoints (xy each).
pub fn measure(
    points: *const f32,
    visibility: *const f32,
    n: usize,
    threshold: f32,
    output: *mut f64,
) -> i32 {
    if points.is_null() || visibility.is_null() || output.is_null() || n < 17 {
        return -1;
    }
    let p = unsafe { std::slice::from_raw_parts(points, n * 3) };
    let vis = unsafe { std::slice::from_raw_parts(visibility, n) };
    let out = unsafe { std::slice::from_raw_parts_mut(output, 16) };
    for value in out.iter_mut() {
        *value = f64::NAN;
    }
    out[4] = 0.0;

    let shoulders_visible = visible(vis, L_SHOULDER, threshold) && visible(vis, R_SHOULDER, threshold);
    let ls = point(p, L_SHOULDER);
    let rs = point(p, R_SHOULDER);
    let shoulder_width = distance(ls, rs);
    if shoulders_visible {
        out[4] = shoulder_width;
        let neck = midpoint(ls, rs);
        out[0] = neck.0;
        out[1] = neck.1;
        let dx = ls.0 - rs.0;
        let dy = ls.1 - rs.1;
        let length = if shoulder_width == 0.0 { 1.0 } else { shoulder_width };
        let mut nx = -dy / length;
        let mut ny = dx / length;
        if ny < 0.0 {
            nx = -nx;
            ny = -ny;
        }
        let off = length * 0.33;
        out[2] = neck.0 + nx * off;
        out[3] = neck.1 + ny * off;
        let mut tilt = dy.atan2(dx).to_degrees();
        if tilt > 90.0 {
            tilt -= 180.0;
        } else if tilt < -90.0 {
            tilt += 180.0;
        }
        out[5] = tilt;
    }
    out[6] = elbow_angle(p, vis, L_SHOULDER, L_ELBOW, L_WRIST, threshold);
    out[7] = elbow_angle(p, vis, R_SHOULDER, R_ELBOW, R_WRIST, threshold);

    let arms = [
        (L_SHOULDER, L_ELBOW, 8),
        (R_SHOULDER, R_ELBOW, 10),
        (L_ELBOW, L_WRIST, 12),
        (R_ELBOW, R_WRIST, 14),
    ];
    for (a, b, slot) in arms {
        if visible(vis, a, threshold) && visible(vis, b, threshold) {
            let m = midpoint(point(p, a), point(p, b));
            out[slot] = m.0;
            out[slot + 1] = m.1;
        }
    }
    0
}

/// Fuse the two pose wrists with the nearest hand wrists.
/// Output is [left_fused, left_hand_index, right_fused, right_hand_index].
#[allow(clippy::too_many_arguments)]
pub fn fuse_hands(
    points: *mut f32,
    visibility: *mut f32,
    n: usize,
    hands: *const f32,
    hand_count: usize,
    max_dist_ratio: f64,
    output: *mut i32,
) -> i32 {
    if points.is_null() || visibility.is_null() || output.is_null() || n < 17 || (hand_count > 0 && hands.is_null()) {
        return -1;
    }
    let p = unsafe { std::slice::from_raw_parts_mut(points, n * 3) };
    let vis = unsafe { std::slice::from_raw_parts_mut(visibility, n) };
    let hand_points = if hand_count > 0 {
        unsafe { std::slice::from_raw_parts(hands, hand_count * 21 * 3) }
    } else {
        &[]
    };
    let out = unsafe { std::slice::from_raw_parts_mut(output, 4) };
    out.fill(0);
    out[1] = -1;
    out[3] = -1;
    let shoulders_visible = visible(vis, L_SHOULDER, 0.6) && visible(vis, R_SHOULDER, 0.6);
    let shoulder_width = if shoulders_visible {
        distance(point(p, L_SHOULDER), point(p, R_SHOULDER))
    } else {
        0.0
    };
    let limit = 40.0f64.max(shoulder_width * max_dist_ratio);
    for (slot, idx) in IntoIterator::into_iter([L_WRIST, R_WRIST]).enumerate() {
        if !visible(vis, idx, 0.3) {
            continue;
        }
        let pw = point(p, idx);
        let mut best = -1i32;
        let mut best_d = limit;
        for h in 0..hand_count {
            let hw = (hand_points[h * 21 * 3] as f64, hand_points[h * 21 * 3 + 1] as f64);
            let d = distance(hw, pw);
            if d < best_d {
                best = h as i32;
                best_d = d;
            }
        }
        if best >= 0 {
            let h = best as usize;
            p[idx * 3] = hand_points[h * 21 * 3];
            p[idx * 3 + 1] = hand_points[h * 21 * 3 + 1];
            vis[idx] = vis[idx].max(0.9);
            out[slot * 2] = 1;
            out[slot * 2 + 1] = best;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_arm_has_180_degree_angle() {
        let mut p = [0.0f32; 33 * 3];
        let vis = [1.0f32; 33];
        p[L_SHOULDER * 3] = 400.0;
        p[L_SHOULDER * 3 + 1] = 200.0;
        p[L_ELBOW * 3] = 400.0;
        p[L_ELBOW * 3 + 1] = 300.0;
        p[L_WRIST * 3] = 400.0;
        p[L_WRIST * 3 + 1] = 400.0;
        let angle = elbow_angle(&p, &vis, L_SHOULDER, L_ELBOW, L_WRIST, 0.6);
        assert!((angle - 180.0).abs() < 0.01);
    }
}
