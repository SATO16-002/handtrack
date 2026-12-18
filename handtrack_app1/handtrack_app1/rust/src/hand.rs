//! Hand landmark normalization, finger heuristics and inexpensive metrics.

pub const HAND_POINTS: usize = 21;
pub const WRIST: usize = 0;
pub const THUMB_TIP: usize = 4;
pub const THUMB_MCP: usize = 2;
pub const INDEX_TIP: usize = 8;
pub const MIDDLE_MCP: usize = 9;
pub const RING_MCP: usize = 13;
pub const PINKY_MCP: usize = 17;

const CENTER_INDICES: [usize; 5] = [WRIST, 5, MIDDLE_MCP, RING_MCP, PINKY_MCP];

fn norm2(x: f32, y: f32) -> f32 {
    (x * x + y * y).sqrt()
}

/// Normalize 21 xyz points into the 63-feature hand coordinate system.
/// Input and output are contiguous float32 arrays.
pub fn normalize(input: *const f32, output: *mut f32) -> i32 {
    if input.is_null() || output.is_null() {
        return -1;
    }
    // SAFETY: the Python binding supplies exactly 21*3 readable floats and
    // 63 writable floats for the duration of this call.
    let p = unsafe { std::slice::from_raw_parts(input, HAND_POINTS * 3) };
    let out = unsafe { std::slice::from_raw_parts_mut(output, HAND_POINTS * 3) };
    let mut pts = [0.0f32; HAND_POINTS * 3];
    pts.copy_from_slice(p);

    let origin = [pts[0], pts[1], pts[2]];
    for point in pts.chunks_exact_mut(3) {
        point[0] -= origin[0];
        point[1] -= origin[1];
        point[2] -= origin[2];
    }
    let middle = MIDDLE_MCP * 3;
    let mut scale = norm2(pts[middle], pts[middle + 1]);
    if scale == 0.0 {
        scale = 1.0;
    }
    for value in &mut pts {
        *value /= scale;
    }

    let vx = pts[middle];
    let vy = pts[middle + 1];
    let angle = vx.atan2(vy);
    let ca = angle.cos();
    let sa = angle.sin();
    for point in pts.chunks_exact_mut(3) {
        let x = point[0];
        let y = point[1];
        point[0] = x * ca - y * sa;
        point[1] = x * sa + y * ca;
    }
    out.copy_from_slice(&pts);
    0
}

/// Return [thumb, index, middle, ring, pinky] as zero/one values.
pub fn fingers(input: *const f32, output: *mut i32) -> i32 {
    if input.is_null() || output.is_null() {
        return -1;
    }
    let mut normalized = [0.0f32; HAND_POINTS * 3];
    if normalize(input, normalized.as_mut_ptr()) != 0 {
        return -1;
    }
    let p = &normalized;
    let out = unsafe { std::slice::from_raw_parts_mut(output, 5) };
    let thumb_dx = p[THUMB_TIP * 3].abs();
    let thumb_ref = p[THUMB_MCP * 3].abs() + 0.35;
    out[0] = i32::from(thumb_dx > thumb_ref);
    for (slot, (tip, pip)) in IntoIterator::into_iter([(8, 6), (12, 10), (16, 14), (20, 18)])
        .enumerate()
    {
        out[slot + 1] = i32::from(p[tip * 3 + 1] > p[pip * 3 + 1] + 0.12);
    }
    0
}

/// Output: palm size, center x, center y, normalized pinch distance.
pub fn metrics(input: *const f32, output: *mut f64) -> i32 {
    if input.is_null() || output.is_null() {
        return -1;
    }
    // SAFETY: see normalize(); the binding provides 21*3 input floats.
    let p = unsafe { std::slice::from_raw_parts(input, HAND_POINTS * 3) };
    let mut palm = norm2(
        p[MIDDLE_MCP * 3] - p[WRIST * 3],
        p[MIDDLE_MCP * 3 + 1] - p[WRIST * 3 + 1],
    );
    if palm == 0.0 {
        palm = 1.0;
    }
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    for &idx in &CENTER_INDICES {
        cx += p[idx * 3];
        cy += p[idx * 3 + 1];
    }
    cx /= CENTER_INDICES.len() as f32;
    cy /= CENTER_INDICES.len() as f32;
    let pinch = norm2(
        p[THUMB_TIP * 3] - p[INDEX_TIP * 3],
        p[THUMB_TIP * 3 + 1] - p[INDEX_TIP * 3 + 1],
    ) / palm;
    let out = unsafe { std::slice::from_raw_parts_mut(output, 4) };
    out[0] = palm as f64;
    out[1] = cx as f64;
    out[2] = cy as f64;
    out[3] = pinch as f64;
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_is_translation_invariant() {
        let mut a = [0.0f32; HAND_POINTS * 3];
        let mut b = [0.0f32; HAND_POINTS * 3];
        a[MIDDLE_MCP * 3 + 1] = 2.0;
        b.copy_from_slice(&a);
        for p in b.chunks_exact_mut(3) {
            p[0] += 100.0;
            p[1] += 50.0;
        }
        let mut na = [0.0f32; HAND_POINTS * 3];
        let mut nb = [0.0f32; HAND_POINTS * 3];
        normalize(a.as_ptr(), na.as_mut_ptr());
        normalize(b.as_ptr(), nb.as_mut_ptr());
        for (x, y) in na.iter().zip(nb.iter()) {
            assert!((x - y).abs() < 1e-5);
        }
    }
}
