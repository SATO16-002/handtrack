//! Low-level UI state and sprite compositing kernels.

/// Pure state transition for PanelPlacer. Output is [left, want, cooldown].
#[allow(clippy::too_many_arguments)]
pub fn panel_update(
    margin: f64,
    hold_frames: i32,
    cooldown_frames: i32,
    mut left: bool,
    mut want: i32,
    mut cooldown: i32,
    focus_x: f64,
    has_focus: bool,
    width: i32,
) -> [i32; 3] {
    if cooldown > 0 {
        cooldown -= 1;
        return [i32::from(left), want, cooldown];
    }
    if !has_focus {
        want = 0;
        return [i32::from(left), want, cooldown];
    }
    let width = width as f64;
    let want_left = if focus_x > width * (0.5 + margin) {
        true
    } else if focus_x < width * (0.5 - margin) {
        false
    } else {
        want = 0;
        return [i32::from(left), want, cooldown];
    };
    if want_left == left {
        want = 0;
        return [i32::from(left), want, cooldown];
    }
    want += 1;
    if want >= hold_frames {
        left = want_left;
        want = 0;
        cooldown = cooldown_frames;
    }
    [i32::from(left), want, cooldown]
}

/// Premultiply a grayscale text mask and make its inverse alpha channel.
pub fn prepare_sprite(
    alpha: *const u8,
    width: usize,
    height: usize,
    color: [u8; 3],
    premultiplied: *mut u8,
    inverse: *mut u8,
) -> i32 {
    if alpha.is_null() || premultiplied.is_null() || inverse.is_null() {
        return -1;
    }
    let count = width.saturating_mul(height);
    // SAFETY: binding allocates both outputs with count*3 bytes.
    let a = unsafe { std::slice::from_raw_parts(alpha, count) };
    let pm = unsafe { std::slice::from_raw_parts_mut(premultiplied, count * 3) };
    let inv = unsafe { std::slice::from_raw_parts_mut(inverse, count * 3) };
    for i in 0..count {
        let av = a[i] as u32;
        let iv = 255 - av;
        for c in 0..3 {
            pm[i * 3 + c] = ((color[c] as u32 * av + 127) / 255) as u8;
            inv[i * 3 + c] = iv as u8;
        }
    }
    0
}

/// Composite a cached BGR sprite into a uint8 BGR image, clipped to its bounds.
/// `row_stride` is in bytes and may be larger than width*3 for a view.
#[allow(clippy::too_many_arguments)]
pub fn blend_sprite(
    image: *mut u8,
    image_width: usize,
    image_height: usize,
    row_stride: isize,
    premultiplied: *const u8,
    inverse: *const u8,
    sprite_width: usize,
    sprite_height: usize,
    x: i32,
    y: i32,
) -> i32 {
    if image.is_null() || premultiplied.is_null() || inverse.is_null() {
        return -1;
    }
    let sx0 = (-x).max(0) as usize;
    let sy0 = (-y).max(0) as usize;
    let dx0 = x.max(0) as usize;
    let dy0 = y.max(0) as usize;
    let dx1 = (x as i64 + sprite_width as i64).clamp(0, image_width as i64) as usize;
    let dy1 = (y as i64 + sprite_height as i64).clamp(0, image_height as i64) as usize;
    if dx1 <= dx0 || dy1 <= dy0 || row_stride < image_width as isize * 3 {
        return 0;
    }
    // SAFETY: all pointers refer to live arrays for the duration of the call;
    // clipping above keeps every image access inside the allocation.
    let pm = unsafe { std::slice::from_raw_parts(premultiplied, sprite_width * sprite_height * 3) };
    let inv = unsafe { std::slice::from_raw_parts(inverse, sprite_width * sprite_height * 3) };
    for dy in dy0..dy1 {
        let sy = dy - dy0 + sy0;
        for dx in dx0..dx1 {
            let sx = dx - dx0 + sx0;
            let si = (sy * sprite_width + sx) * 3;
            let di = (dy as isize * row_stride + dx as isize * 3) as usize;
            for c in 0..3 {
                // Match the two OpenCV operations used by the Python fallback:
                // rounded multiply by inverse alpha, then saturated addition.
                let base = unsafe { *image.add(di + c) } as u32;
                let iv = unsafe { *inv.as_ptr().add(si + c) } as u32;
                let pv = unsafe { *pm.as_ptr().add(si + c) } as u32;
                let tmp = (base * iv + 127) / 255;
                unsafe { *image.add(di + c) = (tmp + pv).min(255) as u8 };
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_requires_sustained_change() {
        let mut state = [0, 0, 0];
        for _ in 0..5 {
            state = panel_update(0.15, 5, 2, false, state[1], state[2], 1100.0, true, 1280);
        }
        assert_eq!(state[0], 1);
    }

    #[test]
    fn sprite_blending_respects_clip() {
        let alpha = [255u8; 4];
        let mut pm = [0u8; 12];
        let mut inv = [0u8; 12];
        prepare_sprite(alpha.as_ptr(), 2, 2, [100, 100, 100], pm.as_mut_ptr(), inv.as_mut_ptr());
        let mut image = [0u8; 12];
        blend_sprite(image.as_mut_ptr(), 2, 2, 6, pm.as_ptr(), inv.as_ptr(), 2, 2, -1, 0);
        assert!(image.iter().any(|&v| v > 0));
    }
}
