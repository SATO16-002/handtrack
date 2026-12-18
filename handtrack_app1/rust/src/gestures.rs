//! Small MLP inference kernel for gesture classification.

/// Run a 63 -> hidden -> labels ReLU network and write softmax probabilities.
/// All arrays are contiguous float32; w1 is row-major [input, hidden].
#[allow(clippy::too_many_arguments)]
pub fn mlp_predict(
    features: *const f32,
    w1: *const f32,
    b1: *const f32,
    w2: *const f32,
    b2: *const f32,
    mean: *const f32,
    std: *const f32,
    input_size: usize,
    hidden_size: usize,
    output_size: usize,
    probabilities: *mut f32,
) -> i32 {
    if features.is_null()
        || w1.is_null()
        || b1.is_null()
        || w2.is_null()
        || b2.is_null()
        || mean.is_null()
        || std.is_null()
        || probabilities.is_null()
        || input_size == 0
        || hidden_size == 0
        || output_size == 0
    {
        return -1;
    }
    // SAFETY: the Python classifier validates all array lengths before calling.
    let x = unsafe { std::slice::from_raw_parts(features, input_size) };
    let w1 = unsafe { std::slice::from_raw_parts(w1, input_size * hidden_size) };
    let b1 = unsafe { std::slice::from_raw_parts(b1, hidden_size) };
    let w2 = unsafe { std::slice::from_raw_parts(w2, hidden_size * output_size) };
    let b2 = unsafe { std::slice::from_raw_parts(b2, output_size) };
    let mean = unsafe { std::slice::from_raw_parts(mean, input_size) };
    let std = unsafe { std::slice::from_raw_parts(std, input_size) };
    let out = unsafe { std::slice::from_raw_parts_mut(probabilities, output_size) };

    let mut normalized = vec![0.0f32; input_size];
    for i in 0..input_size {
        normalized[i] = (x[i] - mean[i]) / (std[i] + 1e-6);
    }
    let mut hidden = vec![0.0f32; hidden_size];
    for j in 0..hidden_size {
        let mut sum = b1[j];
        for k in 0..input_size {
            sum += normalized[k] * w1[k * hidden_size + j];
        }
        hidden[j] = sum.max(0.0);
    }
    let mut logits = vec![0.0f32; output_size];
    let mut max_logit = f32::NEG_INFINITY;
    for j in 0..output_size {
        let mut sum = b2[j];
        for k in 0..hidden_size {
            sum += hidden[k] * w2[k * output_size + j];
        }
        logits[j] = sum;
        max_logit = max_logit.max(sum);
    }
    let mut total = 0.0f32;
    for j in 0..output_size {
        let e = (logits[j] - max_logit).exp();
        out[j] = e;
        total += e;
    }
    if total == 0.0 || !total.is_finite() {
        return -2;
    }
    for value in out {
        *value /= total;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_expected_class() {
        let features = [1.0f32, 0.0];
        let w1 = [1.0f32, 0.0, 0.0, 1.0];
        let b1 = [0.0f32, 0.0];
        let w2 = [1.0f32, 0.0, 0.0, 1.0];
        let b2 = [0.0f32, 0.0];
        let mean = [0.0f32, 0.0];
        let std = [1.0f32, 1.0];
        let mut p = [0.0f32, 0.0];
        assert_eq!(
            mlp_predict(
                features.as_ptr(), w1.as_ptr(), b1.as_ptr(), w2.as_ptr(), b2.as_ptr(),
                mean.as_ptr(), std.as_ptr(), 2, 2, 2, p.as_mut_ptr(),
            ),
            0
        );
        assert!(p[0] > p[1]);
    }
}
