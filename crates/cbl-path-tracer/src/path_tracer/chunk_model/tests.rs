use super::*;

fn query(
    features: [f32; INPUT_DIM],
    baseline_rows: u32,
    min_rows: u32,
    remaining_rows: u32,
) -> ModelQuery {
    ModelQuery {
        features,
        baseline_log: normalized_log_rows(baseline_rows),
        min_rows,
        remaining_rows,
    }
}

fn sample_global() -> GlobalFeatures {
    GlobalFeatures {
        width: 960,
        height: 865,
        camera_moved: false,
        geometry: false,
        frame_interval: Duration::from_millis(16),
        present_gpu_time: Duration::from_millis(1),
        present_target: Duration::from_millis(14),
        compute_target: Duration::from_millis(64),
        reflections: 6,
        samples: 24,
        history_cap: 128,
        triangles: 6040,
        gpu_count: 2,
    }
}

fn sample_device() -> DeviceFeatures {
    DeviceFeatures {
        index: 0,
        presenting: true,
        assigned_rows: 800,
        remaining_rows: 400,
        min_rows: 16,
        target: Duration::from_millis(14),
        baseline_rows: 96,
        predicted: Duration::from_millis(14),
        remaining_predicted: Duration::from_millis(56),
        known_fraction: 0.75,
        avg_row_secs: 0.00015,
        std_row_secs: 0.00003,
        last_duration: Some(Duration::from_millis(13)),
        last_ratio: 0.93,
        recent_ratio: 0.98,
        recent_abs_error: 0.05,
        frame_ratio: 0.96,
        frame_abs_error: 0.08,
        frame_samples: 3,
        recent_load: Some(Duration::from_millis(150)),
    }
}

#[test]
fn fresh_model_matches_the_heuristic_with_quantized_outputs() {
    let model = ChunkModel::new(None);
    let (features, baseline_log) = encode_features(&sample_global(), &sample_device());
    let queries = [
        ModelQuery {
            features,
            baseline_log,
            min_rows: 16,
            remaining_rows: 400,
        },
        ModelQuery {
            features: [0.0; INPUT_DIM],
            baseline_log: 0.5,
            min_rows: 16,
            remaining_rows: 0,
        },
    ];
    let mut outputs = Vec::new();
    model.predict_all(&queries, &mut outputs);
    assert_eq!(outputs.len(), 2, "每块设备各输出一个量化分块行数");
    assert!(
        outputs[0].abs_diff(96) <= 2,
        "初始模型应贴近启发式行数：{}",
        outputs[0]
    );
    assert_eq!(outputs[1], 0, "没有剩余行的设备输出 0");
}

#[test]
fn quantized_rows_respect_floor_and_remaining() {
    assert_eq!(quantize_rows(0.0, 32, 200), 32);
    assert_eq!(quantize_rows(1.0, 16, 77), 77);
    assert_eq!(quantize_rows(0.0, 1, 200), 1);
    assert_eq!(
        quantize_rows(normalized_log_rows(4), 1, 200),
        4,
        "量化范围必须覆盖单行到数行的小分块"
    );
    assert_eq!(quantize_rows(0.0, 16, 7), 7);
}

#[test]
fn online_training_learns_to_enlarge_underfilled_chunks() {
    let mut model = ChunkModel::new(None);
    let features = [0.0; INPUT_DIM];
    let baseline_rows = 40_u32;
    let query = query(features, baseline_rows, 16, 100);
    let before = {
        let mut out = Vec::new();
        model.predict_all(&[query], &mut out);
        out[0]
    };

    let chunk = ModelChunk {
        features,
        baseline_log: normalized_log_rows(baseline_rows),
        chosen_rows: baseline_rows,
        remaining_rows: 100,
        min_rows: 16,
        budget: Duration::from_millis(16),
    };
    // 实测只用了目标的一半时间，理想行数约翻倍。
    for _ in 0..300 {
        model.observe(&ModelObservation {
            chunk,
            duration: Duration::from_millis(8),
        });
    }
    let mut out = Vec::new();
    model.predict_all(&[query], &mut out);
    assert!(
        out[0] > before + 8,
        "训练后应扩大分块：{before} -> {}",
        out[0]
    );
    assert!(model.trained_chunks() == 300);
    assert!(model.report().contains("model chunks=300"));
}

#[test]
fn model_state_round_trips_and_continues_learning() {
    let mut model = ChunkModel::new(None);
    let chunk = ModelChunk {
        features: [0.1; INPUT_DIM],
        baseline_log: normalized_log_rows(40),
        chosen_rows: 40,
        remaining_rows: 100,
        min_rows: 16,
        budget: Duration::from_millis(16),
    };
    for _ in 0..20 {
        model.observe(&ModelObservation {
            chunk,
            duration: Duration::from_millis(12),
        });
    }
    let state = model.state();
    let restored = ChunkModel::new(Some(&state));
    assert_eq!(restored.weights, model.weights);
    assert_eq!(restored.trained_chunks(), model.trained_chunks());

    let mut invalid = state.clone();
    invalid.version += 1;
    let reset = ChunkModel::new(Some(&invalid));
    assert_eq!(reset.trained_chunks(), 0, "不兼容版本应安全重置");

    let mut corrupted = state;
    corrupted.weights[0] = f32::INFINITY;
    let reset = ChunkModel::new(Some(&corrupted));
    assert_eq!(reset.trained_chunks(), 0, "非有限权重应安全重置");
}

#[test]
fn online_training_learns_the_direction_of_current_features() {
    let mut model = ChunkModel::new(None);
    let mut slow = [0.0; INPUT_DIM];
    slow[36] = 0.25;
    let mut fast = [0.0; INPUT_DIM];
    fast[36] = -0.25;
    let make = |features| ModelChunk {
        features,
        baseline_log: normalized_log_rows(40),
        chosen_rows: 40,
        remaining_rows: 100,
        min_rows: 16,
        budget: Duration::from_millis(10),
    };
    for _ in 0..500 {
        model.observe(&ModelObservation {
            chunk: make(slow),
            duration: Duration::from_millis(20),
        });
        model.observe(&ModelObservation {
            chunk: make(fast),
            duration: Duration::from_millis(5),
        });
    }
    let slow_delta = model.forward_delta(&slow);
    let fast_delta = model.forward_delta(&fast);
    assert!(
        slow_delta + 0.005 < fast_delta,
        "耗时偏长的特征方向应输出更少行：slow={slow_delta}, fast={fast_delta}"
    );
}

#[test]
fn features_are_bounded_and_finite() {
    let (features, baseline_log) = encode_features(&sample_global(), &sample_device());
    assert!((0.0..=1.0).contains(&baseline_log));
    assert!(features.iter().all(|value| value.is_finite()));
    assert!(features.iter().all(|value| value.abs() <= 8.0));
}
