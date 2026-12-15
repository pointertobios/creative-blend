use super::*;

const HEIGHT: u32 = 1000;

/// 按当前份额切行，再按每块设备的单块容量算出本帧分块数。
fn frame_loads(weights: &[f32], capacities: &[u32], height: u32) -> Vec<Option<DeviceLoad>> {
    row_ranges(weights, height)
        .into_iter()
        .zip(capacities)
        .map(|(rows, &capacity)| {
            let rows = u32::try_from(rows.len()).unwrap();
            Some(DeviceLoad {
                rows,
                chunks: rows.div_ceil(capacity.max(1)),
                elapsed: Duration::from_millis(10),
            })
        })
        .collect()
}

fn step(balancer: &mut Balancer, capacities: &[u32], height: u32) -> Option<Vec<f32>> {
    let loads = frame_loads(balancer.weights(), capacities, height);
    balancer.observe(&loads)
}

#[test]
fn similar_devices_keep_even_weights() {
    let mut balancer = Balancer::new(2, None);
    for _ in 0..400 {
        assert_eq!(
            step(&mut balancer, &[100, 100], HEIGHT),
            None,
            "分块数相同的设备不该调整"
        );
    }
    assert_eq!(balancer.weights(), &[0.5, 0.5]);
}

#[test]
fn small_chunk_count_differences_do_not_trigger_adjustments() {
    let mut balancer = Balancer::new(2, None);
    for _ in 0..400 {
        assert_eq!(
            step(&mut balancer, &[50, 46], HEIGHT),
            None,
            "容差内的分块数差异不该反复重置历史累积"
        );
    }
    assert_eq!(balancer.weights(), &[0.5, 0.5]);
}

#[test]
fn moves_gradually_toward_the_device_with_larger_chunks() {
    let mut balancer = Balancer::new(2, None);
    let mut changes = Vec::new();
    for _ in 0..400 {
        if let Some(weights) = step(&mut balancer, &[100, 50], HEIGHT) {
            changes.push(weights);
        }
    }

    assert!(changes.len() >= 2, "应当分多步慢慢挪动：{changes:?}");
    let mut previous = 0.5;
    for weights in &changes {
        assert!(
            weights[0] > previous,
            "应当向单块容量更大的设备移动：{weights:?}"
        );
        assert!(
            weights[0] - previous <= MAX_TRANSFER + 1e-4,
            "单次调整过大：{} -> {}",
            previous,
            weights[0]
        );
        previous = weights[0];
    }
    let share = balancer.weights()[0];
    assert!((share - 2.0 / 3.0).abs() < 0.05, "最终份额 {share}");
}

#[test]
fn tracks_chunk_capacity_changes_while_running() {
    let mut balancer = Balancer::new(2, None);
    for _ in 0..300 {
        step(&mut balancer, &[100, 100], HEIGHT);
    }
    assert_eq!(balancer.weights(), &[0.5, 0.5]);

    for _ in 0..400 {
        step(&mut balancer, &[100, 50], HEIGHT);
    }
    let after_faster_second = balancer.weights()[0];
    assert!(
        (after_faster_second - 2.0 / 3.0).abs() < 0.05,
        "第二块单块容量变大后份额应当跟上：{after_faster_second}"
    );

    for _ in 0..800 {
        step(&mut balancer, &[50, 100], HEIGHT);
    }
    let after_faster_first = balancer.weights()[0];
    assert!(
        (after_faster_first - 1.0 / 3.0).abs() < 0.05,
        "第一块单块容量变大后份额应当反过来：{after_faster_first}"
    );
}

#[test]
fn more_than_two_devices_share_in_proportion_to_chunk_capacity() {
    let mut balancer = Balancer::new(3, None);
    let mut previous = balancer.weights().to_vec();
    for _ in 0..2000 {
        if let Some(weights) = step(&mut balancer, &[100, 50, 25], HEIGHT) {
            let transfer: f32 = weights
                .iter()
                .zip(&previous)
                .map(|(new, old)| (new - old).max(0.0))
                .sum();
            assert!(transfer <= MAX_TRANSFER + 1e-4, "单次调整过大：{transfer}");
            assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            assert!(weights.iter().all(|&weight| weight >= MIN_SHARE - 1e-4));
            previous = weights;
        }
    }
    let expected = [4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0];
    for (weight, target) in balancer.weights().iter().zip(expected) {
        assert!(
            (weight - target).abs() < 0.05,
            "份额 {weight} 应接近 {target}"
        );
    }
}

#[test]
fn remembered_weights_are_used_as_starting_point() {
    let mut balancer = Balancer::new(2, Some(&[0.7, 0.3]));
    assert_eq!(balancer.weights(), &[0.7, 0.3]);
    for _ in 0..400 {
        assert_eq!(
            step(&mut balancer, &[70, 30], HEIGHT),
            None,
            "分块数按记忆权重对齐时不该改动"
        );
    }
    assert_eq!(balancer.weights(), &[0.7, 0.3]);

    for _ in 0..400 {
        step(&mut balancer, &[100, 100], HEIGHT);
    }
    assert!(
        (balancer.weights()[0] - 0.5).abs() < 0.05,
        "分块容量变均衡后份额应当逐渐回到均分：{:?}",
        balancer.weights()
    );
}

#[test]
fn invalid_remembered_weights_fall_back_to_even_split() {
    let mismatched = Balancer::new(2, Some(&[0.6, 0.2, 0.2]));
    assert_eq!(mismatched.weights(), &[0.5, 0.5]);

    let sanitized = Balancer::new(2, Some(&[2.0, 0.0]));
    assert!((sanitized.weights().iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(
        sanitized
            .weights()
            .iter()
            .all(|&weight| weight >= MIN_SHARE)
    );
}

#[test]
fn single_device_needs_no_balance() {
    let mut balancer = Balancer::new(1, None);
    assert_eq!(balancer.weights(), &[1.0]);
    for _ in 0..100 {
        let loads = [Some(DeviceLoad {
            rows: 1000,
            chunks: 10,
            elapsed: Duration::from_millis(5),
        })];
        assert_eq!(balancer.observe(&loads), None);
    }
    assert_eq!(balancer.weights(), &[1.0]);
}

#[test]
fn slow_frames_close_the_window_early() {
    let mut balancer = Balancer::new(2, None);
    for _ in 0..WARMUP_FRAMES {
        assert_eq!(step(&mut balancer, &[100, 100], HEIGHT), None);
    }
    let slow = [
        Some(DeviceLoad {
            rows: 500,
            chunks: 5,
            elapsed: Duration::from_secs(1),
        }),
        Some(DeviceLoad {
            rows: 500,
            chunks: 10,
            elapsed: Duration::from_millis(500),
        }),
    ];
    assert_eq!(balancer.observe(&slow), None, "至少要有两帧样本");
    assert!(
        balancer.observe(&slow).is_some(),
        "两帧已经超过窗口时限，不该继续等满八帧"
    );
}

#[test]
fn incomplete_frame_skips_observation() {
    let mut balancer = Balancer::new(2, None);
    for _ in 0..(WARMUP_FRAMES + SAMPLE_FRAMES * 2) {
        let loads = [
            Some(DeviceLoad {
                rows: 500,
                chunks: 5,
                elapsed: Duration::from_millis(5),
            }),
            None,
        ];
        assert_eq!(balancer.observe(&loads), None);
    }
    assert_eq!(balancer.weights(), &[0.5, 0.5]);
}

#[test]
fn weights_stay_normalized_and_keep_a_floor() {
    let weights = normalize_weights(&[0.0, 0.0]);
    assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert_eq!(weights, vec![0.5, 0.5]);

    let weights = normalize_weights(&[10.0, 0.0, 0.0]);
    assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(
        weights.iter().all(|&weight| weight >= MIN_SHARE - 1e-6),
        "{weights:?}"
    );
    assert!(weights[0] > 0.85, "{weights:?}");
}

#[test]
fn row_ranges_cover_every_row_without_gaps() {
    let ranges = row_ranges(&[0.75, 0.25], 100);
    assert_eq!(ranges[0], 0..75);
    assert_eq!(ranges[1], 75..100);
}

#[test]
fn row_ranges_round_so_that_counts_add_up() {
    let ranges = row_ranges(&even_weights(3), 100);
    assert_eq!(ranges.iter().map(|range| range.len()).sum::<usize>(), 100);
    assert!(ranges.iter().all(|range| (33..=34).contains(&range.len())));
}
