use super::*;

/// 帧时间模型：两块设备各按自己的行数线性增长，整帧取较慢的那支。
fn period(share: f32, first: f64, second: f64) -> Duration {
    let first = f64::from(share) * first;
    let second = f64::from(1.0 - share) * second;
    Duration::from_secs_f64(first.max(second) + 0.002)
}

/// 跑完整标定，返回（最终份额，用掉的帧数，最后的报告）。
fn run(calibration: &mut Calibration, costs: &mut dyn FnMut() -> (f64, f64)) -> (f32, u32) {
    let mut frames = 0;
    loop {
        frames += 1;
        assert!(frames < 4000, "标定必须收敛");
        let (first, second) = costs();
        let interval = period(calibration.share, first, second);
        match calibration.observe(Some(interval), false) {
            Step::Observe => {}
            Step::Probe(share) => calibration.share = share,
            Step::Done(share) => {
                calibration.share = share;
                if calibration.finished() {
                    return (share, frames);
                }
            }
        }
    }
}

#[test]
fn converges_to_the_balanced_share_of_similar_devices() {
    let mut calibration = Calibration::new(2, None);
    let (share, _) = run(&mut calibration, &mut || (1.0, 1.0));
    assert!((share - 0.5).abs() < 0.1, "份额 {share}");
}

#[test]
fn converges_toward_the_faster_device() {
    // 第二块设备每行便宜一半，应当拿到约 2/3 的行。
    let mut calibration = Calibration::new(2, None);
    let (share, _) = run(&mut calibration, &mut || (1.0, 0.5));
    assert!((share - 1.0 / 3.0).abs() < 0.1, "份额 {share}");
}

#[test]
fn converges_when_the_ratio_is_extreme() {
    // 第二块设备便宜五倍：最优份额 0.2/1.2，起手档位全在同一支上，靠外推走到。
    let mut calibration = Calibration::new(2, None);
    let (share, _) = run(&mut calibration, &mut || (1.0, 0.2));
    assert!((share - 0.2 / 1.2).abs() < 0.12, "份额 {share}");
}

#[test]
fn verification_catches_a_ratio_that_changed_after_startup() {
    // 起手标定时两块一样快，落定之后第二块变成两倍快：复核要能把份额挪过去。
    let mut calibration = Calibration::new(2, None);
    let mut frames = 0;
    let (share, _) = run(&mut calibration, &mut || {
        frames += 1;
        if frames > 150 { (1.0, 0.5) } else { (1.0, 1.0) }
    });
    assert!(share < 0.45, "复核后应当多给变快的那块：{share}");
}

#[test]
fn single_device_needs_no_calibration() {
    let mut calibration = Calibration::new(1, None);
    assert!(calibration.finished());
    assert_eq!(calibration.observe(None, false), Step::Observe);
    assert_eq!(calibration.settled_share(), None);
}

#[test]
fn remembered_share_starts_from_the_previous_result_and_probes_nearby() {
    let mut calibration = Calibration::new(2, Some(0.35));
    assert_eq!(calibration.share, 0.35);
    let (share, _) = run(&mut calibration, &mut || (1.0, 0.5));
    assert!((share - 1.0 / 3.0).abs() < 0.06, "份额 {share}");
    let report = calibration.report();
    assert!(report.contains("0.35="), "{report}");
    assert!(!report.contains("0.65="), "不应再扫全范围：{report}");
    assert_eq!(calibration.settled_share(), Some(share));
}

#[test]
fn three_devices_never_report_a_settled_share() {
    let calibration = Calibration::new(3, Some(0.7));
    assert!(calibration.finished());
    assert_eq!(calibration.settled_share(), None);
}

#[test]
fn scene_change_discards_the_window_but_still_terminates() {
    let mut calibration = Calibration::new(2, None);
    let mut frames = 0;
    loop {
        frames += 1;
        assert!(frames < 8000, "画面一直在变也必须收敛");
        let interval = period(calibration.share, 1.0, 1.0);
        match calibration.observe(Some(interval), true) {
            Step::Observe => {}
            Step::Probe(share) => calibration.share = share,
            Step::Done(_) => {
                if calibration.finished() {
                    break;
                }
            }
        }
    }
}

#[test]
fn slow_probes_end_early_so_a_bad_point_costs_little() {
    // 极慢的试探点（250ms/帧）不该占满整个采样窗，否则一次试探就要卡好几秒。
    let mut calibration = Calibration::new(2, None);
    let mut frames = 0;
    loop {
        frames += 1;
        assert!(frames < 200, "试探窗没有墙钟上限");
        match calibration.observe(Some(Duration::from_millis(250)), false) {
            Step::Observe => {}
            Step::Probe(_) => break,
            Step::Done(_) => panic!("预热阶段不该落定"),
        }
    }
    let budget = WARMUP_FRAMES as usize + SETTLE_FRAMES as usize + 4;
    assert!(frames <= budget, "用了 {frames} 帧，预算 {budget}");
}

#[test]
fn report_lists_every_probed_share() {
    let mut calibration = Calibration::new(2, None);
    let (_, _) = run(&mut calibration, &mut || (1.0, 1.0));
    let report = calibration.report();
    assert!(report.contains("0.50="), "{report}");
    assert!(report.contains("0.35="), "{report}");
    assert!(report.contains("0.65="), "{report}");
}

#[test]
fn keeps_the_fastest_measured_point() {
    let samples = vec![
        Sample {
            share: 0.5,
            period: Duration::from_millis(30),
        },
        Sample {
            share: 0.35,
            period: Duration::from_millis(20),
        },
        Sample {
            share: 0.65,
            period: Duration::from_millis(40),
        },
    ];
    assert_eq!(best_share(&samples), 0.35);
}

#[test]
fn refinement_moves_toward_the_faster_neighbour() {
    let samples = vec![
        Sample {
            share: 0.3,
            period: Duration::from_millis(28),
        },
        Sample {
            share: 0.5,
            period: Duration::from_millis(20),
        },
        Sample {
            share: 0.7,
            period: Duration::from_millis(34),
        },
    ];
    let next = refine_share(&samples).expect("还有细分空间");
    assert!(next > 0.3 && next < 0.5, "下一个试探点 {next}");
}

#[test]
fn refinement_extrapolates_when_the_best_point_is_at_the_edge() {
    let samples = vec![
        Sample {
            share: 0.3,
            period: Duration::from_millis(40),
        },
        Sample {
            share: 0.5,
            period: Duration::from_millis(34),
        },
        Sample {
            share: 0.7,
            period: Duration::from_millis(28),
        },
    ];
    let next = refine_share(&samples).expect("还有细分空间");
    assert!(next > 0.7, "下一个试探点 {next}");
}

#[test]
fn weights_stay_normalized_and_keep_a_floor() {
    let weights = weights_for(0.0, 2);
    assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!((weights[0] - MIN_SHARE).abs() < 1e-6);
    assert_eq!(weights_for(0.4, 3), even_weights(3));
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
