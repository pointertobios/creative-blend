use super::*;

fn value(controls: &Controls, parameter: Parameter) -> u32 {
    let settings = controls.settings();
    match parameter {
        Parameter::Reflections => settings.reflections,
        Parameter::Samples => settings.samples,
        Parameter::HistoryCap => settings.history_cap,
        Parameter::ConvergeBlendStart => settings.converge_blend_start,
        Parameter::ConvergeBlendSpan => settings.converge_blend_span,
    }
}

#[test]
fn fractional_scroll_accumulates_until_a_whole_row() {
    let mut controls = Controls::new(&PathTracingGuiState::default());
    assert_eq!(value(&controls, Parameter::Reflections), MIN_REFLECTIONS);

    assert!(!controls.adjust(Parameter::Reflections, 0.5));
    assert_eq!(value(&controls, Parameter::Reflections), MIN_REFLECTIONS);
    assert!(controls.adjust(Parameter::Reflections, 0.5));
    assert_eq!(
        value(&controls, Parameter::Reflections),
        MIN_REFLECTIONS + 1
    );
}

#[test]
fn positive_and_negative_rows_move_in_opposite_directions() {
    let mut controls = Controls::new(&PathTracingGuiState::default());
    assert!(controls.adjust(Parameter::Samples, 3.0));
    assert_eq!(
        value(&controls, Parameter::Samples),
        PathTracingGuiState::default().samples + 3
    );
    assert!(controls.adjust(Parameter::Samples, -1.0));
    assert_eq!(
        value(&controls, Parameter::Samples),
        PathTracingGuiState::default().samples + 2
    );
}

#[test]
fn stepped_parameters_move_by_their_row_step() {
    let mut controls = Controls::new(&PathTracingGuiState::default());
    let defaults = PathTracingGuiState::default();

    assert!(controls.adjust(Parameter::HistoryCap, 1.0));
    assert_eq!(
        value(&controls, Parameter::HistoryCap),
        defaults.history_cap + HISTORY_CAP_STEP
    );
    assert!(controls.adjust(Parameter::ConvergeBlendStart, 1.0));
    assert_eq!(
        value(&controls, Parameter::ConvergeBlendStart),
        defaults.converge_blend_start + CONVERGE_BLEND_STEP
    );
    assert!(controls.adjust(Parameter::ConvergeBlendSpan, 1.0));
    assert_eq!(
        value(&controls, Parameter::ConvergeBlendSpan),
        defaults.converge_blend_span + CONVERGE_BLEND_STEP
    );
}

#[test]
fn parameters_saturate_at_their_bounds() {
    let mut controls = Controls::new(&PathTracingGuiState::default());
    let bounds = [
        (Parameter::Reflections, MIN_REFLECTIONS, MAX_REFLECTIONS),
        (Parameter::Samples, MIN_SAMPLES, MAX_SAMPLES),
        (Parameter::HistoryCap, MIN_HISTORY_CAP, MAX_HISTORY_CAP),
        (
            Parameter::ConvergeBlendStart,
            MIN_CONVERGE_BLEND,
            MAX_CONVERGE_BLEND,
        ),
        (
            Parameter::ConvergeBlendSpan,
            MIN_CONVERGE_BLEND_SPAN,
            MAX_CONVERGE_BLEND,
        ),
    ];

    for (parameter, min, max) in bounds {
        assert!(controls.adjust(parameter, 1.0e6));
        assert_eq!(value(&controls, parameter), max);
        assert!(controls.adjust(parameter, -1.0e6));
        assert_eq!(value(&controls, parameter), min);
    }
}

#[test]
fn saved_values_are_clamped_to_the_allowed_range() {
    let controls = Controls::new(&PathTracingGuiState {
        reflections: 0,
        samples: u32::MAX,
        ..PathTracingGuiState::default()
    });

    assert_eq!(value(&controls, Parameter::Reflections), MIN_REFLECTIONS);
    assert_eq!(value(&controls, Parameter::Samples), MAX_SAMPLES);
    assert_eq!(controls.saved().samples, MAX_SAMPLES);
    assert_eq!(
        controls.shared.read().unwrap().reflections,
        MIN_REFLECTIONS,
        "共享给世界任务的设置同样使用夹取后的值"
    );
}
