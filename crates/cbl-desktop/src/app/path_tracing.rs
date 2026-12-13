//! 路径追踪参数菜单：生效值、每行滚轮步长与不足一行的滚动累积。

use std::sync::{Arc, RwLock};

use cbl_path_tracer::{
    MAX_CONVERGE_BLEND, MAX_HISTORY_CAP, MAX_REFLECTIONS, MAX_SAMPLES, MIN_CONVERGE_BLEND,
    MIN_CONVERGE_BLEND_SPAN, MIN_HISTORY_CAP, MIN_REFLECTIONS, MIN_SAMPLES, PathTracingSettings,
};

use crate::gui_state::PathTracingGuiState;

/// 每个滚轮行调整的每像素历史样本上限步长。
const HISTORY_CAP_STEP: u32 = 16;
/// 每个滚轮行调整的交叉淡入起止样本数步长。
const CONVERGE_BLEND_STEP: u32 = 16;

/// 路径追踪菜单里的可调参数。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Parameter {
    Reflections,
    Samples,
    HistoryCap,
    ConvergeBlendStart,
    ConvergeBlendSpan,
}

/// 参数的允许范围与每行滚轮的增量。
struct Range {
    min: u32,
    max: u32,
    step: u32,
}

impl Parameter {
    /// 路径追踪菜单里的行号。
    pub(super) fn from_row(row: usize) -> Option<Self> {
        Some(match row {
            0 => Self::Reflections,
            1 => Self::Samples,
            2 => Self::HistoryCap,
            3 => Self::ConvergeBlendStart,
            4 => Self::ConvergeBlendSpan,
            _ => return None,
        })
    }

    fn range(self) -> Range {
        match self {
            Self::Reflections => Range {
                min: MIN_REFLECTIONS,
                max: MAX_REFLECTIONS,
                step: 1,
            },
            Self::Samples => Range {
                min: MIN_SAMPLES,
                max: MAX_SAMPLES,
                step: 1,
            },
            Self::HistoryCap => Range {
                min: MIN_HISTORY_CAP,
                max: MAX_HISTORY_CAP,
                step: HISTORY_CAP_STEP,
            },
            Self::ConvergeBlendStart => Range {
                min: MIN_CONVERGE_BLEND,
                max: MAX_CONVERGE_BLEND,
                step: CONVERGE_BLEND_STEP,
            },
            Self::ConvergeBlendSpan => Range {
                min: MIN_CONVERGE_BLEND_SPAN,
                max: MAX_CONVERGE_BLEND,
                step: CONVERGE_BLEND_STEP,
            },
        }
    }
}

/// 一个参数：生效值与不足一行的滚轮累积。
#[derive(Default)]
struct Counter {
    value: u32,
    wheel: f32,
}

impl Counter {
    fn new(value: u32) -> Self {
        Self { value, wheel: 0.0 }
    }

    /// 按滚轮行数推进；返回生效值是否改变。
    fn scroll(&mut self, steps: f32, range: &Range) -> bool {
        self.wheel += steps;
        let whole = self.wheel.trunc();
        if whole == 0.0 {
            return false;
        }
        self.wheel -= whole;
        let value = (self.value as i64 + whole as i64 * i64::from(range.step))
            .clamp(range.min as i64, range.max as i64) as u32;
        if value == self.value {
            return false;
        }
        self.value = value;
        true
    }
}

/// 路径追踪菜单的当前参数与共享给世界任务的设置。
pub(super) struct Controls {
    /// 世界任务读取的最新设置。
    pub(super) shared: Arc<RwLock<PathTracingSettings>>,
    reflections: Counter,
    samples: Counter,
    history_cap: Counter,
    converge_blend_start: Counter,
    converge_blend_span: Counter,
}

impl Controls {
    /// 从持久化参数恢复；越界的保存值夹到允许范围。
    pub(super) fn new(saved: &PathTracingGuiState) -> Self {
        let clamp = |value: u32, parameter: Parameter| {
            let range = parameter.range();
            value.clamp(range.min, range.max)
        };
        let reflections = clamp(saved.reflections, Parameter::Reflections);
        let samples = clamp(saved.samples, Parameter::Samples);
        let history_cap = clamp(saved.history_cap, Parameter::HistoryCap);
        let converge_blend_start = clamp(saved.converge_blend_start, Parameter::ConvergeBlendStart);
        let converge_blend_span = clamp(saved.converge_blend_span, Parameter::ConvergeBlendSpan);
        let settings = PathTracingSettings {
            reflections,
            samples,
            history_cap,
            converge_blend_start,
            converge_blend_span,
        };
        Self {
            shared: Arc::new(RwLock::new(settings)),
            reflections: Counter::new(reflections),
            samples: Counter::new(samples),
            history_cap: Counter::new(history_cap),
            converge_blend_start: Counter::new(converge_blend_start),
            converge_blend_span: Counter::new(converge_blend_span),
        }
    }

    pub(super) fn settings(&self) -> PathTracingSettings {
        PathTracingSettings {
            reflections: self.reflections.value,
            samples: self.samples.value,
            history_cap: self.history_cap.value,
            converge_blend_start: self.converge_blend_start.value,
            converge_blend_span: self.converge_blend_span.value,
        }
    }

    /// 按滚轮行数调整参数并发布给世界任务；返回生效值是否改变。
    pub(super) fn adjust(&mut self, parameter: Parameter, steps: f32) -> bool {
        let counter = match parameter {
            Parameter::Reflections => &mut self.reflections,
            Parameter::Samples => &mut self.samples,
            Parameter::HistoryCap => &mut self.history_cap,
            Parameter::ConvergeBlendStart => &mut self.converge_blend_start,
            Parameter::ConvergeBlendSpan => &mut self.converge_blend_span,
        };
        if !counter.scroll(steps, &parameter.range()) {
            return false;
        }
        *self.shared.write().unwrap() = self.settings();
        true
    }

    /// 供持久化的参数快照。
    pub(super) fn saved(&self) -> PathTracingGuiState {
        PathTracingGuiState {
            reflections: self.reflections.value,
            samples: self.samples.value,
            history_cap: self.history_cap.value,
            converge_blend_start: self.converge_blend_start.value,
            converge_blend_span: self.converge_blend_span.value,
        }
    }
}

#[cfg(test)]
mod tests;
