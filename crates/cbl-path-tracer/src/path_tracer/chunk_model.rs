//! CPU 小神经网络：根据当前场景与 GPU 状态预测各设备下一块的量化行数。
//!
//! 网络是共享参数的两层小 MLP 加一条线性旁路，输入由全局场景特征和设备局部特征组成；
//! 输出为每块设备相对启发式均分预算的对数行数残差，量化到整数像素行。初始输出接近零，
//! 因此冷启动时行为与启发式预测器一致。每次分块观测后用 Adam 在线更新，并用近期样本
//! 回放持续学习不同场景、帧间耗时波动和相机运动下的规律；线性旁路让帧内实测反馈先于
//! 隐层收敛。

use std::{collections::VecDeque, time::Duration};

use serde::{Deserialize, Serialize};

use crate::profile::profile_scope;

/// 持久化模型参数的 schema 版本。
const MODEL_VERSION: u32 = 4;
const GLOBAL_FEATURES: usize = 16;
const DEVICE_FEATURES: usize = 21;
/// 单次推理输入的固定维度。
pub(super) const INPUT_DIM: usize = GLOBAL_FEATURES + DEVICE_FEATURES;
const HIDDEN1: usize = 32;
const HIDDEN2: usize = 24;

/// 输出行数按 2 的幂归一化到 `[0, 1]`，覆盖 1 到 2048 行；非呈现 GPU 的最小分块
/// 可能只有几行，量化范围必须能表示它们。
const LOG_MIN_ROWS: f32 = 0.0;
const LOG_MAX_ROWS: f32 = 11.0;
const LOG_RANGE: f32 = LOG_MAX_ROWS - LOG_MIN_ROWS;

const W1_LEN: usize = HIDDEN1 * INPUT_DIM;
const B1_START: usize = W1_LEN;
const W2_START: usize = B1_START + HIDDEN1;
const W2_LEN: usize = HIDDEN2 * HIDDEN1;
const B2_START: usize = W2_START + W2_LEN;
const W3_START: usize = B2_START + HIDDEN2;
const B3_START: usize = W3_START + HIDDEN2;
/// 线性旁路把少量当前状态特征直接加到输出，让反馈比随机初始化的隐层收敛更快。
const SKIP_START: usize = B3_START + 1;
const SKIP_LEN: usize = 14;
const SKIP_INDICES: [usize; SKIP_LEN] = [2, 3, 20, 22, 24, 27, 28, 29, 31, 32, 33, 34, 35, 36];
const PARAM_COUNT: usize = SKIP_START + SKIP_LEN;

const REPLAY_CAPACITY: usize = 128;
const REPLAY_SAMPLES: usize = 7;
const LEARNING_RATE: f32 = 0.0008;
const WEIGHT_DECAY: f32 = 1.0e-5;
const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPSILON: f32 = 1.0e-8;
const LEAKY_SLOPE: f32 = 0.05;
const GRADIENT_CLIP: f32 = 0.10;
const TARGET_DELTA_LIMIT: f32 = 0.10;

/// 保存到用户缓存的神经网络参数。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChunkModelState {
    pub version: u32,
    pub input_dim: u32,
    pub hidden1: u32,
    pub hidden2: u32,
    pub weights: Vec<f32>,
    pub trained_chunks: u64,
}

/// 构造模型输入所需的全局场景信息。
#[derive(Clone, Copy)]
pub(super) struct GlobalFeatures {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) camera_moved: bool,
    pub(super) geometry: bool,
    pub(super) frame_interval: Duration,
    pub(super) present_gpu_time: Duration,
    pub(super) present_target: Duration,
    pub(super) compute_target: Duration,
    pub(super) reflections: u32,
    pub(super) samples: u32,
    pub(super) history_cap: u32,
    pub(super) triangles: usize,
    pub(super) gpu_count: usize,
}

/// 构造模型输入所需的单设备状态。
#[derive(Clone, Copy)]
pub(super) struct DeviceFeatures {
    pub(super) index: usize,
    pub(super) presenting: bool,
    pub(super) assigned_rows: u32,
    pub(super) remaining_rows: u32,
    pub(super) min_rows: u32,
    pub(super) target: Duration,
    pub(super) baseline_rows: u32,
    pub(super) predicted: Duration,
    pub(super) remaining_predicted: Duration,
    pub(super) known_fraction: f32,
    pub(super) avg_row_secs: f32,
    pub(super) std_row_secs: f32,
    pub(super) last_duration: Option<Duration>,
    pub(super) last_ratio: f32,
    pub(super) recent_ratio: f32,
    pub(super) recent_abs_error: f32,
    pub(super) frame_ratio: f32,
    pub(super) frame_abs_error: f32,
    pub(super) frame_samples: u32,
    pub(super) recent_load: Option<Duration>,
}

/// 一次模型推理的输入。
#[derive(Clone, Copy)]
pub(super) struct ModelQuery {
    pub(super) features: [f32; INPUT_DIM],
    pub(super) baseline_log: f32,
    pub(super) min_rows: u32,
    pub(super) remaining_rows: u32,
}

/// 分块提交时保存、待 GPU 计时返回后用于训练的样本。
#[derive(Clone, Copy)]
pub(super) struct ModelChunk {
    pub(super) features: [f32; INPUT_DIM],
    pub(super) baseline_log: f32,
    pub(super) chosen_rows: u32,
    pub(super) remaining_rows: u32,
    pub(super) min_rows: u32,
    /// 均分策略给本块的目标耗时；尾块也可能远小于它，此时行数受剩余行数限制。
    pub(super) budget: Duration,
}

/// 已完成的 GPU 分块观测。
pub(super) struct ModelObservation {
    pub(super) chunk: ModelChunk,
    pub(super) duration: Duration,
}

#[derive(Clone, Copy)]
struct TrainingSample {
    features: [f32; INPUT_DIM],
    target: f32,
}

/// 在线训练的共享 MLP。
pub(super) struct ChunkModel {
    weights: Vec<f32>,
    gradient: Vec<f32>,
    adam_m: Vec<f32>,
    adam_v: Vec<f32>,
    adam_step: u32,
    beta1_power: f32,
    beta2_power: f32,
    replay: VecDeque<TrainingSample>,
    rng: u32,
    trained_chunks: u64,
    loss_ema: f32,
    last_delta: f32,
    ratio_ema: f32,
    target_ema: f32,
}

impl ChunkModel {
    /// 创建模型；有合法保存状态时恢复权重，否则从接近启发式输出的初始权重起步。
    pub(super) fn new(state: Option<&ChunkModelState>) -> Self {
        profile_scope!("pacing.model.init");
        let mut model = Self::fresh();
        if let Some(state) = state
            && state.version == MODEL_VERSION
            && state.input_dim == INPUT_DIM as u32
            && state.hidden1 == HIDDEN1 as u32
            && state.hidden2 == HIDDEN2 as u32
            && state.weights.len() == PARAM_COUNT
            && state.weights.iter().all(|weight| weight.is_finite())
        {
            model.weights.clone_from(&state.weights);
            model.trained_chunks = state.trained_chunks;
        } else if state.is_some() {
            log::warn!("分块预测模型参数与当前网络结构不匹配，重新初始化");
        }
        model
    }

    fn fresh() -> Self {
        let mut rng = 0x9e37_79b9_u32;
        let mut weights = vec![0.0_f32; PARAM_COUNT];
        let limit1 = (6.0 / (INPUT_DIM + HIDDEN1) as f32).sqrt();
        for weight in &mut weights[..W1_LEN] {
            *weight = (next_random(&mut rng) * 2.0 - 1.0) * limit1;
        }
        let limit2 = (6.0 / (HIDDEN1 + HIDDEN2) as f32).sqrt();
        for weight in &mut weights[W2_START..W2_START + W2_LEN] {
            *weight = (next_random(&mut rng) * 2.0 - 1.0) * limit2;
        }
        for weight in &mut weights[W3_START..W3_START + HIDDEN2] {
            *weight = (next_random(&mut rng) * 2.0 - 1.0) * 1.0e-3;
        }
        Self {
            weights,
            gradient: vec![0.0; PARAM_COUNT],
            adam_m: vec![0.0; PARAM_COUNT],
            adam_v: vec![0.0; PARAM_COUNT],
            adam_step: 0,
            beta1_power: 1.0,
            beta2_power: 1.0,
            replay: VecDeque::with_capacity(REPLAY_CAPACITY),
            rng,
            trained_chunks: 0,
            loss_ema: 0.0,
            last_delta: 0.0,
            ratio_ema: 1.0,
            target_ema: 0.0,
        }
    }

    /// 当前权重的持久化快照。
    pub(super) fn state(&self) -> ChunkModelState {
        ChunkModelState {
            version: MODEL_VERSION,
            input_dim: INPUT_DIM as u32,
            hidden1: HIDDEN1 as u32,
            hidden2: HIDDEN2 as u32,
            weights: self.weights.clone(),
            trained_chunks: self.trained_chunks,
        }
    }

    pub(super) fn trained_chunks(&self) -> u64 {
        self.trained_chunks
    }

    pub(super) fn report(&self) -> String {
        format!(
            "model chunks={} loss={:.4} delta={:+.4} ratio={:.2} target={:+.4}",
            self.trained_chunks, self.loss_ema, self.last_delta, self.ratio_ema, self.target_ema
        )
    }

    /// 一次前向推理输出每块设备的量化行数；`outputs.len()` 等于传入的设备数。
    pub(super) fn predict_all(&self, queries: &[ModelQuery], outputs: &mut Vec<u32>) {
        outputs.clear();
        outputs.reserve(queries.len());
        for query in queries {
            if query.remaining_rows == 0 {
                outputs.push(0);
                continue;
            }
            let delta = self.forward_delta(&query.features);
            let normalized = (query.baseline_log + delta).clamp(0.0, 1.0);
            outputs.push(quantize_rows(
                normalized,
                query.min_rows,
                query.remaining_rows,
            ));
        }
    }

    fn forward_delta(&self, features: &[f32; INPUT_DIM]) -> f32 {
        let mut h1 = [0.0_f32; HIDDEN1];
        let mut h2 = [0.0_f32; HIDDEN2];
        self.forward_cached(features, &mut h1, &mut h2)
    }

    fn forward_cached(
        &self,
        features: &[f32; INPUT_DIM],
        h1: &mut [f32; HIDDEN1],
        h2: &mut [f32; HIDDEN2],
    ) -> f32 {
        let w1 = &self.weights[..W1_LEN];
        let b1 = &self.weights[B1_START..B1_START + HIDDEN1];
        for (j, output) in h1.iter_mut().enumerate() {
            let row = &w1[j * INPUT_DIM..(j + 1) * INPUT_DIM];
            let mut sum = b1[j];
            for (weight, input) in row.iter().zip(features.iter()) {
                sum += *weight * *input;
            }
            *output = activate(sum);
        }
        let w2 = &self.weights[W2_START..W2_START + W2_LEN];
        let b2 = &self.weights[B2_START..B2_START + HIDDEN2];
        for (k, output) in h2.iter_mut().enumerate() {
            let row = &w2[k * HIDDEN1..(k + 1) * HIDDEN1];
            let mut sum = b2[k];
            for (weight, input) in row.iter().zip(h1.iter()) {
                sum += *weight * *input;
            }
            *output = activate(sum);
        }
        let w3 = &self.weights[W3_START..W3_START + HIDDEN2];
        let mut out = self.weights[B3_START];
        for (weight, input) in w3.iter().zip(h2.iter()) {
            out += *weight * *input;
        }
        let skip = &self.weights[SKIP_START..SKIP_START + SKIP_LEN];
        for (weight, &index) in skip.iter().zip(SKIP_INDICES.iter()) {
            out += *weight * features[index];
        }
        out
    }

    /// 收下一次分块实测，更新回放池并做一次小批量 Adam 训练。
    ///
    /// 训练量固定为当前样本加少量回放样本，耗时远低于每呈现帧 1ms 的预算。
    pub(super) fn observe(&mut self, observation: &ModelObservation) {
        profile_scope!("pacing.model.observe");
        let duration = observation.duration.as_secs_f32();
        let chunk = observation.chunk;
        if duration <= 0.0 || chunk.chosen_rows == 0 || chunk.remaining_rows == 0 {
            return;
        }
        let target_secs = chunk.budget.as_secs_f32();
        if target_secs <= 0.0 {
            return;
        }
        let ratio = (target_secs / duration).clamp(0.25, 4.0);
        let max_rows = chunk.remaining_rows.max(1);
        let floor = chunk.min_rows.min(max_rows).max(1);
        let ideal = ((chunk.chosen_rows as f32 * ratio).round() as u32).clamp(floor, max_rows);
        let target = (normalized_log_rows(ideal) - chunk.baseline_log)
            .clamp(-TARGET_DELTA_LIMIT, TARGET_DELTA_LIMIT);
        let sample = TrainingSample {
            features: chunk.features,
            target,
        };
        if self.replay.len() == REPLAY_CAPACITY {
            self.replay.pop_front();
        }
        self.replay.push_back(sample);

        profile_scope!("pacing.model.train", {
            self.gradient.fill(0.0);
            let mut effective = 1.0_f32;
            self.accumulate_gradient(&sample);
            for _ in 0..REPLAY_SAMPLES {
                if self.replay.is_empty() {
                    break;
                }
                let index = next_random_index(&mut self.rng, self.replay.len());
                let replay_sample = self.replay[index];
                self.accumulate_gradient(&replay_sample);
                effective += 1.0;
            }
            self.apply_adam(effective);
        });
        let predicted = self.forward_delta(&sample.features);
        let residual = predicted - target;
        self.loss_ema = if self.loss_ema == 0.0 {
            residual * residual
        } else {
            self.loss_ema * 0.99 + residual * residual * 0.01
        };
        self.last_delta = predicted;
        self.ratio_ema = self.ratio_ema * 0.98 + ratio * 0.02;
        self.target_ema = self.target_ema * 0.98 + target * 0.02;
        self.trained_chunks = self.trained_chunks.saturating_add(1);
    }

    fn accumulate_gradient(&mut self, sample: &TrainingSample) {
        let mut h1 = [0.0_f32; HIDDEN1];
        let mut h2 = [0.0_f32; HIDDEN2];
        let prediction = self.forward_cached(&sample.features, &mut h1, &mut h2);
        let diff = (prediction - sample.target).clamp(-GRADIENT_CLIP, GRADIENT_CLIP);
        let weights = &self.weights;
        let gradient = &mut self.gradient;

        let mut d2 = [0.0_f32; HIDDEN2];
        for k in 0..HIDDEN2 {
            let out_grad = diff * weights[W3_START + k];
            d2[k] = out_grad * activate_derivative(h2[k]);
            gradient[W3_START + k] += diff * h2[k];
        }
        gradient[B3_START] += diff;

        let w2 = &weights[W2_START..W2_START + W2_LEN];
        for k in 0..HIDDEN2 {
            gradient[B2_START + k] += d2[k];
        }
        for k in 0..HIDDEN2 {
            let row = &mut gradient[W2_START + k * HIDDEN1..W2_START + (k + 1) * HIDDEN1];
            for (weight_grad, input) in row.iter_mut().zip(h1.iter()) {
                *weight_grad += d2[k] * *input;
            }
        }

        let mut d1 = [0.0_f32; HIDDEN1];
        for j in 0..HIDDEN1 {
            let mut sum = 0.0_f32;
            for k in 0..HIDDEN2 {
                sum += w2[k * HIDDEN1 + j] * d2[k];
            }
            d1[j] = sum * activate_derivative(h1[j]);
        }
        for j in 0..HIDDEN1 {
            gradient[B1_START + j] += d1[j];
        }
        for j in 0..HIDDEN1 {
            let row = &mut gradient[j * INPUT_DIM..(j + 1) * INPUT_DIM];
            for (weight_grad, input) in row.iter_mut().zip(sample.features.iter()) {
                *weight_grad += d1[j] * *input;
            }
        }
        for (weight_grad, &index) in gradient[SKIP_START..].iter_mut().zip(SKIP_INDICES.iter()) {
            *weight_grad += diff * sample.features[index];
        }
    }

    fn apply_adam(&mut self, batch_scale: f32) {
        self.adam_step = self.adam_step.saturating_add(1);
        self.beta1_power *= ADAM_BETA1;
        self.beta2_power *= ADAM_BETA2;
        let correction1 = 1.0 - self.beta1_power;
        let correction2 = 1.0 - self.beta2_power;
        let inv_batch = 1.0 / batch_scale.max(1.0);
        for i in 0..PARAM_COUNT {
            let gradient = self.gradient[i] * inv_batch;
            self.adam_m[i] = ADAM_BETA1 * self.adam_m[i] + (1.0 - ADAM_BETA1) * gradient;
            self.adam_v[i] = ADAM_BETA2 * self.adam_v[i] + (1.0 - ADAM_BETA2) * gradient * gradient;
            let m_hat = self.adam_m[i] / correction1;
            let v_hat = self.adam_v[i] / correction2;
            self.weights[i] -= LEARNING_RATE
                * (m_hat / (v_hat.sqrt() + ADAM_EPSILON) + WEIGHT_DECAY * self.weights[i]);
        }
    }
}

/// 生成全局 + 设备特征向量，并返回用于残差学习的启发式行数对数值。
pub(super) fn encode_features(
    global: &GlobalFeatures,
    device: &DeviceFeatures,
) -> ([f32; INPUT_DIM], f32) {
    profile_scope!("pacing.model.encode_features");
    let interval_ms = global.frame_interval.as_secs_f32() * 1000.0;
    let present_gpu_ms = global.present_gpu_time.as_secs_f32() * 1000.0;
    let present_target_ms = global.present_target.as_secs_f32() * 1000.0;
    let compute_target_ms = global.compute_target.as_secs_f32() * 1000.0;
    let target_ms = device.target.as_secs_f32() * 1000.0;
    let predicted_ms = device.predicted.as_secs_f32() * 1000.0;
    let remaining_predicted_ms = device.remaining_predicted.as_secs_f32() * 1000.0;
    let baseline_log = normalized_log_rows(device.baseline_rows.max(1));
    let height = global.height.max(1) as f32;
    let width = global.width.max(1) as f32;
    let avg_row_ms = device.avg_row_secs * 1000.0;
    let std_row_ms = device.std_row_secs * 1000.0;
    let last_duration_ms = device
        .last_duration
        .map_or(0.0, |duration| duration.as_secs_f32() * 1000.0);
    let recent_load_ms = device
        .recent_load
        .map_or(0.0, |duration| duration.as_secs_f32() * 1000.0);
    let index_scale = (global.gpu_count.max(2) - 1) as f32;

    let mut features = [0.0_f32; INPUT_DIM];
    let g = &mut features[..GLOBAL_FEATURES];
    g[0] = width / 1024.0;
    g[1] = height / 1024.0;
    g[2] = f32::from(global.camera_moved);
    g[3] = f32::from(global.geometry);
    g[4] = interval_ms / 20.0;
    g[5] = present_gpu_ms / 10.0;
    g[6] = present_target_ms / 20.0;
    g[7] = compute_target_ms / 20.0;
    g[8] = global.reflections as f32 / 16.0;
    g[9] = global.samples as f32 / 64.0;
    g[10] = global.history_cap as f32 / 256.0;
    g[11] = (1.0 + global.triangles as f32).ln() / 16.0;
    g[12] = global.gpu_count as f32 / 8.0;
    g[13] = (width * height) / (1024.0 * 1024.0) / 4.0;
    g[14] = (present_target_ms / interval_ms.max(0.1)).clamp(0.0, 2.0) / 2.0;
    g[15] = (compute_target_ms / interval_ms.max(0.1)).clamp(0.0, 2.0) / 2.0;

    let d = &mut features[GLOBAL_FEATURES..];
    d[0] = f32::from(device.presenting);
    d[1] = (device.index as f32 / index_scale).clamp(0.0, 1.0);
    d[2] = device.assigned_rows as f32 / height;
    d[3] = device.remaining_rows as f32 / height;
    d[4] = (device.remaining_rows as f32 / device.assigned_rows.max(1) as f32).clamp(0.0, 1.0);
    d[5] = device.min_rows as f32 / height;
    d[6] = baseline_log;
    d[7] = (recent_load_ms / target_ms.max(0.1)).clamp(0.0, 2.0) / 2.0;
    d[8] = (predicted_ms / target_ms.max(0.1)).clamp(0.0, 2.0) / 2.0;
    d[9] = (remaining_predicted_ms / target_ms.max(0.1) / 16.0).clamp(0.0, 2.0) / 2.0;
    d[10] = (avg_row_ms / 0.5).clamp(0.0, 2.0) / 2.0;
    d[11] = (std_row_ms / avg_row_ms.max(1.0e-4)).clamp(0.0, 4.0) / 4.0;
    d[12] = device.known_fraction.clamp(0.0, 1.0);
    d[13] = device.frame_samples.min(16) as f32 / 16.0;
    d[14] = (last_duration_ms / target_ms.max(0.1)).clamp(0.0, 2.0) / 2.0;
    d[15] = device.last_ratio.clamp(0.25, 4.0) / 4.0;
    d[16] = device.recent_ratio.clamp(0.25, 4.0) / 4.0;
    d[17] = device.recent_abs_error.clamp(0.0, 2.0) / 2.0;
    d[18] = device.frame_ratio.clamp(0.25, 4.0) / 4.0;
    d[19] = device.frame_abs_error.clamp(0.0, 2.0) / 2.0;
    d[20] = (device.frame_ratio.clamp(0.25, 4.0) - 1.0) / 2.0;
    (features, baseline_log)
}

fn normalized_log_rows(rows: u32) -> f32 {
    let log = (rows.max(1) as f32).log2();
    ((log - LOG_MIN_ROWS) / LOG_RANGE).clamp(0.0, 1.0)
}

fn quantize_rows(normalized_log: f32, min_rows: u32, remaining_rows: u32) -> u32 {
    let remaining = remaining_rows.max(1);
    let floor = min_rows.min(remaining).max(1);
    let rows = 2.0_f32.powf(LOG_MIN_ROWS + normalized_log.clamp(0.0, 1.0) * LOG_RANGE);
    (rows.round() as u32).clamp(floor, remaining)
}

#[inline]
fn activate(value: f32) -> f32 {
    if value >= 0.0 {
        value
    } else {
        value * LEAKY_SLOPE
    }
}

#[inline]
fn activate_derivative(output: f32) -> f32 {
    if output >= 0.0 { 1.0 } else { LEAKY_SLOPE }
}

fn next_random(state: &mut u32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    (*state as f32) / (u32::MAX as f32)
}

fn next_random_index(state: &mut u32, len: usize) -> usize {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*state as usize) % len.max(1)
}

#[cfg(test)]
mod tests;
