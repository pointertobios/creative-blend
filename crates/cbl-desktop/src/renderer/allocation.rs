//! 采样设备及其任务占比的模型。
//!
//! 占比描述各显卡在整屏像素行上的分工，所有可计算设备的占比之和恒为 1。
//! 调整某一台的占比时，其余可计算设备按当前占比等比缩放以维持总和。

/// 采样设备的计算能力类别。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SamplingDeviceKind {
    /// 一块承担部分像素行的显卡，所有显卡地位平等。
    Gpu,
    /// 已枚举但无法创建计算设备的适配器。
    UnavailableGpu,
}

/// 参与整屏分工的一台采样设备及其占比（0..=1）。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SamplingDevice {
    /// 跨运行稳定的标识，用于持久化占比。
    pub id: String,
    /// 展示给用户的设备名。
    pub name: String,
    pub kind: SamplingDeviceKind,
    /// 整屏像素行的占比。
    pub share: f32,
}

impl SamplingDevice {
    /// 该设备当前是否实际分担采样。
    pub(crate) fn computes(&self) -> bool {
        self.kind == SamplingDeviceKind::Gpu && self.share > 0.0
    }

    /// 该设备的占比是否可被用户调整。
    pub(crate) fn adjustable(&self) -> bool {
        self.kind == SamplingDeviceKind::Gpu
    }
}

/// 所有采样设备及其占比；可计算设备的占比之和为 1。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DeviceAllocation {
    pub devices: Vec<SamplingDevice>,
}

impl DeviceAllocation {
    /// 用给定设备构造分配并归一化到总和 1。
    pub(crate) fn new(devices: Vec<SamplingDevice>) -> Self {
        let mut allocation = Self { devices };
        allocation.normalize();
        allocation
    }

    /// 把可计算设备的占比归一化到总和 1；全部为 0 时平均分给可计算设备。
    pub(crate) fn normalize(&mut self) {
        let adjustable: Vec<usize> = self
            .devices
            .iter()
            .enumerate()
            .filter(|(_, device)| device.adjustable())
            .map(|(index, _)| index)
            .collect();
        if adjustable.is_empty() {
            return;
        }
        let mut sum: f32 = adjustable
            .iter()
            .map(|&i| self.devices[i].share.max(0.0))
            .sum();
        if !(sum.is_finite() && sum > 1.0e-6) {
            let each = 1.0 / adjustable.len() as f32;
            for &index in &adjustable {
                self.devices[index].share = each;
            }
            sum = 1.0;
        }
        for &index in &adjustable {
            self.devices[index].share = (self.devices[index].share.max(0.0) / sum).clamp(0.0, 1.0);
        }
        let mut accumulated = 0.0_f32;
        for (position, &index) in adjustable.iter().enumerate() {
            if position + 1 == adjustable.len() {
                self.devices[index].share = (1.0 - accumulated).max(0.0);
            } else {
                accumulated += self.devices[index].share;
            }
        }
    }

    /// 设置某设备的占比，其余可计算设备按当前占比等比缩放。
    ///
    /// 不可计算设备的占比固定为 0；索引越界或设备不可调时不做任何修改。
    pub(crate) fn set_share(&mut self, index: usize, value: f32) {
        let Some(device) = self.devices.get(index) else {
            return;
        };
        if !device.adjustable() {
            return;
        }
        let value = if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let other_indices: Vec<usize> = self
            .devices
            .iter()
            .enumerate()
            .filter(|(other, device)| *other != index && device.adjustable())
            .map(|(other, _)| other)
            .collect();
        let remaining = (1.0 - value).max(0.0);
        let others_sum: f32 = other_indices
            .iter()
            .map(|&other| self.devices[other].share.max(0.0))
            .sum();

        if other_indices.is_empty() {
            self.devices[index].share = 1.0;
            return;
        }
        if others_sum <= 1.0e-6 {
            let each = remaining / other_indices.len() as f32;
            for &other in &other_indices {
                self.devices[other].share = each;
            }
        } else {
            for &other in &other_indices {
                self.devices[other].share =
                    (self.devices[other].share.max(0.0) / others_sum * remaining).clamp(0.0, 1.0);
            }
        }
        self.devices[index].share = value;
    }

    /// 逐设备分配像素行；只有实际计算且占比为正的设备获得非空区间。
    ///
    /// 返回的区间按设备在列表中的顺序连续排列，且覆盖 `0..height`（存在可计算设备时）。
    pub(crate) fn row_ranges(&self, height: u32) -> Vec<(usize, std::ops::Range<u32>)> {
        let active: Vec<usize> = self
            .devices
            .iter()
            .enumerate()
            .filter(|(_, device)| device.computes())
            .map(|(index, _)| index)
            .collect();
        if active.is_empty() || height == 0 {
            return Vec::new();
        }
        let total: f32 = active.iter().map(|&i| self.devices[i].share).sum();
        let mut counts: Vec<u32> = active
            .iter()
            .map(|&i| {
                let ideal = self.devices[i].share / total * height as f32;
                ideal.floor().max(0.0) as u32
            })
            .collect();
        let assigned: u32 = counts.iter().sum();
        let mut remainder = height.saturating_sub(assigned);
        // 按小数部分从大到小补齐取整误差。
        let mut order: Vec<usize> = (0..active.len()).collect();
        order.sort_by(|&a, &b| {
            let fa = self.devices[active[a]].share / total * height as f32 - counts[a] as f32;
            let fb = self.devices[active[b]].share / total * height as f32 - counts[b] as f32;
            fb.partial_cmp(&fa).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut cursor = 0;
        while remainder > 0 {
            counts[order[cursor % order.len()]] += 1;
            remainder -= 1;
            cursor += 1;
        }
        let mut ranges = Vec::with_capacity(active.len());
        let mut start = 0_u32;
        for (slot, &index) in active.iter().enumerate() {
            let end = start + counts[slot];
            ranges.push((index, start..end));
            start = end;
        }
        ranges
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(id: &str, kind: SamplingDeviceKind, share: f32) -> SamplingDevice {
        SamplingDevice {
            id: id.to_owned(),
            name: id.to_owned(),
            kind,
            share,
        }
    }

    fn gpu_pair(first: f32, second: f32) -> DeviceAllocation {
        DeviceAllocation::new(vec![
            device("gpu:0", SamplingDeviceKind::Gpu, first),
            device("gpu:1", SamplingDeviceKind::Gpu, second),
        ])
    }

    fn total(allocation: &DeviceAllocation) -> f32 {
        allocation.devices.iter().map(|device| device.share).sum()
    }

    #[test]
    fn raising_one_share_scales_the_others_proportionally() {
        let mut allocation = gpu_pair(0.5, 0.5);
        allocation.set_share(0, 0.8);
        assert!((allocation.devices[0].share - 0.8).abs() < 1e-6);
        assert!((allocation.devices[1].share - 0.2).abs() < 1e-6);
        assert!((total(&allocation) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn shares_stay_normalized_across_a_range_of_edits() {
        let mut allocation = gpu_pair(0.7, 0.3);
        for value in [0.0, 0.25, 1.0, 0.4, 0.66] {
            allocation.set_share(0, value);
            assert!((total(&allocation) - 1.0).abs() < 1e-6, "sum at {value}");
            assert!((allocation.devices[0].share - value).abs() < 1e-6);
        }
    }

    #[test]
    fn setting_to_full_share_zeroes_the_others() {
        let mut allocation = gpu_pair(0.5, 0.5);
        allocation.set_share(1, 1.0);
        assert_eq!(allocation.devices[0].share, 0.0);
        assert_eq!(allocation.devices[1].share, 1.0);
    }

    #[test]
    fn row_ranges_cover_every_row_without_gaps() {
        let mut allocation = gpu_pair(0.75, 0.25);
        allocation.set_share(0, 0.75);
        let height = 100;
        let ranges = allocation.row_ranges(height);
        let mut cursor = 0;
        for (_, range) in &ranges {
            assert_eq!(range.start, cursor);
            cursor = range.end;
        }
        assert_eq!(cursor, height);
        assert_eq!(ranges[0].0, 0);
        assert_eq!(ranges[1].0, 1);
        assert_eq!(ranges[0].1.len(), 75);
        assert_eq!(ranges[1].1.len(), 25);
    }

    #[test]
    fn zero_share_devices_get_no_rows() {
        let allocation = gpu_pair(1.0, 0.0);
        let ranges = allocation.row_ranges(50);
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].0, 0);
        assert_eq!(ranges[0].1, 0..50);
    }

    #[test]
    fn unavailable_gpu_is_never_adjustable_or_computed() {
        let mut allocation = DeviceAllocation::new(vec![
            device("gpu:0", SamplingDeviceKind::Gpu, 0.5),
            device("gpu:1", SamplingDeviceKind::Gpu, 0.5),
            device("igpu", SamplingDeviceKind::UnavailableGpu, 0.0),
        ]);
        allocation.set_share(2, 0.5);
        assert_eq!(allocation.devices[2].share, 0.0);
        assert!(!allocation.devices[2].computes());
        let ranges = allocation.row_ranges(10);
        assert!(ranges.iter().all(|(index, _)| *index != 2));
        assert!((total(&allocation) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn gpu_devices_share_equally_and_are_adjustable() {
        let mut allocation = DeviceAllocation::new(vec![
            device("gpu:0", SamplingDeviceKind::Gpu, 1.0),
            device("gpu:1", SamplingDeviceKind::Gpu, 0.0),
        ]);
        assert!(allocation.devices[1].adjustable());
        allocation.set_share(0, 0.5);
        // 其余可计算设备平分剩余。
        assert!((allocation.devices[0].share - 0.5).abs() < 1e-6);
        assert!((allocation.devices[1].share - 0.5).abs() < 1e-6);
        let ranges = allocation.row_ranges(40);
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges.iter().map(|(_, r)| r.len()).sum::<usize>(), 40);
        assert!(ranges.iter().any(|(index, _)| *index == 1));
    }

    #[test]
    fn normalize_recovers_from_all_zero() {
        let mut allocation = DeviceAllocation {
            devices: vec![
                device("gpu:0", SamplingDeviceKind::Gpu, 0.0),
                device("gpu:1", SamplingDeviceKind::Gpu, 0.0),
            ],
        };
        allocation.normalize();
        assert!((allocation.devices[0].share - 0.5).abs() < 1e-6);
        assert!((allocation.devices[1].share - 0.5).abs() < 1e-6);
    }
}
