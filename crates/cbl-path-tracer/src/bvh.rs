//! 带空间切分的包围盒层次（S-BVH）。
//!
//! 树只索引调用者提供的图元包围盒和原始索引，不包含材质、法线等渲染专用数据，
//! 因此同一份树可以直接用于路径追踪之外的射线查询、遮挡判断或范围查询。
//!
//! 构建时同时评估沿质心切分的对象切分和沿包围盒空间切分的空间切分；空间切分会把
//! 跨越切分平面的图元同时放入两侧，因此一个图元索引可能在 `Sbvh::references` 中
//! 出现多次。重复引用受全局预算限制，最多为图元数量的 4 倍。

use glam::Vec3;

/// 候选切分平面数量，对象切分和空间切分共用。
const BIN_COUNT: usize = 16;
/// 叶节点最多容纳的引用数量。
const MAX_LEAF_SIZE: usize = 4;
/// 树的最大深度；超过后强制生成叶节点，保证 GPU 遍历栈不会溢出。
///
/// 与 `path_trace.wgsl` 的 `MAX_TRAVERSAL_STACK` 绑定：内节点最深出现在第
/// `MAX_DEPTH - 1` 层，遍历栈峰值约为 `MAX_DEPTH + 1`。提高这个值必须同步提高栈容量，
/// 否则遍历会越界写栈。
const MAX_DEPTH: usize = 48;
/// 引用总数相对图元数量的上限倍数，用于限制空间切分造成的重复引用。
const DUPLICATION_FACTOR: usize = 4;

/// 世界空间轴对齐包围盒。空包围盒的 `min` 为 `+∞`、`max` 为 `-∞`，可安全参与合并。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub(crate) const EMPTY: Self = Self {
        min: Vec3::INFINITY,
        max: Vec3::NEG_INFINITY,
    };

    /// 三个点（通常是三角形顶点）的最小包围盒。
    pub fn from_points(points: [Vec3; 3]) -> Self {
        Self {
            min: points[0].min(points[1]).min(points[2]),
            max: points[0].max(points[1]).max(points[2]),
        }
    }

    pub(crate) fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub(crate) fn centroid(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// 表面积启发式的代价基数；退化或非有限包围盒返回 0。
    pub(crate) fn surface_area(self) -> f32 {
        let extent = (self.max - self.min).max(Vec3::ZERO);
        let area = 2.0 * (extent.x * extent.y + extent.y * extent.z + extent.z * extent.x);
        if area.is_finite() { area } else { 0.0 }
    }

    fn is_valid(self) -> bool {
        self.min.is_finite()
            && self.max.is_finite()
            && self.min.x <= self.max.x
            && self.min.y <= self.max.y
            && self.min.z <= self.max.z
    }

    /// 射线与包围盒的 `[t_min, t_max]` 参数区间；方向分量为 0 时要求射线在该轴位于盒内。
    pub(crate) fn ray_interval(self, origin: Vec3, direction: Vec3) -> Option<(f32, f32)> {
        let mut t_min = 0.0_f32;
        let mut t_max = f32::INFINITY;
        for axis in 0..3 {
            let origin = origin[axis];
            let direction = direction[axis];
            if direction.abs() < 1.0e-8 {
                if origin < self.min[axis] || origin > self.max[axis] {
                    return None;
                }
                continue;
            }
            let inverse = direction.recip();
            let mut near = (self.min[axis] - origin) * inverse;
            let mut far = (self.max[axis] - origin) * inverse;
            if near > far {
                std::mem::swap(&mut near, &mut far);
            }
            t_min = t_min.max(near);
            t_max = t_max.min(far);
            if t_min > t_max {
                return None;
            }
        }
        Some((t_min, t_max))
    }
}

/// 节点类型。内部节点始终有两个子节点；叶节点引用一段连续的图元索引。
#[derive(Clone, Copy, Debug)]
pub(crate) enum NodeKind {
    Inner {
        left: u32,
        right: u32,
    },
    Leaf {
        first_reference: u32,
        reference_count: u32,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Node {
    pub bounds: Aabb,
    pub kind: NodeKind,
}

/// 只保存包围盒层次的 S-BVH；图元本身由调用者持有，并通过索引引用。
#[derive(Clone, Debug, Default)]
pub struct Sbvh {
    nodes: Vec<Node>,
    references: Vec<u32>,
}

impl Sbvh {
    /// 为每个包围盒建立一个图元索引（迭代顺序即索引）。
    ///
    /// 非有限或空包围盒会被跳过，但不会改变其余图元的索引。
    pub fn build(bounds: impl IntoIterator<Item = Aabb>) -> Self {
        let primitives: Vec<BuildPrimitive> = bounds
            .into_iter()
            .enumerate()
            .filter_map(|(index, bounds)| {
                bounds.is_valid().then_some(BuildPrimitive {
                    primitive: u32::try_from(index).expect("图元数量超过 u32::MAX"),
                    bounds,
                    centroid: bounds.centroid(),
                })
            })
            .collect();

        if primitives.is_empty() {
            return Self {
                nodes: vec![PLACEHOLDER_NODE],
                references: Vec::new(),
            };
        }

        let mut nodes = vec![PLACEHOLDER_NODE];
        let mut references = Vec::new();
        let mut budget = primitives
            .len()
            .saturating_mul(DUPLICATION_FACTOR)
            .saturating_sub(primitives.len());
        let mut pending = vec![(0_u32, primitives, 0_usize)];

        while let Some((node_index, refs, depth)) = pending.pop() {
            let bounds = refs.iter().fold(Aabb::EMPTY, |bounds, reference| {
                bounds.union(reference.bounds)
            });

            let split = if depth < MAX_DEPTH {
                choose_split(&refs, bounds, budget)
            } else {
                None
            };
            let Some(split) = split else {
                let first_reference =
                    u32::try_from(references.len()).expect("BVH 引用数量超过 u32::MAX");
                references.extend(refs.iter().map(|reference| reference.primitive));
                nodes[node_index as usize] = Node {
                    bounds,
                    kind: NodeKind::Leaf {
                        first_reference,
                        reference_count: u32::try_from(refs.len())
                            .expect("叶节点引用数量超过 u32::MAX"),
                    },
                };
                continue;
            };

            let reference_count = refs.len();
            let (left, right) = match split.kind {
                SplitKind::Object => partition_object(refs, split.axis, split.position),
                SplitKind::Spatial => {
                    let (left, right) = partition_spatial(refs, split.axis, split.position);
                    let duplicated = left.len() + right.len() - reference_count;
                    budget = budget.saturating_sub(duplicated);
                    (left, right)
                }
                SplitKind::Median => partition_median(refs, split.axis),
            };

            let left_index = nodes.len() as u32;
            nodes.push(PLACEHOLDER_NODE);
            let right_index = nodes.len() as u32;
            nodes.push(PLACEHOLDER_NODE);
            nodes[node_index as usize] = Node {
                bounds,
                kind: NodeKind::Inner {
                    left: left_index,
                    right: right_index,
                },
            };
            pending.push((right_index, right, depth + 1));
            pending.push((left_index, left, depth + 1));
        }

        Self { nodes, references }
    }

    pub(crate) fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// 叶节点引用的图元索引；同一索引可能因空间切分而重复出现。
    pub(crate) fn references(&self) -> &[u32] {
        &self.references
    }

    /// 枚举射线可能命中的图元索引，顺序不保证且可能包含重复索引。
    #[allow(dead_code)]
    pub fn ray_candidates(&self, origin: Vec3, direction: Vec3) -> Vec<u32> {
        let mut candidates = Vec::new();
        let Some(root) = self.nodes.first() else {
            return candidates;
        };
        let mut pending = vec![root];
        while let Some(node) = pending.pop() {
            if node.bounds.ray_interval(origin, direction).is_none() {
                continue;
            }
            match node.kind {
                NodeKind::Leaf {
                    first_reference,
                    reference_count,
                } => {
                    let start = first_reference as usize;
                    let end = start + reference_count as usize;
                    candidates.extend_from_slice(&self.references[start..end]);
                }
                NodeKind::Inner { left, right } => {
                    pending.push(&self.nodes[left as usize]);
                    pending.push(&self.nodes[right as usize]);
                }
            }
        }
        candidates
    }
}

const PLACEHOLDER_NODE: Node = Node {
    bounds: Aabb {
        min: Vec3::ZERO,
        max: Vec3::ZERO,
    },
    kind: NodeKind::Leaf {
        first_reference: 0,
        reference_count: 0,
    },
};

#[derive(Clone, Copy)]
struct BuildPrimitive {
    primitive: u32,
    bounds: Aabb,
    centroid: Vec3,
}

#[derive(Clone, Copy)]
enum SplitKind {
    Object,
    Spatial,
    /// 质心完全重合等无法按坐标切分时的兜底：按排序后的数量对半分。
    Median,
}

#[derive(Clone, Copy)]
struct Split {
    axis: usize,
    position: f32,
    kind: SplitKind,
    cost: f32,
}

/// 选择代价最低的切分；无法切分或切分不划算时返回 `None`（构建叶节点）。
fn choose_split(bounds: &[BuildPrimitive], node_bounds: Aabb, budget: usize) -> Option<Split> {
    let object = best_object_split(bounds);
    let spatial = best_spatial_split(bounds, node_bounds, budget);
    let best = match (object, spatial) {
        (Some(object), Some(spatial)) => {
            if spatial.cost < object.cost {
                Some(spatial)
            } else {
                Some(object)
            }
        }
        (object, spatial) => object.or(spatial),
    };

    if bounds.len() <= MAX_LEAF_SIZE {
        let leaf_cost = node_bounds.surface_area() * bounds.len() as f32;
        return best.filter(|split| split.cost < leaf_cost);
    }

    Some(best.unwrap_or_else(|| {
        let axis = largest_centroid_extent(bounds);
        Split {
            axis,
            position: 0.0,
            kind: SplitKind::Median,
            cost: f32::INFINITY,
        }
    }))
}

fn best_object_split(bounds: &[BuildPrimitive]) -> Option<Split> {
    let mut best: Option<Split> = None;
    for axis in 0..3 {
        let (centroid_min, centroid_max) = centroid_range(bounds, axis);
        let extent = centroid_max - centroid_min;
        if extent <= 1.0e-6 {
            continue;
        }

        let mut counts = [0_usize; BIN_COUNT];
        let mut bin_bounds = [Aabb::EMPTY; BIN_COUNT];
        for reference in bounds {
            let bin = bin_index(reference.centroid[axis], centroid_min, extent);
            counts[bin] += 1;
            bin_bounds[bin] = bin_bounds[bin].union(reference.bounds);
        }

        let mut left_counts = [0_usize; BIN_COUNT];
        let mut left_bounds = [Aabb::EMPTY; BIN_COUNT];
        let mut count = 0;
        let mut accumulated = Aabb::EMPTY;
        for bin in 0..BIN_COUNT {
            count += counts[bin];
            accumulated = accumulated.union(bin_bounds[bin]);
            left_counts[bin] = count;
            left_bounds[bin] = accumulated;
        }

        let mut right_counts = [0_usize; BIN_COUNT];
        let mut right_bounds = [Aabb::EMPTY; BIN_COUNT];
        let mut count = 0;
        let mut accumulated = Aabb::EMPTY;
        for bin in (0..BIN_COUNT).rev() {
            count += counts[bin];
            accumulated = accumulated.union(bin_bounds[bin]);
            right_counts[bin] = count;
            right_bounds[bin] = accumulated;
        }

        for bin in 0..BIN_COUNT - 1 {
            let left_count = left_counts[bin];
            let right_count = right_counts[bin + 1];
            if left_count == 0 || right_count == 0 {
                continue;
            }
            let cost = left_bounds[bin].surface_area() * left_count as f32
                + right_bounds[bin + 1].surface_area() * right_count as f32;
            let position = centroid_min + extent * (bin + 1) as f32 / BIN_COUNT as f32;
            if best.is_none_or(|best| cost < best.cost) {
                best = Some(Split {
                    axis,
                    position,
                    kind: SplitKind::Object,
                    cost,
                });
            }
        }
    }
    best
}

fn best_spatial_split(
    bounds: &[BuildPrimitive],
    node_bounds: Aabb,
    budget: usize,
) -> Option<Split> {
    if budget == 0 {
        return None;
    }

    let mut best: Option<Split> = None;
    for axis in 0..3 {
        let minimum = node_bounds.min[axis];
        let extent = node_bounds.max[axis] - minimum;
        if extent <= 1.0e-6 {
            continue;
        }
        for bin in 1..BIN_COUNT {
            let position = minimum + extent * bin as f32 / BIN_COUNT as f32;
            let Some(evaluation) = evaluate_spatial(bounds, axis, position) else {
                continue;
            };
            if evaluation.duplicated == 0
                || evaluation.duplicated > budget
                || evaluation.duplicated >= bounds.len()
            {
                continue;
            }
            if best.is_none_or(|best| evaluation.cost < best.cost) {
                best = Some(Split {
                    axis,
                    position,
                    kind: SplitKind::Spatial,
                    cost: evaluation.cost,
                });
            }
        }
    }
    best
}

struct SpatialEvaluation {
    cost: f32,
    duplicated: usize,
}

fn evaluate_spatial(
    bounds: &[BuildPrimitive],
    axis: usize,
    position: f32,
) -> Option<SpatialEvaluation> {
    let mut left_count = 0;
    let mut right_count = 0;
    let mut duplicated = 0;
    let mut left_bounds = Aabb::EMPTY;
    let mut right_bounds = Aabb::EMPTY;
    for reference in bounds {
        let minimum = reference.bounds.min[axis];
        let maximum = reference.bounds.max[axis];
        if maximum <= position {
            left_count += 1;
            left_bounds = left_bounds.union(reference.bounds);
        } else if minimum >= position {
            right_count += 1;
            right_bounds = right_bounds.union(reference.bounds);
        } else {
            duplicated += 1;
            left_count += 1;
            right_count += 1;
            left_bounds = left_bounds.union(clip_bounds(*reference, axis, position, Side::Left));
            right_bounds = right_bounds.union(clip_bounds(*reference, axis, position, Side::Right));
        }
    }
    if left_count == 0 || right_count == 0 {
        return None;
    }
    let cost = left_bounds.surface_area() * left_count as f32
        + right_bounds.surface_area() * right_count as f32;
    Some(SpatialEvaluation { cost, duplicated })
}

fn partition_object(
    bounds: Vec<BuildPrimitive>,
    axis: usize,
    position: f32,
) -> (Vec<BuildPrimitive>, Vec<BuildPrimitive>) {
    bounds
        .into_iter()
        .partition(|reference| reference.centroid[axis] < position)
}

fn partition_median(
    mut bounds: Vec<BuildPrimitive>,
    axis: usize,
) -> (Vec<BuildPrimitive>, Vec<BuildPrimitive>) {
    bounds.sort_by(|left, right| left.centroid[axis].total_cmp(&right.centroid[axis]));
    let right = bounds.split_off(bounds.len() / 2);
    (bounds, right)
}

#[derive(Clone, Copy)]
enum Side {
    Left,
    Right,
}

/// 把跨越切分平面的图元包围盒裁剪到指定一侧；裁剪后的包围盒只覆盖该子树需要考虑的部分。
fn clip_bounds(reference: BuildPrimitive, axis: usize, position: f32, side: Side) -> Aabb {
    let mut bounds = reference.bounds;
    match side {
        Side::Left => bounds.max[axis] = bounds.max[axis].min(position),
        Side::Right => bounds.min[axis] = bounds.min[axis].max(position),
    }
    bounds
}

fn clipped_reference(
    reference: BuildPrimitive,
    axis: usize,
    position: f32,
    side: Side,
) -> BuildPrimitive {
    let bounds = clip_bounds(reference, axis, position, side);
    BuildPrimitive {
        primitive: reference.primitive,
        bounds,
        centroid: bounds.centroid(),
    }
}

fn partition_spatial(
    bounds: Vec<BuildPrimitive>,
    axis: usize,
    position: f32,
) -> (Vec<BuildPrimitive>, Vec<BuildPrimitive>) {
    let mut left = Vec::new();
    let mut right = Vec::new();
    for reference in bounds {
        let minimum = reference.bounds.min[axis];
        let maximum = reference.bounds.max[axis];
        if maximum <= position {
            left.push(reference);
        } else if minimum >= position {
            right.push(reference);
        } else {
            left.push(clipped_reference(reference, axis, position, Side::Left));
            right.push(clipped_reference(reference, axis, position, Side::Right));
        }
    }
    (left, right)
}

fn centroid_range(bounds: &[BuildPrimitive], axis: usize) -> (f32, f32) {
    bounds.iter().fold(
        (f32::INFINITY, f32::NEG_INFINITY),
        |(minimum, maximum), reference| {
            (
                minimum.min(reference.centroid[axis]),
                maximum.max(reference.centroid[axis]),
            )
        },
    )
}

fn bin_index(value: f32, minimum: f32, extent: f32) -> usize {
    let normalized = ((value - minimum) / extent).clamp(0.0, 1.0);
    ((normalized * BIN_COUNT as f32) as usize).min(BIN_COUNT - 1)
}

fn largest_centroid_extent(bounds: &[BuildPrimitive]) -> usize {
    let mut axis = 0;
    let mut largest = -1.0;
    for candidate in 0..3 {
        let (minimum, maximum) = centroid_range(bounds, candidate);
        let extent = maximum - minimum;
        if extent > largest {
            largest = extent;
            axis = candidate;
        }
    }
    axis
}

#[cfg(test)]
mod tests;
