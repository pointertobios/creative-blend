//! 实体选中与覆盖层线段生成：选中集合、拾取和按实体缓存的边都属于业务逻辑，
//! 世界任务只接收最终的线段列表。
//!
//! 普通模式只显示摄像机可见的轮廓边，并把更粗的轮廓线向物体外侧偏移；顶点模式显示完整网格线。
//! 位置/旋转/缩放模式仍显示轮廓，三维把手由独立的光栅层绘制，不在这里生成线段。

use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    sync::Arc,
};

use cbl_path_tracer::GuideSegment;
use glam::Vec3;

use crate::{
    edit_mode::EditMode,
    gizmo::GuideView,
    world::{EntityId, EntityMesh, SceneSnapshot},
};

/// 网格线的线性空间颜色。
const GUIDE_COLOR: [f32; 3] = [1.0, 0.8, 0.25];
/// 网格线的物理像素线宽。
const GUIDE_WIDTH: f32 = 2.0;
/// 轮廓线比网格线更粗。
const OUTLINE_WIDTH: f32 = 4.0;
/// 轮廓线内缘与物体边界之间保留的物理像素间隙。
const OUTLINE_GAP: f32 = 1.0;
/// 默认缓存多少个实体的网格边。
const DEFAULT_GUIDE_CACHE_CAPACITY: usize = 32;

/// 选中实体集合与按实体缓存的网格边。
///
/// 场景快照变化时缓存的边已经过期，会整体丢弃。
pub(crate) struct Selection {
    selected: BTreeSet<EntityId>,
    scene: Option<Arc<SceneSnapshot>>,
    cache: GuideCache,
}

impl Default for Selection {
    fn default() -> Self {
        Self::new(DEFAULT_GUIDE_CACHE_CAPACITY)
    }
}

impl Selection {
    /// 引导线缓存最多保留 `capacity` 个实体。
    pub fn new(capacity: usize) -> Self {
        Self {
            selected: BTreeSet::new(),
            scene: None,
            cache: GuideCache::new(capacity),
        }
    }

    /// 观察世界发布的场景快照；快照变化时丢弃所有缓存的引导线。
    ///
    /// 返回是否丢弃了缓存，调用方据此决定是否需要重新提交流线。
    pub fn observe_scene(&mut self, scene: &Arc<SceneSnapshot>) -> bool {
        if self
            .scene
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, scene))
        {
            return false;
        }
        self.scene = Some(scene.clone());
        self.cache.clear();
        true
    }

    /// 用一次点击的结果替换选中集合；`None`（点到空处）清空选中。
    pub fn click(&mut self, hit: Option<EntityId>) {
        self.selected.clear();
        self.selected.extend(hit);
    }

    /// 实体是否在选中集合里。
    pub fn is_selected(&self, id: EntityId) -> bool {
        self.selected.contains(&id)
    }

    /// 当前选中的第一个实体；编辑把手只显示在它身上。
    pub fn selected(&self) -> Option<EntityId> {
        self.selected.iter().next().copied()
    }

    /// 当前要显示的覆盖层线段；`playing` 为 true（Play 模式）时不显示任何线段。
    ///
    /// 轮廓与网格线来自按实体缓存的边；编辑把手属于独立的光栅层，不在这里生成。
    pub fn displayed_guides(
        &mut self,
        scene: &SceneSnapshot,
        playing: bool,
        mode: EditMode,
        view: GuideView,
    ) -> Vec<GuideSegment> {
        self.selected.retain(|id| scene.contains(*id));
        if playing {
            return Vec::new();
        }
        let selected: Vec<EntityId> = self.selected.iter().copied().collect();
        let mut guides = Vec::new();
        for id in selected {
            if let Some(entity) = scene.entity(id) {
                let mesh = self.cache.get_or_insert(id, entity);
                match mode {
                    EditMode::Vertex => guides.extend_from_slice(&mesh.wireframe),
                    EditMode::Normal
                    | EditMode::Position
                    | EditMode::Rotation
                    | EditMode::Scale => {
                        guides.extend(silhouette(&mesh.edges, &view));
                    }
                }
            }
        }
        guides
    }
}

/// 按实体 id 缓存网格边，容量满时淘汰最久未用的实体。
struct GuideCache {
    capacity: usize,
    entries: HashMap<EntityId, Arc<MeshLines>>,
    /// 最近使用顺序：队首最久未用。
    order: VecDeque<EntityId>,
}

impl GuideCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn get_or_insert(&mut self, id: EntityId, entity: &EntityMesh) -> Arc<MeshLines> {
        if let Some(lines) = self.entries.get(&id) {
            let lines = lines.clone();
            self.touch(id);
            return lines;
        }
        let lines = Arc::new(MeshLines::new(&entity.positions, &entity.indices));
        self.entries.insert(id, lines.clone());
        self.touch(id);
        while self.entries.len() > self.capacity {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
        lines
    }

    fn touch(&mut self, id: EntityId) {
        if let Some(position) = self.order.iter().position(|entry| *entry == id) {
            self.order.remove(position);
        }
        self.order.push_back(id);
    }
}

/// 一个实体的完整网格线与用于轮廓判定的相邻面法线。
struct MeshLines {
    wireframe: Box<[GuideSegment]>,
    edges: Box<[MeshEdge]>,
}

struct MeshEdge {
    start: Vec3,
    end: Vec3,
    normals: [Vec3; 2],
    /// 与每条法线对应的第三个顶点；用于判断轮廓的外侧方向。
    opposites: [Vec3; 2],
    /// 相邻三角形数量；超过 2 的非流形边作为轮廓边处理。
    adjacent: u8,
}

impl MeshLines {
    /// 按端点位置合并重复顶点，使共享同一几何边的三角形能参与轮廓判定。
    fn new(positions: &[Vec3], indices: &[u32]) -> Self {
        let mut edges: HashMap<([i64; 3], [i64; 3]), MeshEdge> = HashMap::new();
        for triangle in indices.as_chunks::<3>().0 {
            let [a, b, c] = [0, 1, 2].map(|corner| positions[triangle[corner] as usize]);
            let normal = (b - a).cross(c - a);
            for (slot, [start, end]) in [[a, b], [b, c], [c, a]].into_iter().enumerate() {
                let opposite = [c, a, b][slot];
                let (start_key, end_key) = (position_key(start), position_key(end));
                if start_key == end_key {
                    continue;
                }
                let key = if start_key <= end_key {
                    (start_key, end_key)
                } else {
                    (end_key, start_key)
                };
                let edge = edges.entry(key).or_insert(MeshEdge {
                    start,
                    end,
                    normals: [Vec3::ZERO; 2],
                    opposites: [Vec3::ZERO; 2],
                    adjacent: 0,
                });
                edge.adjacent = edge.adjacent.saturating_add(1);
                if edge.adjacent <= 2 {
                    let index = edge.adjacent as usize - 1;
                    edge.normals[index] = normal;
                    edge.opposites[index] = opposite;
                }
            }
        }
        let wireframe: Box<[GuideSegment]> = edges
            .values()
            .map(|edge| GuideSegment {
                start: edge.start,
                end: edge.end,
                color: GUIDE_COLOR,
                width: GUIDE_WIDTH,
                always_on_top: false,
            })
            .collect();
        Self {
            wireframe,
            edges: edges.into_values().collect(),
        }
    }
}

fn position_key(position: Vec3) -> [i64; 3] {
    [
        (position.x * 10_000.0).round() as i64,
        (position.y * 10_000.0).round() as i64,
        (position.z * 10_000.0).round() as i64,
    ]
}

/// 一条边两侧的三角形一个朝向摄像机、另一个背向时为轮廓边；只有单个相邻三角形的边界边始终显示。
///
/// 每条轮廓边先求屏幕空间朝外方向，再按共享顶点汇总；同一顶点只偏移一次，
/// 因此相邻边在顶点处连续，不会因各自偏移而断开。轮廓线整体向物体外侧平移
/// 半个线宽加一个间隙，使内缘贴在物体轮廓之外而不是压在边界上；
/// 轮廓作为选中指示始终叠加在最上层，避免被其它几何遮挡而看起来缺边。
fn silhouette(edges: &[MeshEdge], view: &GuideView) -> Vec<GuideSegment> {
    let mut selected = Vec::new();
    for edge in edges {
        let Some(outward) = silhouette_outward(edge, view) else {
            continue;
        };
        selected.push((edge, outward));
    }

    let mut offsets: HashMap<[i64; 3], [f32; 2]> = HashMap::new();
    for (edge, outward) in &selected {
        for point in [edge.start, edge.end] {
            let sum = offsets.entry(position_key(point)).or_insert([0.0; 2]);
            sum[0] += outward[0];
            sum[1] += outward[1];
        }
    }
    for direction in offsets.values_mut() {
        let length = (direction[0] * direction[0] + direction[1] * direction[1]).sqrt();
        if length > 1.0e-4 {
            direction[0] /= length;
            direction[1] /= length;
        } else {
            *direction = [0.0; 2];
        }
    }

    let mut segments = Vec::with_capacity(selected.len());
    for (edge, outward) in selected {
        let start_direction = offsets
            .get(&position_key(edge.start))
            .copied()
            .unwrap_or(outward);
        let end_direction = offsets
            .get(&position_key(edge.end))
            .copied()
            .unwrap_or(outward);
        segments.push(GuideSegment {
            start: offset_point(edge.start, start_direction, view),
            end: offset_point(edge.end, end_direction, view),
            color: GUIDE_COLOR,
            width: OUTLINE_WIDTH,
            always_on_top: true,
        });
    }
    segments
}

/// 判断边是否为轮廓边，并返回它在屏幕空间的朝外单位方向。
fn silhouette_outward(edge: &MeshEdge, view: &GuideView) -> Option<[f32; 2]> {
    let reference = match edge.adjacent {
        0 => return None,
        1 => Some(edge.opposites[0]),
        2 => {
            let midpoint = (edge.start + edge.end) * 0.5;
            let to_camera = view.position - midpoint;
            let front = [
                edge.normals[0].dot(to_camera) > 0.0,
                edge.normals[1].dot(to_camera) > 0.0,
            ];
            if front[0] == front[1] {
                return None;
            }
            Some(edge.opposites[usize::from(!front[0])])
        }
        _ => None,
    };

    let (Some(start), Some(end)) = (view.project(edge.start), view.project(edge.end)) else {
        return Some([0.0; 2]);
    };
    let direction = [end[0] - start[0], end[1] - start[1]];
    let length = (direction[0] * direction[0] + direction[1] * direction[1]).sqrt();
    if length < 1.0e-4 {
        return Some([0.0; 2]);
    }
    let mut outward = [-direction[1] / length, direction[0] / length];

    // 轮廓处的表面法线几乎与视线垂直，它在屏幕上的投影稳定地指向外侧。
    let normal = match edge.adjacent {
        1 => edge.normals[0].normalize_or_zero(),
        2 => edge.normals[0].normalize_or_zero() + edge.normals[1].normalize_or_zero(),
        _ => Vec3::ZERO,
    };
    let screen_normal = [view.right().dot(normal), -view.up().dot(normal)];
    let hint = if screen_normal[0] * screen_normal[0] + screen_normal[1] * screen_normal[1] > 1.0e-6
    {
        Some(screen_normal)
    } else {
        reference
            .and_then(|point| view.project(point))
            .map(|reference| {
                let midpoint = [(start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5];
                [midpoint[0] - reference[0], midpoint[1] - reference[1]]
            })
    };
    if let Some(hint) = hint
        && outward[0] * hint[0] + outward[1] * hint[1] < 0.0
    {
        outward = [-outward[0], -outward[1]];
    }
    Some(outward)
}

/// 把世界空间点沿屏幕方向平移半个轮廓线宽加一个间隙。
fn offset_point(point: Vec3, direction: [f32; 2], view: &GuideView) -> Vec3 {
    let pixels = OUTLINE_WIDTH * 0.5 + OUTLINE_GAP;
    let world_per_pixel = view.world_per_pixel(view.depth(point));
    point
        + view.right() * (direction[0] * pixels * world_per_pixel)
        + view.up() * (-direction[1] * pixels * world_per_pixel)
}

/// 返回射线最近命中的实体；`direction` 必须是单位向量。
pub(crate) fn pick_entity(
    scene: &SceneSnapshot,
    origin: Vec3,
    direction: Vec3,
) -> Option<EntityId> {
    let mut nearest = f32::INFINITY;
    let mut hit = None;
    for entity in scene.entities.iter() {
        for triangle in entity.indices.as_chunks::<3>().0 {
            let triangle = [0, 1, 2].map(|corner| entity.positions[triangle[corner] as usize]);
            if let Some(distance) = ray_triangle_distance(origin, direction, triangle)
                && distance < nearest
            {
                nearest = distance;
                hit = Some(entity.id);
            }
        }
    }
    hit
}

/// Möller–Trumbore 求交：正反面都算命中，交点必须在射线前方。
fn ray_triangle_distance(origin: Vec3, direction: Vec3, [a, b, c]: [Vec3; 3]) -> Option<f32> {
    let edge1 = b - a;
    let edge2 = c - a;
    let p = direction.cross(edge2);
    let determinant = edge1.dot(p);
    if determinant.abs() < 1.0e-8 {
        return None;
    }
    let inverse = determinant.recip();
    let offset = origin - a;
    let u = offset.dot(p) * inverse;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = offset.cross(edge1);
    let v = direction.dot(q) * inverse;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let distance = edge2.dot(q) * inverse;
    (distance > 0.0).then_some(distance)
}

#[cfg(test)]
mod tests;
