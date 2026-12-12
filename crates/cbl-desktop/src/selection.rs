//! 实体选中与覆盖层线段生成：选中集合、拾取和按实体缓存的边都属于业务逻辑，
//! 世界任务只接收最终的线段列表。
//!
//! 普通模式只显示摄像机可见的轮廓边，并把更粗的轮廓线向物体外侧偏移；顶点模式显示完整网格线，
//! 位置/旋转/缩放模式在轮廓之上追加始终可见的本地三轴把手。

use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    sync::Arc,
};

use cbl_path_tracer::GuideSegment;
use glam::Vec3;

use crate::{
    edit_mode::EditMode,
    gizmo::{GuideView, append_gizmo},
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

    /// 当前要显示的覆盖层线段；`playing` 为 true（Play 模式）时不显示任何线段。
    ///
    /// 轮廓与网格线来自按实体缓存的边；把手每帧按当前视图生成，从而保持屏幕尺寸稳定。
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
            if let Some(node) = scene.node(id) {
                append_gizmo(mode, node.world_transform, &view, &mut guides);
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
mod tests {
    use super::*;
    use crate::world::{EntityMesh, MeshModel, SceneNode};
    use glam::Mat4;

    fn id(index: u32) -> EntityId {
        EntityId::from_index(index)
    }

    fn view() -> GuideView {
        GuideView {
            position: Vec3::new(0.0, 0.0, 5.0),
            direction: Vec3::NEG_Z,
            pixels_per_world: 100.0,
            view_projection: Mat4::IDENTITY,
            viewport: [800.0, 800.0],
        }
    }

    /// 位于 `z` 平面、边长 `2 * size` 的正方形，拆成两个共用索引的三角形。
    fn quad(index: u32, z: f32, size: f32) -> EntityMesh {
        EntityMesh {
            id: id(index),
            positions: Arc::from([
                Vec3::new(-size, -size, z),
                Vec3::new(size, -size, z),
                Vec3::new(size, size, z),
                Vec3::new(-size, size, z),
            ]),
            indices: Arc::from([0, 1, 2, 0, 2, 3]),
        }
    }

    fn cube(index: u32) -> EntityMesh {
        let cube = MeshModel::unit_cube();
        EntityMesh {
            id: id(index),
            positions: cube
                .vertices
                .iter()
                .map(|vertex| Vec3::from_array(vertex.position))
                .collect(),
            indices: Arc::from(cube.indices),
        }
    }

    fn sphere(index: u32) -> EntityMesh {
        let sphere = MeshModel::uv_sphere(48, 64);
        EntityMesh {
            id: id(index),
            positions: sphere
                .vertices
                .iter()
                .map(|vertex| Vec3::from_array(vertex.position))
                .collect(),
            indices: Arc::from(sphere.indices),
        }
    }

    fn perspective_view() -> GuideView {
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let view_projection = glam::camera::rh::proj::directx::perspective(
            45.0_f32.to_radians(),
            1280.0 / 800.0,
            0.05,
            1000.0,
        ) * Mat4::from_translation(-eye);
        GuideView {
            position: eye,
            direction: Vec3::NEG_Z,
            pixels_per_world: 966.0,
            view_projection,
            viewport: [1280.0, 800.0],
        }
    }

    fn scene(revision: u64, entities: Vec<EntityMesh>) -> SceneSnapshot {
        let nodes = entities
            .iter()
            .enumerate()
            .map(|(index, entity)| SceneNode {
                id: entity.id,
                name: format!("Entity {index}"),
                depth: 0,
                world_transform: Mat4::IDENTITY,
            })
            .collect();
        SceneSnapshot {
            revision,
            entities: entities.into(),
            nodes,
        }
    }

    #[test]
    fn picking_returns_the_nearest_entity_along_the_ray() {
        let scene = scene(1, vec![quad(0, -5.0, 1.0), quad(1, -2.0, 1.0)]);
        assert_eq!(
            pick_entity(&scene, Vec3::ZERO, Vec3::NEG_Z),
            Some(id(1)),
            "近处的实体优先"
        );
        assert_eq!(
            pick_entity(&scene, Vec3::ZERO, Vec3::Z),
            None,
            "射线背向所有三角形"
        );
    }

    #[test]
    fn clicking_replaces_the_selection_and_a_miss_clears_it() {
        let mut selection = Selection::default();
        selection.click(Some(id(3)));
        assert_eq!(
            selection.selected.iter().copied().collect::<Vec<_>>(),
            [id(3)]
        );
        selection.click(Some(id(4)));
        assert_eq!(
            selection.selected.iter().copied().collect::<Vec<_>>(),
            [id(4)]
        );
        selection.click(None);
        assert!(selection.selected.is_empty());
    }

    #[test]
    fn vertex_edit_generates_each_geometric_edge_once() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, vec![cube(0)]);
        let guides = selection.displayed_guides(&scene, false, EditMode::Vertex, view());
        assert_eq!(guides.len(), 18, "十二条立方体边与六个面的对角线各出现一次");

        let cached = selection.cache.entries[&id(0)].clone();
        assert_eq!(
            selection.displayed_guides(&scene, false, EditMode::Vertex, view()),
            guides,
            "再次访问命中缓存"
        );
        assert!(Arc::ptr_eq(&selection.cache.entries[&id(0)], &cached));
    }

    #[test]
    fn normal_edit_shows_only_silhouette_edges() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, vec![quad(0, 0.0, 1.0)]);
        let normal = selection.displayed_guides(&scene, false, EditMode::Normal, view());
        let vertex = selection.displayed_guides(&scene, false, EditMode::Vertex, view());

        assert_eq!(normal.len(), 4, "四条边界边，内部对角线不算轮廓");
        assert_eq!(vertex.len(), 5);
        assert!(normal.iter().all(|segment| segment.always_on_top));
    }

    #[test]
    fn outline_is_thicker_and_offset_outside_the_silhouette() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, vec![quad(0, 0.0, 1.0)]);
        let guides = selection.displayed_guides(&scene, false, EditMode::Normal, view());

        assert_eq!(guides.len(), 4);
        assert!(guides.iter().all(|segment| segment.width == OUTLINE_WIDTH));
        assert!(guides.iter().all(|segment| segment.width > GUIDE_WIDTH));
        assert!(
            guides
                .iter()
                .any(|segment| segment.start.x < -1.0 && segment.end.x < -1.0),
            "左边界向外移动"
        );
        assert!(
            guides
                .iter()
                .any(|segment| segment.start.x > 1.0 && segment.end.x > 1.0),
            "右边界向外移动"
        );
        assert!(
            guides
                .iter()
                .any(|segment| segment.start.y < -1.0 && segment.end.y < -1.0),
            "上边界向外移动"
        );
        assert!(
            guides
                .iter()
                .any(|segment| segment.start.y > 1.0 && segment.end.y > 1.0),
            "下边界向外移动"
        );
    }

    #[test]
    fn outline_forms_closed_loops_without_gaps() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, vec![cube(0)]);
        let guides = selection.displayed_guides(&scene, false, EditMode::Normal, view());
        assert_eq!(guides.len(), 4, "正对立方体一个面时轮廓是四条边");

        let mut endpoints: HashMap<[i64; 3], usize> = HashMap::new();
        for segment in &guides {
            *endpoints.entry(position_key(segment.start)).or_default() += 1;
            *endpoints.entry(position_key(segment.end)).or_default() += 1;
        }
        assert!(
            endpoints.values().all(|count| *count == 2),
            "相邻轮廓边必须共享同一个偏移后的顶点，不能留下缺口"
        );
    }

    #[test]
    fn sphere_silhouette_loop_is_closed() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, vec![sphere(0)]);
        let guides =
            selection.displayed_guides(&scene, false, EditMode::Normal, perspective_view());

        let mut endpoints: HashMap<[i64; 3], usize> = HashMap::new();
        for segment in &guides {
            *endpoints.entry(position_key(segment.start)).or_default() += 1;
            *endpoints.entry(position_key(segment.end)).or_default() += 1;
        }
        let broken = endpoints.values().filter(|count| **count != 2).count();
        assert_eq!(
            broken, 0,
            "球体轮廓应是闭合环，端点度数不为 2 说明有边缺失或重复: {endpoints:?}"
        );
    }

    #[test]
    fn sphere_outline_is_offset_outside_the_projected_silhouette() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, vec![sphere(0)]);
        let view = perspective_view();
        let guides = selection.displayed_guides(&scene, false, EditMode::Normal, view);
        let center = view.project(Vec3::ZERO).unwrap();

        for segment in &guides {
            for point in [segment.start, segment.end] {
                let projected = view.project(point).unwrap();
                let distance = ((projected[0] - center[0]).powi(2)
                    + (projected[1] - center[1]).powi(2))
                .sqrt();
                assert!(
                    distance > 97.0,
                    "球体半径 0.5 在屏幕上的半径约 96.6px，轮廓端点应在它之外: {distance}"
                );
            }
        }
    }

    #[test]
    fn edges_behind_the_camera_are_kept_without_offset() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, vec![quad(0, 10.0, 1.0)]);
        let guides =
            selection.displayed_guides(&scene, false, EditMode::Normal, perspective_view());

        assert_eq!(
            guides.len(),
            4,
            "投影失败的边仍要保留，交给覆盖层做近平面裁剪"
        );
    }

    #[test]
    fn gizmo_modes_append_always_on_top_handles() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, vec![cube(0)]);

        for mode in [EditMode::Position, EditMode::Rotation, EditMode::Scale] {
            let guides = selection.displayed_guides(&scene, false, mode, view());
            assert!(
                guides.iter().any(|segment| segment.width == OUTLINE_WIDTH),
                "轮廓仍然显示"
            );
            assert!(
                guides.iter().any(|segment| segment.always_on_top),
                "把手始终可见"
            );
        }
    }

    #[test]
    fn a_group_node_without_a_mesh_still_gets_a_gizmo() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = SceneSnapshot {
            revision: 0,
            entities: Arc::from([]),
            nodes: Arc::from([SceneNode {
                id: id(0),
                name: "Group".to_owned(),
                depth: 0,
                world_transform: Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)),
            }]),
        };
        let guides = selection.displayed_guides(&scene, false, EditMode::Position, view());
        assert!(!guides.is_empty());
        assert!(guides.iter().all(|segment| segment.always_on_top));
        assert!(
            (guides[0].start - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5,
            "把手位于实体本地原点"
        );
    }

    #[test]
    fn guide_cache_keeps_only_the_most_recently_used_entities() {
        let mut selection = Selection::new(2);
        let scene = scene(
            0,
            vec![quad(0, 0.0, 1.0), quad(1, 0.0, 1.0), quad(2, 0.0, 1.0)],
        );
        for cursor in [id(0), id(1), id(0), id(2)] {
            selection.click(Some(cursor));
            selection.displayed_guides(&scene, false, EditMode::Vertex, view());
        }
        assert!(selection.cache.entries.contains_key(&id(0)));
        assert!(selection.cache.entries.contains_key(&id(2)));
        assert!(
            !selection.cache.entries.contains_key(&id(1)),
            "最久未用的实体被淘汰"
        );
    }

    #[test]
    fn a_new_scene_snapshot_discards_cached_guides() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let first = Arc::new(scene(7, vec![quad(0, 0.0, 1.0)]));

        assert!(selection.observe_scene(&first));
        selection.displayed_guides(&first, false, EditMode::Vertex, view());
        assert_eq!(selection.cache.entries.len(), 1);

        assert!(!selection.observe_scene(&first), "同一快照保留缓存");
        assert_eq!(selection.cache.entries.len(), 1);

        let second = Arc::new(scene(8, vec![quad(0, 0.0, 1.0)]));
        assert!(selection.observe_scene(&second));
        assert!(selection.cache.entries.is_empty());
    }

    #[test]
    fn play_mode_hides_guides_without_filling_the_cache() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, vec![quad(0, 0.0, 1.0)]);

        assert!(
            selection
                .displayed_guides(&scene, true, EditMode::Normal, view())
                .is_empty()
        );
        assert!(selection.cache.entries.is_empty());
        assert!(
            !selection
                .displayed_guides(&scene, false, EditMode::Normal, view())
                .is_empty()
        );
    }

    #[test]
    fn missing_entities_are_dropped_from_the_selection() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, Vec::new());

        assert!(
            selection
                .displayed_guides(&scene, false, EditMode::Normal, view())
                .is_empty()
        );
        assert!(selection.selected.is_empty());
    }
}
