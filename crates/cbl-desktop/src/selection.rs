//! 实体选中与引导线生成：选中集合、拾取和按实体缓存的引导线都属于业务逻辑，
//! 世界任务只接收最终的线段列表。

use std::{
    collections::{BTreeSet, HashMap, HashSet, VecDeque},
    sync::Arc,
};

use glam::Vec3;

use crate::{
    renderer::overlay::GuideSegment,
    world::{EntityId, SceneSnapshot},
};

/// 引导线的线性空间颜色。
const GUIDE_COLOR: [f32; 3] = [1.0, 0.8, 0.25];
/// 引导线的物理像素线宽。
const GUIDE_WIDTH: f32 = 2.0;
/// 默认缓存多少个实体的引导线。
const DEFAULT_GUIDE_CACHE_CAPACITY: usize = 32;

/// 选中实体集合与按实体缓存的引导线。
///
/// 场景快照变化时缓存的线段已经过期，会整体丢弃。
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

    /// 当前要显示的引导线；`playing` 为 true（Play 模式）时不显示任何线段。
    ///
    /// 同一个实体第一次访问时生成并缓存线段，之后命中缓存。
    pub fn displayed_guides(&mut self, scene: &SceneSnapshot, playing: bool) -> Vec<GuideSegment> {
        self.selected.retain(|id| scene.contains(*id));
        if playing {
            return Vec::new();
        }
        let selected: Vec<EntityId> = self.selected.iter().copied().collect();
        let mut guides = Vec::new();
        for id in selected {
            let segments = match self.cache.get(id) {
                Some(segments) => segments,
                None => {
                    let Some(entity) = scene.entity(id) else {
                        continue;
                    };
                    let segments: Arc<[GuideSegment]> =
                        wireframe(&entity.positions, &entity.indices).into();
                    self.cache.insert(id, segments.clone());
                    segments
                }
            };
            guides.extend_from_slice(&segments);
        }
        guides
    }
}

/// 按实体 id 缓存引导线，容量满时淘汰最久未用的实体。
struct GuideCache {
    capacity: usize,
    entries: HashMap<EntityId, Arc<[GuideSegment]>>,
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

    fn get(&mut self, id: EntityId) -> Option<Arc<[GuideSegment]>> {
        let segments = self.entries.get(&id)?.clone();
        self.touch(id);
        Some(segments)
    }

    fn insert(&mut self, id: EntityId, segments: Arc<[GuideSegment]>) {
        self.entries.insert(id, segments);
        self.touch(id);
        while self.entries.len() > self.capacity {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
    }

    fn touch(&mut self, id: EntityId) {
        if let Some(position) = self.order.iter().position(|entry| *entry == id) {
            self.order.remove(position);
        }
        self.order.push_back(id);
    }
}

/// 按三角索引的连通性遍历一次，每条由两个顶点索引组成的边只输出一次线段。
fn wireframe(positions: &[Vec3], indices: &[u32]) -> Vec<GuideSegment> {
    let mut seen = HashSet::new();
    let mut segments = Vec::with_capacity(indices.len());
    for triangle in indices.as_chunks::<3>().0 {
        for [start, end] in [[0, 1], [1, 2], [2, 0]] {
            let (start, end) = (triangle[start], triangle[end]);
            let edge = if start <= end {
                (start, end)
            } else {
                (end, start)
            };
            if seen.insert(edge) {
                segments.push(GuideSegment {
                    start: positions[start as usize],
                    end: positions[end as usize],
                    color: GUIDE_COLOR,
                    width: GUIDE_WIDTH,
                });
            }
        }
    }
    segments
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

    fn id(index: u32) -> EntityId {
        EntityId::from_index(index)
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

    fn scene(revision: u64, entities: Vec<EntityMesh>) -> SceneSnapshot {
        let nodes = entities
            .iter()
            .enumerate()
            .map(|(index, entity)| SceneNode {
                id: entity.id,
                name: format!("Entity {index}"),
                depth: 0,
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
    fn selection_generates_each_connected_edge_once() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, vec![cube(0)]);
        let guides = selection.displayed_guides(&scene, false);
        assert_eq!(
            guides.len(),
            30,
            "六个面各自生成四条边与一条对角线，共用索引的边只出现一次"
        );

        let cached = selection.cache.entries[&id(0)].clone();
        assert_eq!(
            selection.displayed_guides(&scene, false),
            guides,
            "再次访问命中缓存"
        );
        assert!(Arc::ptr_eq(&selection.cache.entries[&id(0)], &cached));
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
            selection.displayed_guides(&scene, false);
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
        selection.displayed_guides(&first, false);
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

        assert!(selection.displayed_guides(&scene, true).is_empty());
        assert!(selection.cache.entries.is_empty());
        assert!(!selection.displayed_guides(&scene, false).is_empty());
    }

    #[test]
    fn missing_entities_are_dropped_from_the_selection() {
        let mut selection = Selection::default();
        selection.click(Some(id(0)));
        let scene = scene(0, Vec::new());

        assert!(selection.displayed_guides(&scene, false).is_empty());
        assert!(selection.selected.is_empty());
    }
}
