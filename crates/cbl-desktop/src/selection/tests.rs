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
    let guides = selection.displayed_guides(&scene, false, EditMode::Normal, perspective_view());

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
            let distance =
                ((projected[0] - center[0]).powi(2) + (projected[1] - center[1]).powi(2)).sqrt();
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
    let guides = selection.displayed_guides(&scene, false, EditMode::Normal, perspective_view());

    assert_eq!(
        guides.len(),
        4,
        "投影失败的边仍要保留，交给覆盖层做近平面裁剪"
    );
}

#[test]
fn gizmo_modes_keep_the_silhouette_guides() {
    let mut selection = Selection::default();
    selection.click(Some(id(0)));
    let scene = scene(0, vec![cube(0)]);
    let normal = selection.displayed_guides(&scene, false, EditMode::Normal, view());

    for mode in [EditMode::Position, EditMode::Rotation, EditMode::Scale] {
        let guides = selection.displayed_guides(&scene, false, mode, view());
        assert_eq!(guides.len(), normal.len(), "{mode:?}");
        assert!(guides.iter().all(|segment| segment.width == OUTLINE_WIDTH));
    }
}

#[test]
fn a_group_node_stays_selected_without_producing_guide_segments() {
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
    assert!(guides.is_empty());
    assert_eq!(selection.selected(), Some(id(0)));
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
