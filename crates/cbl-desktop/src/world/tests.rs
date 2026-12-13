use super::*;

#[test]
fn entity_ids_index_the_forest_and_children_inherit_parent_transform() {
    let mut world = World::default();
    let root = world
        .add_entity(
            None,
            Model::Mesh(MeshModel::unit_cube()),
            Transform {
                translation: [2.0, 0.0, 0.0],
                ..Transform::default()
            },
        )
        .unwrap();
    let child = world
        .add_entity(
            Some(root),
            Model::Mesh(MeshModel::unit_cube()),
            Transform {
                translation: [0.0, 3.0, 0.0],
                ..Transform::default()
            },
        )
        .unwrap();
    let other_root = world
        .add_entity(
            None,
            Model::Mesh(MeshModel::unit_cube()),
            Transform::default(),
        )
        .unwrap();

    assert_eq!(root.index(), 0);
    assert_eq!(child.index(), 1);
    assert_eq!(other_root.index(), 2);
    assert_eq!(world.tree.entities[root.index()].first_child, Some(child));
    assert_eq!(
        world.tree.entities[root.index()].next_sibling,
        Some(other_root)
    );

    let instances = world.mesh_instances();
    assert_eq!(instances.len(), 3);
    let child_transform = instances
        .iter()
        .find(|(id, _)| *id == child)
        .map(|(_, transform)| transform.transform_point3(glam::Vec3::ZERO))
        .unwrap();
    assert_eq!(child_transform, glam::Vec3::new(2.0, 3.0, 0.0));

    let nodes = world.scene_nodes();
    assert_eq!(
        nodes[1].world_transform.transform_point3(glam::Vec3::ZERO),
        glam::Vec3::new(2.0, 3.0, 0.0),
        "场景节点携带累积后的世界变换，供编辑器把手定位"
    );
}

#[test]
fn serialized_world_preserves_entity_indices_and_hierarchy() {
    let mut world = World::default();
    let root = world
        .add_entity(
            None,
            Model::Mesh(MeshModel::unit_cube()),
            Transform::default(),
        )
        .unwrap();
    world
        .add_entity(
            Some(root),
            Model::Mesh(MeshModel::unit_cube()),
            Transform {
                translation: [0.0, 1.0, 0.0],
                ..Transform::default()
            },
        )
        .unwrap();

    let serialized = serde_json::to_string(&world).unwrap();
    let restored: World = serde_json::from_str(&serialized).unwrap();
    let instances = restored.mesh_instances();

    assert_eq!(restored.tree.entities.len(), 2);
    assert_eq!(instances[1].0.index(), 1);
    assert_eq!(
        instances[1].1.transform_point3(glam::Vec3::ZERO),
        glam::Vec3::Y
    );
}

#[test]
fn creating_an_entity_with_an_unknown_parent_does_not_mutate_world() {
    let mut world = World::default();
    let invalid_parent = EntityId::from_index(7);

    assert_eq!(
        world.add_entity(
            Some(invalid_parent),
            Model::Mesh(MeshModel::unit_cube()),
            Transform::default()
        ),
        Err(invalid_parent)
    );
    assert!(world.tree.entities.is_empty());
}
