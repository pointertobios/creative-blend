use super::*;
use crate::world::{
    MeshModel, Model, NormalSource, ReflectionSource, Surface, Transform,
    model::{GaussianChannel, Texture},
};
use cbl_path_tracer::{NORMAL_MODE_MAP, REFLECTION_MODE_DIFFUSE, REFLECTION_MODE_MAP};

#[test]
fn build_geometry_includes_world_transforms_and_materials() {
    let mut world = World::default();
    world
        .add_entity(
            None,
            Model::Mesh(MeshModel::unit_cube()),
            Transform {
                translation: [2.0, 3.0, 4.0],
                ..Transform::default()
            },
        )
        .unwrap();

    let geometry = world.build_geometry(true);

    assert_eq!(geometry.triangles.len(), 12);
    assert_eq!(geometry.materials.len(), 1, "同一表面的材质只生成一份");
    assert_eq!(geometry.materials[0].reflection[0], REFLECTION_MODE_DIFFUSE);
    assert_eq!(geometry.materials[0].reflectance, [0.85, 0.55, 0.35, 0.0]);
    assert!(
        geometry
            .triangles
            .iter()
            .all(|triangle| triangle.material[0] == 0)
    );
    assert_eq!(geometry.triangles[0].a[0], 2.5);
    assert_eq!(geometry.triangles[0].a[1], 2.5);
    assert_eq!(geometry.triangles[0].a[2], 3.5);
}

#[test]
fn geometry_indexes_every_triangle_with_a_ray_queryable_bvh() {
    let mut world = World::default();
    world
        .add_entity(
            None,
            Model::Mesh(MeshModel::unit_cube()),
            Transform::default(),
        )
        .unwrap();

    let geometry = world.geometry();
    let candidates = geometry
        .trace
        .bvh
        .ray_candidates(glam::Vec3::new(0.0, 0.0, -3.0), glam::Vec3::Z);

    assert!(!candidates.is_empty());
    assert!(
        candidates
            .iter()
            .all(|index| (*index as usize) < geometry.trace.triangles.len())
    );
}

fn solid_texture(width: u32, height: u32, rgba: [u8; 4]) -> Texture {
    let pixels = rgba
        .iter()
        .copied()
        .cycle()
        .take(width as usize * height as usize * 4)
        .collect();
    Texture {
        width,
        height,
        pixels,
    }
}

#[test]
fn surface_maps_upload_once_per_entity_and_reach_every_material() {
    let mut cube = MeshModel::unit_cube();
    cube.surface = Surface {
        normals: NormalSource::Map(solid_texture(2, 2, [128, 128, 255, 0])),
        reflections: ReflectionSource::Map {
            channels: Box::new([
                GaussianChannel {
                    texture: solid_texture(2, 2, [64, 0, 128, 255]),
                    reflectance: 0.2,
                },
                GaussianChannel {
                    texture: solid_texture(2, 2, [96, 32, 160, 0]),
                    reflectance: 0.4,
                },
                GaussianChannel {
                    texture: solid_texture(2, 2, [32, 64, 192, 0]),
                    reflectance: 0.6,
                },
            ]),
        },
    };
    let mut world = World::default();
    world
        .add_entity(None, Model::Mesh(cube), Transform::default())
        .unwrap();

    let geometry = world.build_geometry(true);

    assert_eq!(geometry.textures.infos.len(), 4);
    assert_eq!(geometry.textures.pixels.len(), 4 * 4);
    assert_eq!(geometry.textures.weights.len(), 4 * 4 * 2);
    assert_eq!(geometry.materials.len(), 1, "参数图材质每个实体只生成一份");
    for material in &geometry.materials {
        assert_eq!(material.normals, [NORMAL_MODE_MAP, 0, 0, 0]);
        assert_eq!(material.reflection, [REFLECTION_MODE_MAP, 1, 2, 3]);
        assert_eq!(material.reflectance, [0.2, 0.4, 0.6, 0.0]);
    }
}

#[test]
fn moving_one_entity_reuses_other_geometry_and_surface_data() {
    let mut world = World::default();
    let first = world
        .add_entity(
            None,
            Model::Mesh(MeshModel::unit_cube()),
            Transform::default(),
        )
        .unwrap();
    let second = world
        .add_entity(
            None,
            Model::Mesh(MeshModel::unit_cube()),
            Transform {
                translation: [5.0, 0.0, 0.0],
                ..Transform::default()
            },
        )
        .unwrap();

    let (materials, textures, first_positions) = {
        let geometry = world.geometry();
        (
            geometry.trace.materials.clone(),
            geometry.trace.textures.clone(),
            geometry
                .published
                .entities
                .iter()
                .find(|entity| entity.id == first)
                .unwrap()
                .positions
                .clone(),
        )
    };

    assert!(world.translate_entity(second, Vec3::X));
    let geometry = world.geometry();

    assert!(Arc::ptr_eq(&geometry.trace.materials, &materials));
    assert!(Arc::ptr_eq(&geometry.trace.textures, &textures));
    assert!(
        Arc::ptr_eq(
            &geometry
                .published
                .entities
                .iter()
                .find(|entity| entity.id == first)
                .unwrap()
                .positions,
            &first_positions
        ),
        "未移动的实体应复用上次的展开结果"
    );
}
