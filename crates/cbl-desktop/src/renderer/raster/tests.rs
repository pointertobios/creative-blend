use super::*;
use crate::renderer::validate_wgsl;

#[test]
fn raster_shader_is_valid() {
    validate_wgsl(include_str!("../raster.wgsl"));
}

#[test]
fn every_mesh_is_indexed_with_finite_unit_normals() {
    for kind in MeshKind::ALL {
        let mesh = mesh_data(kind);
        assert!(!mesh.vertices.is_empty(), "{kind:?}");
        assert_eq!(mesh.indices.len() % 3, 0, "{kind:?}");
        assert!(
            mesh.indices
                .iter()
                .all(|index| (*index as usize) < mesh.vertices.len()),
            "{kind:?}"
        );
        for vertex in &mesh.vertices {
            assert!(
                vertex.position.iter().all(|value| value.is_finite()),
                "{kind:?}"
            );
            let length = (vertex.normal[0] * vertex.normal[0]
                + vertex.normal[1] * vertex.normal[1]
                + vertex.normal[2] * vertex.normal[2])
                .sqrt();
            assert!(
                (length - 1.0).abs() < 1e-4,
                "{kind:?} normal length {length}"
            );
        }
    }
}

#[test]
fn instances_are_grouped_by_mesh_with_stable_ranges() {
    let primitives = [
        RasterPrimitive {
            mesh: MeshKind::Ring,
            model: Mat4::IDENTITY,
            color: [1.0, 0.0, 0.0],
            highlight: 0.0,
        },
        RasterPrimitive {
            mesh: MeshKind::Sphere,
            model: Mat4::IDENTITY,
            color: [0.0, 1.0, 0.0],
            highlight: 1.0,
        },
        RasterPrimitive {
            mesh: MeshKind::Ring,
            model: Mat4::IDENTITY,
            color: [0.0, 0.0, 1.0],
            highlight: 0.0,
        },
    ];
    let (instances, groups) = build_instances(&primitives);
    assert_eq!(instances.len(), 3);
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].kind, MeshKind::Sphere);
    assert_eq!((groups[0].start, groups[0].count), (0, 1));
    assert_eq!(groups[1].kind, MeshKind::Ring);
    assert_eq!((groups[1].start, groups[1].count), (1, 2));
    assert_eq!(instances[0].color[3], 1.0);
}

#[test]
fn ring_mesh_is_a_flat_annulus() {
    let mesh = mesh_data(MeshKind::Ring);
    assert!(mesh.vertices.iter().all(|vertex| vertex.position[2] == 0.0));
    let radii: Vec<f32> = mesh
        .vertices
        .iter()
        .map(|vertex| vertex.position[0].hypot(vertex.position[1]))
        .collect();
    let outer = radii.iter().copied().fold(0.0_f32, f32::max);
    let inner = radii.iter().copied().fold(f32::INFINITY, f32::min);
    assert!((outer - 1.0).abs() < 1e-5);
    assert!((inner - RING_INNER_RATIO).abs() < 1e-5);
}
