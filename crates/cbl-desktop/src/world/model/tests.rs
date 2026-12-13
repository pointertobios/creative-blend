use super::*;

#[test]
fn unit_cube_mesh_has_outward_triangles() {
    let cube = MeshModel::unit_cube();
    assert_eq!(cube.vertices.len(), 24);
    assert_eq!(cube.indices.len(), 36);

    for triangle in cube.indices.chunks(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
            .map(|index| Vec3::from(cube.vertices[index as usize].position));
        let geometric_normal = (b - a).cross(c - a);
        let centroid = (a + b + c) / 3.0;
        assert!(geometric_normal.dot(centroid) > 0.0);
    }
}

#[test]
fn uv_sphere_has_outward_triangles_and_radial_normals() {
    let sphere = MeshModel::uv_sphere(24, 16);
    assert_eq!(sphere.vertices.len(), 25 * 17);
    assert_eq!(sphere.indices.len(), (24 * 16 * 2 - 16 * 2) * 3);

    for vertex in &sphere.vertices {
        let position = Vec3::from(vertex.position);
        let normal = Vec3::from(vertex.normal);
        assert!((position.length() - SPHERE_RADIUS).abs() < 1e-6);
        assert!((normal - position.normalize()).length() < 1e-6);
    }

    for triangle in sphere.indices.chunks(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
            .map(|index| Vec3::from(sphere.vertices[index as usize].position));
        let geometric_normal = (b - a).cross(c - a);
        let centroid = (a + b + c) / 3.0;
        assert!(geometric_normal.dot(centroid) > 0.0);
    }
}

#[test]
fn unit_cube_uvs_cover_each_face() {
    let cube = MeshModel::unit_cube();
    for face in cube.vertices.chunks(4) {
        let uvs: Vec<_> = face.iter().map(|vertex| vertex.uv).collect();
        assert!(uvs.contains(&[0.0, 0.0]));
        assert!(uvs.contains(&[1.0, 0.0]));
        assert!(uvs.contains(&[1.0, 1.0]));
        assert!(uvs.contains(&[0.0, 1.0]));
    }
}

#[test]
fn transform_defaults_to_identity() {
    let point = Transform::default().matrix() * glam::Vec4::new(1.0, 2.0, 3.0, 1.0);
    assert_eq!(point, glam::Vec4::new(1.0, 2.0, 3.0, 1.0));
}
