use super::*;

fn bounds(min: [f32; 3], max: [f32; 3]) -> Aabb {
    Aabb {
        min: Vec3::from_array(min),
        max: Vec3::from_array(max),
    }
}

fn collect_references(bvh: &Sbvh, node_index: u32, references: &mut Vec<u32>) {
    let node = bvh.nodes[node_index as usize];
    match node.kind {
        NodeKind::Leaf {
            first_reference,
            reference_count,
        } => {
            let start = first_reference as usize;
            references.extend_from_slice(&bvh.references[start..start + reference_count as usize]);
        }
        NodeKind::Inner { left, right } => {
            collect_references(bvh, left, references);
            collect_references(bvh, right, references);
        }
    }
}

fn assert_contains(outer: Aabb, inner: Aabb, message: &str) {
    assert!(
        outer.min.x <= inner.min.x
            && outer.min.y <= inner.min.y
            && outer.min.z <= inner.min.z
            && outer.max.x >= inner.max.x
            && outer.max.y >= inner.max.y
            && outer.max.z >= inner.max.z,
        "{message}: {outer:?} 未包含 {inner:?}"
    );
}

fn verify_hierarchy(bvh: &Sbvh, node_index: u32) {
    let node = bvh.nodes[node_index as usize];
    match node.kind {
        NodeKind::Leaf {
            reference_count, ..
        } => {
            assert!(reference_count > 0, "非空树的叶节点必须引用图元");
        }
        NodeKind::Inner { left, right } => {
            assert_contains(node.bounds, bvh.nodes[left as usize].bounds, "左子节点边界");
            assert_contains(
                node.bounds,
                bvh.nodes[right as usize].bounds,
                "右子节点边界",
            );
            verify_hierarchy(bvh, left);
            verify_hierarchy(bvh, right);
        }
    }
}

#[test]
fn hierarchy_bounds_contain_their_children() {
    let primitives = [
        bounds([-1.0, -1.0, -1.0], [0.0, 0.0, 0.0]),
        bounds([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        bounds([-2.0, 0.0, 0.0], [-1.5, 0.5, 0.5]),
        bounds([2.0, 0.0, 0.0], [2.5, 0.5, 0.5]),
        bounds([-3.0, -3.0, -3.0], [3.0, 3.0, 3.0]),
        bounds([4.0, 4.0, 4.0], [5.0, 5.0, 5.0]),
    ];
    let bvh = Sbvh::build(primitives.iter().copied());

    verify_hierarchy(&bvh, 0);
}

fn depth(bvh: &Sbvh, node_index: u32) -> usize {
    match bvh.nodes[node_index as usize].kind {
        NodeKind::Leaf { .. } => 1,
        NodeKind::Inner { left, right } => 1 + depth(bvh, left).max(depth(bvh, right)),
    }
}

#[test]
fn every_primitive_is_indexed_and_duplicates_are_possible() {
    let primitives: Vec<Aabb> = (0..64)
        .map(|index| {
            let extent = if index % 2 == 0 { 0.1 } else { 2.0 };
            bounds([-extent, -extent, -extent], [extent, extent, extent])
        })
        .collect();
    let bvh = Sbvh::build(primitives.iter().copied());

    let mut seen = vec![false; primitives.len()];
    for reference in &bvh.references {
        seen[*reference as usize] = true;
    }
    assert!(seen.into_iter().all(|seen| seen));
    assert!(
        bvh.references.len() > primitives.len(),
        "空间切分应复制跨越切分平面的图元"
    );
    assert!(
        depth(&bvh, 0) <= MAX_DEPTH,
        "树深度必须限制在 GPU 遍历栈容量内"
    );
}

#[test]
fn spatial_partition_places_straddling_primitives_on_both_sides() {
    let reference = |primitive, minimum: [f32; 3], maximum: [f32; 3]| BuildPrimitive {
        primitive,
        bounds: bounds(minimum, maximum),
        centroid: bounds(minimum, maximum).centroid(),
    };
    let left = reference(0, [-2.0, 0.0, 0.0], [-1.0, 1.0, 1.0]);
    let straddling = reference(1, [-2.0, 0.0, 0.0], [2.0, 1.0, 1.0]);
    let right = reference(2, [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]);

    let (left_side, right_side) = partition_spatial(vec![left, straddling, right], 0, 0.0);

    let left_ids: Vec<u32> = left_side
        .iter()
        .map(|reference| reference.primitive)
        .collect();
    let right_ids: Vec<u32> = right_side
        .iter()
        .map(|reference| reference.primitive)
        .collect();
    assert_eq!(left_ids, [0, 1]);
    assert_eq!(right_ids, [1, 2]);
    let left_straddler = left_side
        .iter()
        .find(|reference| reference.primitive == 1)
        .expect("左侧应包含跨越图元");
    let right_straddler = right_side
        .iter()
        .find(|reference| reference.primitive == 1)
        .expect("右侧应包含跨越图元");
    assert_eq!(left_straddler.bounds.max.x, 0.0);
    assert_eq!(right_straddler.bounds.min.x, 0.0);
}

#[test]
fn ray_candidates_follow_the_ray_and_prune_other_leaves() {
    let primitives = [
        bounds([-2.0, -1.0, -1.0], [-1.0, 1.0, 1.0]),
        bounds([-2.0, 5.0, 5.0], [-1.0, 6.0, 6.0]),
        bounds([10.0, -1.0, -1.0], [11.0, 1.0, 1.0]),
    ];
    let bvh = Sbvh::build(primitives.iter().copied());

    let candidates = bvh.ray_candidates(Vec3::new(-5.0, 0.0, 0.0), Vec3::X);

    assert!(candidates.contains(&0));
    assert!(candidates.contains(&2));
    assert!(!candidates.contains(&1));
}

#[test]
fn ray_candidates_never_miss_a_primitive_the_ray_intersects() {
    let primitives: Vec<Aabb> = (0..64)
        .map(|index| {
            let extent = if index % 2 == 0 { 0.1 } else { 2.0 };
            bounds([-extent, -extent, -extent], [extent, extent, extent])
        })
        .collect();
    let bvh = Sbvh::build(primitives.iter().copied());
    let origin = Vec3::new(-5.0, 1.5, 0.0);
    let direction = Vec3::X;

    let candidates = bvh.ray_candidates(origin, direction);

    for (index, primitive) in primitives.iter().enumerate() {
        if primitive.ray_interval(origin, direction).is_some() {
            assert!(
                candidates.contains(&(index as u32)),
                "射线确实经过图元 {index}，但遍历没有返回它"
            );
        }
    }
}

#[test]
fn empty_input_builds_a_single_empty_leaf() {
    let bvh = Sbvh::build(std::iter::empty());

    assert_eq!(bvh.nodes().len(), 1);
    assert!(matches!(
        bvh.nodes()[0].kind,
        NodeKind::Leaf {
            reference_count: 0,
            ..
        }
    ));
    assert!(bvh.references().is_empty());
}

#[test]
fn invalid_bounds_are_skipped_without_shifting_indices() {
    let primitives = [
        bounds([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        bounds([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]),
    ];

    let bvh = Sbvh::build(primitives.iter().copied());

    assert_eq!(bvh.references(), [0]);
}

#[test]
fn ray_interval_rejects_rays_parallel_to_and_outside_a_slab() {
    let box_bounds = bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);

    assert!(box_bounds.ray_interval(Vec3::ZERO, Vec3::X).is_some());
    assert!(
        box_bounds
            .ray_interval(Vec3::new(0.0, 2.0, 0.0), Vec3::X)
            .is_none()
    );
    assert!(
        box_bounds
            .ray_interval(Vec3::new(2.0, 0.0, 0.0), Vec3::NEG_X)
            .is_some()
    );
}

#[test]
fn ray_candidates_do_not_duplicate_the_root_leaf_for_an_empty_tree() {
    let bvh = Sbvh::build(std::iter::empty());
    assert!(bvh.ray_candidates(Vec3::ZERO, Vec3::X).is_empty());
}

#[test]
fn collect_references_visits_every_leaf_once() {
    let primitives: Vec<Aabb> = (0..32)
        .map(|index| {
            let x = index as f32;
            bounds([x, 0.0, 0.0], [x + 0.5, 1.0, 1.0])
        })
        .collect();
    let bvh = Sbvh::build(primitives.iter().copied());

    let mut references = Vec::new();
    collect_references(&bvh, 0, &mut references);

    assert_eq!(references.len(), bvh.references.len());
}
