//! 世界几何：把实体树展开成世界空间三角形、包围盒层次与逐实体的网格缓存。

use std::{collections::HashMap, sync::Arc};

use cbl_path_tracer::{
    Aabb, NO_TEXTURE, NORMAL_MODE_FLAT, NORMAL_MODE_MAP, NORMAL_MODE_VERTEX_FLAT,
    NORMAL_MODE_VERTEX_SMOOTH, REFLECTION_MODE_DIFFUSE, REFLECTION_MODE_GAUSSIAN,
    REFLECTION_MODE_MAP, REFLECTION_MODE_SPECULAR, Sbvh, SceneTextures, TraceMaterial,
    TraceTriangle, gaussian_normalization,
};
use glam::{Mat4, Vec3};

use crate::{
    profile::profile_scope,
    world::{
        EntityId, EntityMesh, NormalInterpolation, NormalSource, Reflection, ReflectionSource,
        SceneNode, World,
    },
};

/// 世界空间三角形及其包围盒层次，按世界修订号缓存。
pub(super) struct WorldGeometry {
    pub(super) revision: Option<u64>,
    pub(super) structure_revision: u64,
    pub(super) trace: TraceGeometry,
    pub(super) published: PublishedScene,
}

impl Default for WorldGeometry {
    fn default() -> Self {
        Self {
            revision: None,
            structure_revision: 0,
            trace: TraceGeometry::default(),
            published: PublishedScene::default(),
        }
    }
}

/// 路径追踪使用的几何与材质。
#[derive(Default)]
pub(super) struct TraceGeometry {
    pub(super) triangles: Arc<[TraceTriangle]>,
    pub(super) materials: Arc<[TraceMaterial]>,
    pub(super) textures: Arc<SceneTextures>,
    pub(super) bvh: Arc<Sbvh>,
}

/// 发布给业务层的场景：逐实体的网格与带累积世界变换的实体树。
#[derive(Default)]
pub(super) struct PublishedScene {
    pub(super) entities: Arc<[EntityMesh]>,
    pub(super) nodes: Arc<[SceneNode]>,
}

/// 世界几何缓存：按修订号复用的整体结果，以及逐实体的展开结果。
#[derive(Default)]
pub(super) struct GeometryCache {
    pub(super) world: WorldGeometry,
    /// 逐实体的世界空间几何；模型创建后不可变，只有变换变化时才需要重算。
    entities: HashMap<EntityId, EntityGeometryCache>,
}

impl GeometryCache {
    /// 新实体会改变实体的先序与材质下标，按实体缓存的几何不能再沿用。
    pub(super) fn clear_entities(&mut self) {
        self.entities.clear();
    }
}

/// 单个实体的世界空间展开结果；变换未变时整块复用。
struct EntityGeometryCache {
    transform: Mat4,
    positions: Arc<[Vec3]>,
    indices: Arc<[u32]>,
    triangles: Vec<TraceTriangle>,
}

#[derive(Default)]
pub(super) struct WorldGeometryData {
    pub(super) triangles: Vec<TraceTriangle>,
    pub(super) materials: Vec<TraceMaterial>,
    pub(super) textures: SceneTextures,
    pub(super) entities: Vec<EntityMesh>,
}

impl World {
    /// 按先序把实体树展开成节点列表，子实体排在父实体之后。
    pub(super) fn scene_nodes(&self) -> Vec<SceneNode> {
        let mut nodes = Vec::with_capacity(self.tree.entities.len());
        let mut pending: Vec<(EntityId, u32, Mat4)> = Vec::new();
        let mut roots = Vec::new();
        let mut root = self.tree.first_root;
        while let Some(id) = root {
            roots.push(id);
            root = self.tree.entities[id.index()].next_sibling;
        }
        pending.extend(roots.into_iter().rev().map(|id| (id, 0, Mat4::IDENTITY)));
        while let Some((id, depth, parent_transform)) = pending.pop() {
            let entity = &self.tree.entities[id.index()];
            let world_transform = parent_transform * entity.transform.matrix();
            nodes.push(SceneNode {
                id,
                name: entity.name.clone(),
                depth,
                world_transform,
            });
            let mut child = entity.first_child;
            let mut children = Vec::new();
            while let Some(child_id) = child {
                children.push(child_id);
                child = self.tree.entities[child_id.index()].next_sibling;
            }
            pending.extend(
                children
                    .into_iter()
                    .rev()
                    .map(|child_id| (child_id, depth + 1, world_transform)),
            );
        }
        nodes
    }

    pub(super) fn mesh_instances(&self) -> Vec<(EntityId, Mat4)> {
        let mut pending = Vec::new();
        let mut root = self.tree.first_root;
        while let Some(id) = root {
            pending.push((id, Mat4::IDENTITY));
            root = self.tree.entities[id.index()].next_sibling;
        }

        let mut instances = Vec::new();
        while let Some((id, parent_transform)) = pending.pop() {
            let entity = &self.tree.entities[id.index()];
            let world_transform = parent_transform * entity.transform.matrix();
            if entity.model.as_mesh().is_some() {
                instances.push((id, world_transform));
            }

            let mut child = entity.first_child;
            let mut children = Vec::new();
            while let Some(child_id) = child {
                children.push(child_id);
                child = self.tree.entities[child_id.index()].next_sibling;
            }
            pending.extend(
                children
                    .into_iter()
                    .rev()
                    .map(|child_id| (child_id, world_transform)),
            );
        }
        instances
    }

    /// 网格实体数量；用于判断逐实体几何缓存是否完整。
    fn mesh_entity_count(&self) -> usize {
        self.tree
            .entities
            .iter()
            .filter(|entity| entity.model.as_mesh().is_some())
            .count()
    }

    /// 把网格实体展开成世界空间三角形、逐实体材质与全局贴图缓冲。
    ///
    /// `full` 为 `false` 时只重算变换变化过的实体，并沿用调用方缓存里的材质与贴图；
    /// 此时返回的 `materials`/`textures` 为空。
    pub(super) fn build_geometry(&mut self, full: bool) -> WorldGeometryData {
        let instances = profile_scope!("world.mesh_instances", { self.mesh_instances() });
        let mut data = WorldGeometryData::default();
        if full {
            self.geometry_cache.clear_entities();
        }
        for (id, transform) in instances {
            let entity = &self.tree.entities[id.index()];
            let Some(mesh) = entity.model.as_mesh() else {
                continue;
            };

            if !full
                && let Some(cache) = self.geometry_cache.entities.get(&id)
                && cache.transform == transform
            {
                data.triangles.extend_from_slice(&cache.triangles);
                data.entities.push(EntityMesh {
                    id,
                    positions: cache.positions.clone(),
                    indices: cache.indices.clone(),
                });
                continue;
            }

            let normal_matrix = glam::Mat3::from_mat4(transform.inverse().transpose());
            let world_positions: Arc<[Vec3]> = mesh
                .vertices
                .iter()
                .map(|vertex| transform.transform_point3(Vec3::from_array(vertex.position)))
                .collect();

            // 完整重建才生成材质与贴图；否则沿用上次的三角形材质下标。
            let material_indices: Vec<u32> = if full {
                let (normal_mode, normal_texture) = match &mesh.surface.normals {
                    NormalSource::Flat => (NORMAL_MODE_FLAT, NO_TEXTURE),
                    NormalSource::Vertex { interpolation } => (
                        match interpolation {
                            NormalInterpolation::Smooth => NORMAL_MODE_VERTEX_SMOOTH,
                            NormalInterpolation::Flat => NORMAL_MODE_VERTEX_FLAT,
                        },
                        NO_TEXTURE,
                    ),
                    NormalSource::Map(texture) => (
                        NORMAL_MODE_MAP,
                        data.textures.push_normal_map(
                            texture.width,
                            texture.height,
                            &texture.pixels,
                        ),
                    ),
                };
                let reflection_map = match &mesh.surface.reflections {
                    ReflectionSource::Map { channels } => {
                        Some(channels.each_ref().map(|channel| {
                            data.textures.push_reflection_map(
                                channel.texture.width,
                                channel.texture.height,
                                &channel.texture.pixels,
                            )
                        }))
                    }
                    _ => None,
                };
                entity_material_indices(
                    &mut data.materials,
                    &mesh.surface.reflections,
                    reflection_map,
                    normal_mode,
                    normal_texture,
                    mesh.indices.len() / 3,
                )
            } else {
                self.geometry_cache
                    .entities
                    .get(&id)
                    .expect("非完整重建时每个网格实体都必须有几何缓存")
                    .triangles
                    .iter()
                    .map(|triangle| triangle.material[0])
                    .collect()
            };

            let triangles: Vec<TraceTriangle> = mesh
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .enumerate()
                .map(|(triangle_index, indices)| {
                    let normal = |index: u32| {
                        (normal_matrix
                            * glam::Vec3::from_array(mesh.vertices[index as usize].normal))
                        .normalize_or_zero()
                    };
                    let uv = |index: u32| glam::Vec2::from_array(mesh.vertices[index as usize].uv);
                    TraceTriangle::new(
                        [0, 1, 2].map(|corner| world_positions[indices[corner] as usize]),
                        [normal(indices[0]), normal(indices[1]), normal(indices[2])],
                        [uv(indices[0]), uv(indices[1]), uv(indices[2])],
                        material_indices[triangle_index],
                    )
                })
                .collect();
            let indices: Arc<[u32]> = Arc::from(mesh.indices.clone());

            data.triangles.extend_from_slice(&triangles);
            self.geometry_cache.entities.insert(
                id,
                EntityGeometryCache {
                    transform,
                    positions: world_positions.clone(),
                    indices: indices.clone(),
                    triangles,
                },
            );
            data.entities.push(EntityMesh {
                id,
                positions: world_positions,
                indices,
            });
        }
        data
    }

    /// 返回与世界修订号匹配的几何；修订号未变时复用上次结果。
    ///
    /// 只有变换变化时保留逐实体展开结果、材质与贴图，只重算移动过的实体与 BVH。
    pub(super) fn geometry(&mut self) -> &WorldGeometry {
        if self.geometry_cache.world.revision != Some(self.revision) {
            let full = self.geometry_cache.world.revision.is_none()
                || self.geometry_cache.world.structure_revision != self.tree.structure_revision
                || self.geometry_cache.entities.len() < self.mesh_entity_count();
            let data = profile_scope!("world.build_geometry", { self.build_geometry(full) });
            let bvh = profile_scope!("world.build_bvh", {
                Sbvh::build(data.triangles.iter().map(triangle_bounds))
            });
            let (materials, textures) = if full {
                (Arc::from(data.materials), Arc::new(data.textures))
            } else {
                (
                    self.geometry_cache.world.trace.materials.clone(),
                    self.geometry_cache.world.trace.textures.clone(),
                )
            };
            self.geometry_cache.world = WorldGeometry {
                revision: Some(self.revision),
                structure_revision: self.tree.structure_revision,
                trace: TraceGeometry {
                    triangles: Arc::from(data.triangles),
                    materials,
                    textures,
                    bvh: Arc::new(bvh),
                },
                published: PublishedScene {
                    entities: Arc::from(data.entities),
                    nodes: Arc::from(self.scene_nodes()),
                },
            };
        }
        &self.geometry_cache.world
    }
}

/// 为一个反射来源生成材质，并返回每个三角形引用的材质下标。
///
/// 材质按表面（同一反射来源）共享，不再为每个三角形各存一份。`Groups` 里缺失或越界的
/// id 引用一个全黑的兜底材质。
fn entity_material_indices(
    materials: &mut Vec<TraceMaterial>,
    reflections: &ReflectionSource,
    reflection_map: Option<[u32; 3]>,
    normal_mode: u32,
    normal_texture: u32,
    triangle_count: usize,
) -> Vec<u32> {
    match reflections {
        ReflectionSource::Uniform(reflection) => {
            let index = u32::try_from(materials.len()).expect("材质数量超过 u32::MAX");
            materials.push(trace_material(reflection, normal_mode, normal_texture));
            vec![index; triangle_count]
        }
        ReflectionSource::Map { channels } => {
            let texture = reflection_map.expect("参数图在实体展开时已上传");
            let reflectance = channels
                .each_ref()
                .map(|channel| channel.reflectance.clamp(0.0, 1.0));
            let index = u32::try_from(materials.len()).expect("材质数量超过 u32::MAX");
            materials.push(TraceMaterial {
                normals: [normal_mode, normal_texture, 0, 0],
                reflection: [REFLECTION_MODE_MAP, texture[0], texture[1], texture[2]],
                reflectance: [reflectance[0], reflectance[1], reflectance[2], 0.0],
                gaussian: [0.0; 4],
                weight_scale: [0.0; 4],
            });
            vec![index; triangle_count]
        }
        ReflectionSource::Groups {
            functions,
            triangle_ids,
        } => {
            let base = u32::try_from(materials.len()).expect("材质数量超过 u32::MAX");
            materials.extend(
                functions
                    .iter()
                    .map(|reflection| trace_material(reflection, normal_mode, normal_texture)),
            );
            let black = u32::try_from(materials.len()).expect("材质数量超过 u32::MAX");
            materials.push(TraceMaterial {
                normals: [normal_mode, normal_texture, 0, 0],
                reflection: [REFLECTION_MODE_DIFFUSE, NO_TEXTURE, 0, 0],
                reflectance: [0.0; 4],
                gaussian: [0.0; 4],
                weight_scale: [0.0; 4],
            });
            (0..triangle_count)
                .map(|triangle| {
                    triangle_ids
                        .get(triangle)
                        .copied()
                        .filter(|id| (*id as usize) < functions.len())
                        .map_or(black, |id| base + id)
                })
                .collect()
        }
    }
}

fn trace_material(reflection: &Reflection, normal_mode: u32, normal_texture: u32) -> TraceMaterial {
    let normals = [normal_mode, normal_texture, 0, 0];
    let reflectance = |values: &[f32; 3]| {
        [
            values[0].clamp(0.0, 1.0),
            values[1].clamp(0.0, 1.0),
            values[2].clamp(0.0, 1.0),
            0.0,
        ]
    };
    match reflection {
        Reflection::Diffuse {
            reflectance: values,
        } => TraceMaterial {
            normals,
            reflection: [REFLECTION_MODE_DIFFUSE, NO_TEXTURE, 0, 0],
            reflectance: reflectance(values),
            gaussian: [0.0; 4],
            weight_scale: [0.0; 4],
        },
        Reflection::Specular {
            reflectance: values,
        } => TraceMaterial {
            normals,
            reflection: [REFLECTION_MODE_SPECULAR, NO_TEXTURE, 0, 0],
            reflectance: reflectance(values),
            gaussian: [0.0; 4],
            weight_scale: [0.0; 4],
        },
        Reflection::Gaussian {
            sigma,
            reflectance: values,
        } => {
            let sigma_theta = sigma[0].max(1.0e-3);
            let sigma_phi = sigma[1].max(1.0e-3);
            let (factor, norm) = gaussian_normalization(sigma_theta, sigma_phi);
            TraceMaterial {
                normals,
                reflection: [REFLECTION_MODE_GAUSSIAN, NO_TEXTURE, 0, 0],
                reflectance: reflectance(values),
                gaussian: [sigma_theta, sigma_phi, 0.0, 0.0],
                weight_scale: [factor, norm, 0.0, 0.0],
            }
        }
    }
}

fn triangle_bounds(triangle: &TraceTriangle) -> Aabb {
    Aabb::from_points(triangle.vertices())
}

#[cfg(test)]
mod tests;
