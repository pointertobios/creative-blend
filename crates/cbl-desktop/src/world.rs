//! 世界的实体树与语义命令。
//!
//! 实体按 id 存在数组里，根与兄弟关系用下标链接，先序遍历即场景树的显示顺序。几何展开与
//! 发布快照在 [`geometry`] 子模块；命令翻译、相机推进与后台主循环在 [`task`] 子模块。

mod geometry;
mod model;
mod task;

#[cfg(test)]
mod tests;

use std::sync::{Arc, RwLock};

use cbl_path_tracer::{GuideSegment, SunLight};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::camera::Camera;

pub(crate) use model::{
    MeshModel, Model, NormalInterpolation, NormalSource, Reflection, ReflectionSource, Surface,
    Transform,
};

pub(crate) use task::{WorldTaskSetup, spawn_world_task};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
pub(crate) struct EntityId(u32);

impl EntityId {
    #[cfg(test)]
    pub(crate) fn from_index(index: u32) -> Self {
        Self(index)
    }

    pub(crate) fn index(self) -> usize {
        self.0 as usize
    }
}

/// 一个实体的世界空间顶点位置与三角索引，业务层用它做拾取与按连通性生成引导线。
pub(crate) struct EntityMesh {
    pub id: EntityId,
    pub positions: Arc<[Vec3]>,
    pub indices: Arc<[u32]>,
}

/// 场景里的一个实体节点，按树的先序排列；`depth` 是相对根实体的缩进层级。
pub(crate) struct SceneNode {
    pub id: EntityId,
    pub name: String,
    pub depth: u32,
    /// 实体本地变换累积到世界空间的矩阵。
    pub world_transform: Mat4,
}

/// 世界发布给业务层的场景快照：修订号、逐实体的世界空间网格，以及带累积世界变换的实体树。
#[derive(Default)]
pub(crate) struct SceneSnapshot {
    pub revision: u64,
    pub entities: Arc<[EntityMesh]>,
    pub nodes: Arc<[SceneNode]>,
}

impl SceneSnapshot {
    /// 实体在本快照中的网格。
    pub fn entity(&self, id: EntityId) -> Option<&EntityMesh> {
        self.entities.iter().find(|entity| entity.id == id)
    }

    /// 实体是否存在于快照的实体树中。
    pub fn contains(&self, id: EntityId) -> bool {
        self.nodes.iter().any(|node| node.id == id)
    }

    /// 快照中的实体树节点。
    pub fn node(&self, id: EntityId) -> Option<&SceneNode> {
        self.nodes.iter().find(|node| node.id == id)
    }
}

/// 世界任务与业务层共享的最新场景快照。
pub(crate) type SharedScene = Arc<RwLock<Arc<SceneSnapshot>>>;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct Entity {
    pub name: String,
    pub model: Model,
    pub transform: Transform,
    first_child: Option<EntityId>,
    next_sibling: Option<EntityId>,
}

/// 实体森林：实体数组、第一棵根实体与结构修订号。
#[derive(Default, Deserialize, Serialize)]
struct EntityTree {
    entities: Vec<Entity>,
    first_root: Option<EntityId>,
    /// 只在实体集合或模型变化时递增；变换编辑不改变它，派生几何因此可以按实体复用。
    structure_revision: u64,
}

#[derive(Default, Deserialize, Serialize)]
struct World {
    tree: EntityTree,
    light: SunLight,
    revision: u64,
    /// 覆盖层线段：世界空间数据，不参与几何构建，也不影响世界修订号。
    #[serde(skip)]
    guides: Arc<[GuideSegment]>,
    #[serde(skip)]
    geometry_cache: geometry::GeometryCache,
}

impl World {
    #[cfg(test)]
    fn add_entity(
        &mut self,
        parent: Option<EntityId>,
        model: Model,
        transform: Transform,
    ) -> Result<EntityId, EntityId> {
        self.add_named_entity(parent, "Entity", model, transform)
    }

    /// 在 `parent`（`None` 为根）的最后追加一个实体；父实体不存在时返回该 id 且不修改世界。
    fn add_named_entity(
        &mut self,
        parent: Option<EntityId>,
        name: impl Into<String>,
        model: Model,
        transform: Transform,
    ) -> Result<EntityId, EntityId> {
        if let Some(parent) = parent
            && parent.index() >= self.tree.entities.len()
        {
            return Err(parent);
        }

        let id = EntityId(
            u32::try_from(self.tree.entities.len())
                .expect("world contains more than u32::MAX entities"),
        );
        self.tree.entities.push(Entity {
            name: name.into(),
            model,
            transform,
            first_child: None,
            next_sibling: None,
        });
        self.revision = self.revision.wrapping_add(1);
        self.tree.structure_revision = self.tree.structure_revision.wrapping_add(1);
        // 新实体会改变实体的先序与材质下标，按实体缓存的几何不能再沿用。
        self.geometry_cache.clear_entities();

        let first = if let Some(parent) = parent {
            self.tree.entities[parent.index()].first_child
        } else {
            self.tree.first_root
        };
        match first {
            Some(mut sibling) => loop {
                let next_sibling = self.tree.entities[sibling.index()].next_sibling;
                match next_sibling {
                    Some(next) => sibling = next,
                    None => {
                        self.tree.entities[sibling.index()].next_sibling = Some(id);
                        break;
                    }
                }
            },
            None => {
                if let Some(parent) = parent {
                    self.tree.entities[parent.index()].first_child = Some(id);
                } else {
                    self.tree.first_root = Some(id);
                }
            }
        }
        Ok(id)
    }

    /// 实体父级累积到世界空间的变换；根实体的父变换为单位矩阵。
    ///
    /// 实体不存在时返回 `None`。
    fn parent_world_transform(&self, target: EntityId) -> Option<Mat4> {
        let mut pending = Vec::new();
        let mut root = self.tree.first_root;
        while let Some(id) = root {
            pending.push((id, Mat4::IDENTITY));
            root = self.tree.entities[id.index()].next_sibling;
        }
        while let Some((id, parent_transform)) = pending.pop() {
            if id == target {
                return Some(parent_transform);
            }
            let world_transform =
                parent_transform * self.tree.entities[id.index()].transform.matrix();
            let mut child = self.tree.entities[id.index()].first_child;
            while let Some(child_id) = child {
                pending.push((child_id, world_transform));
                child = self.tree.entities[child_id.index()].next_sibling;
            }
        }
        None
    }

    /// 沿世界空间方向平移实体；位移会换算到父实体的本地空间。
    fn translate_entity(&mut self, id: EntityId, delta: Vec3) -> bool {
        if !delta.is_finite() {
            return false;
        }
        let Some(parent) = self.parent_world_transform(id) else {
            return false;
        };
        let local_delta = parent.inverse().transform_vector3(delta);
        if !local_delta.is_finite() {
            return false;
        }
        let Some(entity) = self.tree.entities.get_mut(id.index()) else {
            return false;
        };
        entity.transform.translation =
            (Vec3::from_array(entity.transform.translation) + local_delta).to_array();
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// 绕经过实体原点的世界空间轴旋转实体，保留本地缩放与平移。
    fn rotate_entity(&mut self, id: EntityId, axis: Vec3, angle: f32) -> bool {
        let axis = axis.normalize_or_zero();
        if axis == Vec3::ZERO || !angle.is_finite() {
            return false;
        }
        let Some(parent) = self.parent_world_transform(id) else {
            return false;
        };
        let (_, parent_rotation, _) = parent.to_scale_rotation_translation();
        let local_axis = parent_rotation.inverse() * axis;
        let Some(entity) = self.tree.entities.get_mut(id.index()) else {
            return false;
        };
        let delta = Quat::from_axis_angle(local_axis.normalize_or_zero(), angle);
        entity.transform.rotation = (delta * Quat::from_array(entity.transform.rotation))
            .normalize()
            .to_array();
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// 沿实体本地轴按 `factor` 缩放；缩放比例的绝对值被限制在固定范围内。
    fn scale_entity(&mut self, id: EntityId, axis: usize, factor: f32) -> bool {
        if axis >= 3 || !factor.is_finite() || factor <= 0.0 {
            return false;
        }
        let Some(entity) = self.tree.entities.get_mut(id.index()) else {
            return false;
        };
        let scale = &mut entity.transform.scale[axis];
        let magnitude = (scale.abs() * factor).clamp(MIN_ENTITY_SCALE, MAX_ENTITY_SCALE);
        *scale = magnitude.copysign(*scale);
        self.revision = self.revision.wrapping_add(1);
        true
    }
}

/// 实体缩放比例的绝对值上下限，避免把手或几何退化到不可拾取。
const MIN_ENTITY_SCALE: f32 = 1.0e-3;
const MAX_ENTITY_SCALE: f32 = 1.0e6;

/// 主线程读取、世界任务写入的视角快照：相机与视口尺寸。
#[derive(Default)]
pub(crate) struct ViewState {
    pub camera: Camera,
    pub width: u32,
    pub height: u32,
}

pub(crate) type SharedView = Arc<RwLock<ViewState>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MovementDirection {
    Forward,
    Backward,
    Left,
    Right,
    Up,
    Down,
}

#[derive(Clone, Debug)]
pub(crate) enum WorldCommand {
    CreateEntity {
        parent: Option<EntityId>,
        name: String,
        model: Model,
        transform: Transform,
    },
    RotateCamera {
        delta: [f32; 2],
    },
    /// 沿世界空间方向平移实体；`delta` 是世界空间的位移。
    TranslateEntity {
        id: EntityId,
        delta: Vec3,
    },
    /// 绕经过实体原点的世界空间轴旋转实体；`angle` 单位为弧度，方向按右手定则。
    RotateEntity {
        id: EntityId,
        axis: Vec3,
        angle: f32,
    },
    /// 沿实体本地轴缩放；`factor` 与当前该轴缩放比例相乘。
    ScaleEntity {
        id: EntityId,
        axis: usize,
        factor: f32,
    },
    PanCamera {
        delta: [f32; 2],
        viewport_height: f32,
    },
    MoveCameraForward {
        steps: f32,
    },
    AdjustVerticalFov {
        steps: f32,
    },
    AdjustBuildMoveDistance {
        steps: f32,
    },
    SetMovement {
        direction: MovementDirection,
        active: bool,
    },
    SetPlayMode(bool),
    ClearMovement,
    /// 整体替换覆盖层线段；线段为世界空间、线宽为物理像素，不参与路径追踪。
    SetGuides {
        segments: Vec<GuideSegment>,
    },
    Stop,
}
