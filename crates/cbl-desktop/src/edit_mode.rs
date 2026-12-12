//! 编辑模式：普通、顶点、位置、旋转与缩放。

/// 视口叠加层的编辑模式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum EditMode {
    /// 只显示选中模型的轮廓引导线。
    #[default]
    Normal,
    /// 显示完整网格线。
    Vertex,
    /// 显示本地三轴位移把手。
    Position,
    /// 显示本地三轴旋转把手。
    Rotation,
    /// 显示本地三轴缩放把手。
    Scale,
}

impl EditMode {
    pub const ALL: [EditMode; 5] = [
        EditMode::Normal,
        EditMode::Vertex,
        EditMode::Position,
        EditMode::Rotation,
        EditMode::Scale,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_index(index: usize) -> Option<Self> {
        Self::ALL.get(index).copied()
    }

    /// 该模式是否在选中实体上叠加三轴把手。
    pub fn has_gizmo(self) -> bool {
        matches!(
            self,
            EditMode::Position | EditMode::Rotation | EditMode::Scale
        )
    }
}
