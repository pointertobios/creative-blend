use super::*;
use crate::renderer::validate_wgsl;

#[test]
fn layer_composite_shader_is_valid() {
    validate_wgsl(include_str!("../layer_composite.wgsl"));
}

#[test]
fn clip_rect_rejects_rects_outside_the_target() {
    assert_eq!(clip_rect([0, 0, 10, 10], [10, 10]), Some([0, 0, 10, 10]));
    assert_eq!(clip_rect([10, 0, 4, 4], [10, 10]), None);
    assert_eq!(clip_rect([0, 0, 0, 4], [10, 10]), None);
    assert_eq!(clip_rect([8, 8, 4, 4], [10, 10]), Some([8, 8, 2, 2]));
}
