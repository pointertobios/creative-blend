use crate::renderer::validate_wgsl;

#[test]
fn spatial_guide_shader_is_valid() {
    validate_wgsl(include_str!("../overlay.wgsl"));
}
