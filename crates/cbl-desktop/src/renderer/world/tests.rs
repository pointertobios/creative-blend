use super::{Viewport, screen_uniform};

#[test]
fn screen_uniform_packs_viewport_size_then_offset() {
    let uniform = screen_uniform(&Viewport {
        x: 12,
        y: 34,
        width: 56,
        height: 78,
    });

    assert_eq!(uniform.size, [56, 78, 12, 34]);
}
