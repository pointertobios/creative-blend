use naga::valid::{Capabilities, ValidationFlags, Validator};

fn validate(source: &str) {
    let module = naga::front::wgsl::parse_str(source).expect("WGSL source should parse");
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .expect("WGSL module should validate");
}

#[test]
fn gui_draw_shader_is_valid() {
    validate(include_str!("gui.wgsl"));
}

#[test]
fn gui_composite_shader_is_valid() {
    validate(include_str!("gui_composite.wgsl"));
}
