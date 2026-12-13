use super::{SceneTextures, SunLight, gaussian_normalization};
use glam::Vec3;

#[test]
fn reflection_weights_match_direct_normalization_for_repeated_texels() {
    let mut textures = SceneTextures::default();
    let pixels = [0, 255, 0, 0, 64, 128, 0, 0, 0, 255, 0, 0];
    textures.push_reflection_map(3, 1, &pixels);

    let expected = [
        gaussian_normalization(0.0, std::f32::consts::PI),
        gaussian_normalization(
            64.0 / 255.0 * std::f32::consts::FRAC_PI_2,
            128.0 / 255.0 * std::f32::consts::PI,
        ),
        gaussian_normalization(0.0, std::f32::consts::PI),
    ];
    let expected: Vec<f32> = expected
        .into_iter()
        .flat_map(|(factor, norm)| [factor, norm])
        .collect();

    assert_eq!(textures.weights, expected);
}

#[test]
fn sun_center_falls_back_to_up_for_a_zero_direction() {
    let light = SunLight {
        direction: [0.0, 0.0, 0.0],
        ..SunLight::default()
    };

    assert_eq!(light.center(), Vec3::Y);
    assert_eq!(
        SunLight::default().center(),
        Vec3::new(0.6, 1.0, 0.4).normalize()
    );
}
