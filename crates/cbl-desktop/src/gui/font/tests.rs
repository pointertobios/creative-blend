use super::{parse_gnome_font_family, parse_kde_font_family};

#[test]
fn desktop_font_settings_drop_platform_size_suffixes() {
    assert_eq!(
        parse_gnome_font_family("'Noto Sans 10'"),
        Some("Noto Sans".to_owned())
    );
    assert_eq!(
        parse_kde_font_family("Noto Sans,10,-1,5,400,0,0,0,0,0"),
        Some("Noto Sans".to_owned())
    );
}
