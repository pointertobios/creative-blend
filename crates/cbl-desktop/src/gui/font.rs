use cosmic_text::FontSystem;
#[cfg(target_os = "linux")]
use std::process::Command;

pub(super) fn system_font_family(font_system: &FontSystem) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        static SYSTEM_FONT_FAMILY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let desktop_family = SYSTEM_FONT_FAMILY
            .get_or_init(read_linux_system_font_family)
            .clone();
        desktop_family.or_else(|| {
            [
                "Roboto",
                "Adwaita Sans",
                "Cantarell",
                "Noto Sans",
                "DejaVu Sans",
                "Segoe UI",
                "Helvetica Neue",
            ]
            .into_iter()
            .find(|candidate| {
                font_system.db().faces().any(|face| {
                    face.families
                        .iter()
                        .any(|(family, _)| family.eq_ignore_ascii_case(candidate))
                })
            })
            .map(str::to_owned)
        })
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = font_system;
        None
    }
}

#[cfg(target_os = "linux")]
fn read_linux_system_font_family() -> Option<String> {
    if cfg!(test) {
        return None;
    }
    let session = [
        "XDG_CURRENT_DESKTOP",
        "XDG_SESSION_DESKTOP",
        "DESKTOP_SESSION",
    ]
    .into_iter()
    .filter_map(|key| std::env::var(key).ok())
    .collect::<Vec<_>>()
    .join(":")
    .to_lowercase();

    let readers = if session.contains("kde") || session.contains("plasma") {
        [kde_ui_font_family, gnome_ui_font_family]
    } else {
        [gnome_ui_font_family, kde_ui_font_family]
    };
    readers.into_iter().find_map(|read| read())
}

#[cfg(target_os = "linux")]
fn kde_ui_font_family() -> Option<String> {
    for reader in ["kreadconfig6", "kreadconfig5"] {
        let Ok(output) = Command::new(reader)
            .args([
                "--file",
                "kdeglobals",
                "--group",
                "General",
                "--key",
                "font",
            ])
            .output()
        else {
            continue;
        };
        if !output.status.success() {
            continue;
        }
        let setting = String::from_utf8_lossy(&output.stdout);
        if let Some(family) = parse_kde_font_family(&setting) {
            return Some(family);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn gnome_ui_font_family() -> Option<String> {
    let output = Command::new("gsettings")
        .args(["get", "org.gnome.desktop.interface", "font-name"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_gnome_font_family(&String::from_utf8_lossy(&output.stdout))
}

#[cfg(target_os = "linux")]
fn parse_kde_font_family(setting: &str) -> Option<String> {
    let family = setting.split(',').next()?.trim();
    (!family.is_empty()).then(|| family.to_owned())
}

#[cfg(target_os = "linux")]
fn parse_gnome_font_family(setting: &str) -> Option<String> {
    let setting = setting.trim().trim_matches('\'').trim();
    let family = match setting.rsplit_once(char::is_whitespace) {
        Some((family, size)) if size.parse::<f32>().is_ok() => family.trim(),
        _ => setting,
    };
    (!family.is_empty()).then(|| family.to_owned())
}

#[cfg(all(test, target_os = "linux"))]
mod tests;
