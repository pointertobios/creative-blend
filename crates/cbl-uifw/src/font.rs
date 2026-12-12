use cosmic_text::{FontSystem, fontdb};
#[cfg(target_os = "linux")]
use std::{collections::HashSet, path::PathBuf, process::Command};

/// 桌面环境配置的 UI 字体族；没有配置或平台不支持时返回 `None`。
///
/// Linux 下只查询一次。
pub(super) fn desktop_font_family() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        static SYSTEM_FONT_FAMILY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        SYSTEM_FONT_FAMILY
            .get_or_init(read_linux_system_font_family)
            .clone()
    }

    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// 创建字体系统；Linux 下只加载桌面 UI 字体与常用回退字体，避免扫描全部系统字体。
///
/// 字体文件无法解析、或加载后仍缺少桌面 UI 字体族时，退回 [`FontSystem::new`]，
/// 行为与完整扫描一致。
pub(super) fn new_font_system(desktop_family: Option<&str>) -> FontSystem {
    #[cfg(target_os = "linux")]
    if let Some(family) = desktop_family {
        let mut db = fontdb::Database::new();
        for path in ui_font_files(family) {
            let _ = db.load_font_file(&path);
        }
        let family_loaded = db.faces().any(|face| {
            face.families
                .iter()
                .any(|(name, _)| name.eq_ignore_ascii_case(family))
        });
        if family_loaded {
            return FontSystem::new_with_locale_and_db(system_locale(), db);
        }
    }

    let _ = desktop_family;
    FontSystem::new()
}

/// 系统语言环境；用于 Han 统一等按语言选择回退字体。
#[cfg(target_os = "linux")]
fn system_locale() -> String {
    ["LC_ALL", "LC_MESSAGES", "LANG"]
        .into_iter()
        .filter_map(|key| std::env::var(key).ok())
        .find_map(|value| {
            let value = value.trim();
            (!value.is_empty() && value != "C" && value != "POSIX").then(|| {
                value
                    .split(['.', '@'])
                    .next()
                    .unwrap_or(value)
                    .replace('_', "-")
            })
        })
        .unwrap_or_else(|| "en-US".to_owned())
}

/// `font_system` 中没有桌面 UI 字体族时，按通用候选列表选一个已安装的字体族。
pub(super) fn system_font_family(font_system: &FontSystem) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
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
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = font_system;
        None
    }
}

/// UI 字体及其常用回退字体对应的文件；同一文件只解析一次，进程内复用。
///
/// 字体配置在运行期间视为不变，因此只在首次调用时查询 `fc-match`。
#[cfg(target_os = "linux")]
fn ui_font_files(desktop_family: &str) -> Vec<PathBuf> {
    static FILES: std::sync::OnceLock<Vec<PathBuf>> = std::sync::OnceLock::new();
    FILES
        .get_or_init(|| {
            const FALLBACKS: &[&str] = &[
                "Noto Sans",
                "DejaVu Sans",
                "Noto Sans CJK SC",
                "Noto Sans Symbols",
                "Noto Sans Symbols2",
                "Noto Color Emoji",
            ];
            let mut seen = HashSet::new();
            std::iter::once(desktop_family)
                .chain(FALLBACKS.iter().copied())
                .filter_map(font_file)
                .filter(|path| seen.insert(path.clone()))
                .collect()
        })
        .clone()
}

#[cfg(target_os = "linux")]
fn font_file(family: &str) -> Option<PathBuf> {
    let output = Command::new("fc-match")
        .args(["-f", "%{file}", family])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
    path.is_file().then_some(path)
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
