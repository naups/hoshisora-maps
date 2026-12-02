use crate::AssetError;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use zip::ZipArchive;

/// Layered resourcepack reader: overlay Polymer zip in memory (priority 1) over vanilla cache dir (priority 2).
#[derive(Debug, Default)]
pub struct LayeredAssetSource {
    overlay: HashMap<String, Vec<u8>>,
    vanilla_dir: Option<PathBuf>,
}

impl LayeredAssetSource {
    pub fn open(vanilla_dir: Option<&Path>, polymer_pack: Option<&Path>) -> Result<Self, AssetError> {
        let mut overlay = HashMap::new();
        if let Some(pack_path) = polymer_pack {
            let file = File::open(pack_path)?;
            let mut archive = ZipArchive::new(file)?;
            overlay.reserve(archive.len());
            for idx in 0..archive.len() {
                let mut entry = archive.by_index(idx)?;
                if entry.is_dir() {
                    continue;
                }
                let Some(enclosed) = entry.enclosed_name() else {
                    continue;
                };
                let key = normalize_rel_path(&enclosed.to_string_lossy());
                if key.is_empty() {
                    continue;
                }
                let mut buf = Vec::with_capacity(entry.size().min(4 * 1024 * 1024) as usize);
                entry.read_to_end(&mut buf)?;
                overlay.insert(key, buf);
            }
        }

        Ok(Self {
            overlay,
            vanilla_dir: vanilla_dir.map(Path::to_path_buf),
        })
    }

    pub fn from_overlay_map(overlay: HashMap<String, Vec<u8>>, vanilla_dir: Option<&Path>) -> Self {
        Self {
            overlay,
            vanilla_dir: vanilla_dir.map(Path::to_path_buf),
        }
    }

    #[must_use]
    pub fn read_bytes(&self, rel_path: &str) -> Option<Cow<'_, [u8]>> {
        let clean = sanitize_rel_path(rel_path)?;
        if let Some(bytes) = self.overlay.get(&clean) {
            return Some(Cow::Borrowed(bytes.as_slice()));
        }
        let dir = self.vanilla_dir.as_ref()?;
        let disk_path = dir.join(&clean);
        let bytes = std::fs::read(disk_path).ok()?;
        Some(Cow::Owned(bytes))
    }

    #[must_use]
    pub fn read_json(&self, rel_path: &str) -> Option<serde_json::Value> {
        let bytes = self.read_bytes(rel_path)?;
        serde_json::from_slice(bytes.as_ref()).ok()
    }

    /// Reads JSON directly from the base vanilla directory, bypassing any overlay pack.
    #[must_use]
    pub fn read_vanilla_json(&self, rel_path: &str) -> Option<serde_json::Value> {
        let clean = sanitize_rel_path(rel_path)?;
        let dir = self.vanilla_dir.as_ref()?;
        let bytes = std::fs::read(dir.join(clean)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    #[must_use]
    pub fn contains(&self, rel_path: &str) -> bool {
        let Some(clean) = sanitize_rel_path(rel_path) else {
            return false;
        };
        if self.overlay.contains_key(&clean) {
            return true;
        }
        self.vanilla_dir
            .as_ref()
            .is_some_and(|dir| dir.join(&clean).is_file())
    }

    pub fn overlay_paths(&self) -> impl Iterator<Item = &str> {
        self.overlay.keys().map(String::as_str)
    }

    #[must_use]
    pub fn vanilla_dir(&self) -> Option<&Path> {
        self.vanilla_dir.as_deref()
    }
}

/// Converts `(kind, id, ext)` into `"assets/<ns>/<kind>/<path>.<ext>"`.
///
/// Examples:
/// - `("models", "farmersdelight:block/stove_on", "json")` -> `"assets/farmersdelight/models/block/stove_on.json"`
/// - `("models", "block/cube_all", "json")` -> `"assets/minecraft/models/block/cube_all.json"`
#[must_use]
pub fn resolve_asset_path(kind: &str, id: &str, ext: &str) -> String {
    let trimmed = id.trim().trim_start_matches('#');
    let (ns, raw_path) = match trimmed.split_once(':') {
        Some((ns, path)) if !ns.is_empty() => (ns, path),
        _ => ("minecraft", trimmed.trim_start_matches(':')),
    };
    let path = raw_path.trim_start_matches('/');
    let suffix = format!(".{ext}");
    let stem = path.strip_suffix(&suffix).unwrap_or(path);
    format!("assets/{ns}/{kind}/{stem}.{ext}")
}

/// Normalizes a resource identifier by adding `"minecraft:"` if no namespace is present.
#[must_use]
pub fn normalize_namespaced_id(id: &str) -> String {
    let trimmed = id.trim();
    if let Some((ns, path)) = trimmed.split_once(':') {
        if ns.is_empty() {
            format!("minecraft:{path}")
        } else {
            trimmed.to_string()
        }
    } else {
        format!("minecraft:{trimmed}")
    }
}

fn normalize_rel_path(path: &str) -> String {
    path.replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string()
}

fn sanitize_rel_path(path: &str) -> Option<String> {
    let norm = path.replace('\\', "/");
    let stripped = norm.trim_start_matches("./");
    if stripped.is_empty()
        || stripped.starts_with('/')
        || stripped.split('/').any(|seg| seg.is_empty() || seg == "..")
    {
        return None;
    }
    Some(stripped.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    #[test]
    fn resolve_asset_path_formats_with_and_without_namespace() {
        assert_eq!(
            resolve_asset_path("models", "farmersdelight:block/stove_on", "json"),
            "assets/farmersdelight/models/block/stove_on.json"
        );
        assert_eq!(
            resolve_asset_path("models", "block/cube_all", "json"),
            "assets/minecraft/models/block/cube_all.json"
        );
        assert_eq!(
            resolve_asset_path("textures", "item/furniture/benches/acacia_bench.png", "png"),
            "assets/minecraft/textures/item/furniture/benches/acacia_bench.png"
        );
    }

    #[test]
    fn layered_source_prefers_overlay_over_vanilla_and_rejects_traversal() {
        let base = std::env::temp_dir().join(format!("hoshisora_pack_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let vanilla = base.join("vanilla");
        std::fs::create_dir_all(vanilla.join("assets/minecraft/models/block")).unwrap();
        std::fs::write(
            vanilla.join("assets/minecraft/models/block/stone.json"),
            br#"{"source":"vanilla"}"#,
        )
        .unwrap();
        std::fs::write(
            vanilla.join("assets/minecraft/models/block/dirt.json"),
            br#"{"source":"vanilla_dirt"}"#,
        )
        .unwrap();

        let zip_path = base.join("overlay.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file(
                "assets/minecraft/models/block/stone.json",
                SimpleFileOptions::default(),
            )
            .unwrap();
            zw.write_all(br#"{"source":"overlay"}"#).unwrap();
            zw.finish().unwrap();
        }

        let src = LayeredAssetSource::open(Some(&vanilla), Some(&zip_path)).unwrap();
        let stone = src
            .read_json("assets/minecraft/models/block/stone.json")
            .unwrap();
        assert_eq!(stone["source"], "overlay");

        let stone_vanilla = src
            .read_vanilla_json("assets/minecraft/models/block/stone.json")
            .unwrap();
        assert_eq!(stone_vanilla["source"], "vanilla");

        let dirt = src
            .read_json("assets/minecraft/models/block/dirt.json")
            .unwrap();
        assert_eq!(dirt["source"], "vanilla_dirt");

        assert!(src.read_bytes("../secret").is_none());
        assert!(src.read_bytes("/etc/passwd").is_none());
        assert!(src.read_vanilla_json("../secret").is_none());
        assert!(src.read_vanilla_json("/etc/passwd").is_none());

        let _ = std::fs::remove_dir_all(&base);
    }
}
