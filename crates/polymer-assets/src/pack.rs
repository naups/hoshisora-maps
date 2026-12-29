use crate::AssetError;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek};
use std::path::{Path, PathBuf};
use zip::ZipArchive;

/// Layered resourcepack reader: Polymer zip (priority 1) > mod JARs (priority 2) > vanilla cache dir (priority 3).
#[derive(Debug, Default)]
pub struct LayeredAssetSource {
    overlay: HashMap<String, Vec<u8>>,
    mod_assets: HashMap<String, Vec<u8>>,
    vanilla_dir: Option<PathBuf>,
}

impl LayeredAssetSource {
    pub fn open(
        vanilla_dir: Option<&Path>,
        polymer_pack: Option<&Path>,
    ) -> Result<Self, AssetError> {
        Self::open_with_mods(vanilla_dir, polymer_pack, None)
    }

    pub fn open_with_mods(
        vanilla_dir: Option<&Path>,
        polymer_pack: Option<&Path>,
        mods_dir: Option<&Path>,
    ) -> Result<Self, AssetError> {
        Self::open_with_sources(vanilla_dir, polymer_pack, mods_dir, &[])
    }

    pub fn open_with_sources(
        vanilla_dir: Option<&Path>,
        polymer_pack: Option<&Path>,
        mods_dir: Option<&Path>,
        extra_asset_dirs: &[PathBuf],
    ) -> Result<Self, AssetError> {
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

        let mut mod_assets = HashMap::new();
        if let Some(dir) = mods_dir
            && dir.is_dir()
        {
            load_mods_dir_assets(dir, &mut mod_assets)?;
        }
        for dir in extra_asset_dirs {
            if dir.is_dir() {
                load_mods_dir_assets(dir, &mut mod_assets)?;
            }
        }

        Ok(Self {
            overlay,
            mod_assets,
            vanilla_dir: vanilla_dir.map(Path::to_path_buf),
        })
    }

    pub fn from_overlay_map(overlay: HashMap<String, Vec<u8>>, vanilla_dir: Option<&Path>) -> Self {
        Self {
            overlay,
            mod_assets: HashMap::new(),
            vanilla_dir: vanilla_dir.map(Path::to_path_buf),
        }
    }

    #[must_use]
    pub fn read_bytes(&self, rel_path: &str) -> Option<Cow<'_, [u8]>> {
        let clean = sanitize_rel_path(rel_path)?;
        if let Some(bytes) = self.overlay.get(&clean) {
            return Some(Cow::Borrowed(bytes.as_slice()));
        }
        if let Some(bytes) = self.mod_assets.get(&clean) {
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
        parse_json_bytes(bytes.as_ref())
    }

    /// Reads JSON directly from the base vanilla directory, bypassing any overlay pack.
    #[must_use]
    pub fn read_vanilla_json(&self, rel_path: &str) -> Option<serde_json::Value> {
        let clean = sanitize_rel_path(rel_path)?;
        let dir = self.vanilla_dir.as_ref()?;
        let bytes = std::fs::read(dir.join(clean)).ok()?;
        parse_json_bytes(&bytes)
    }

    #[must_use]
    pub fn contains(&self, rel_path: &str) -> bool {
        let Some(clean) = sanitize_rel_path(rel_path) else {
            return false;
        };
        if self.overlay.contains_key(&clean) || self.mod_assets.contains_key(&clean) {
            return true;
        }
        self.vanilla_dir
            .as_ref()
            .is_some_and(|dir| dir.join(&clean).is_file())
    }

    pub fn overlay_paths(&self) -> impl Iterator<Item = &str> {
        self.overlay.keys().map(String::as_str)
    }

    pub fn mod_asset_paths(&self) -> impl Iterator<Item = &str> {
        self.mod_assets.keys().map(String::as_str)
    }

    pub fn clear_caches(&mut self) {
        self.overlay.clear();
        self.overlay.shrink_to_fit();
        self.mod_assets.clear();
        self.mod_assets.shrink_to_fit();
    }

    #[must_use]
    pub fn vanilla_dir(&self) -> Option<&Path> {
        self.vanilla_dir.as_deref()
    }
}

fn parse_json_bytes(bytes: &[u8]) -> Option<serde_json::Value> {
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    serde_json::from_slice(bytes).ok()
}

fn is_mod_block_asset(key: &str) -> bool {
    let Some(rest) = key.strip_prefix("assets/") else {
        return false;
    };
    let Some((ns, sub)) = rest.split_once('/') else {
        return false;
    };
    if ns.is_empty() {
        return false;
    }
    (sub.starts_with("blockstates/") && sub.ends_with(".json"))
        || (sub.starts_with("models/")
            && (sub.ends_with(".json") || sub.ends_with(".obj") || sub.ends_with(".mtl")))
        || (sub.starts_with("textures/")
            && !sub.starts_with("textures/gui/")
            && !sub.starts_with("textures/font/")
            && !sub.starts_with("textures/particle/")
            && (sub.ends_with(".png") || sub.ends_with(".png.mcmeta")))
}

const MAX_MOD_ENTRY_BYTES: u64 = 8 * 1024 * 1024;
const MAX_NESTED_JAR_DEPTH: u8 = 2;

fn load_zip_assets<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    out: &mut HashMap<String, Vec<u8>>,
    label: &str,
    depth: u8,
) {
    for idx in 0..archive.len() {
        let Ok(mut entry) = archive.by_index(idx) else {
            continue;
        };
        if entry.is_dir() || entry.size() > MAX_MOD_ENTRY_BYTES {
            continue;
        }
        let Some(enclosed) = entry.enclosed_name() else {
            continue;
        };
        let key = normalize_rel_path(&enclosed.to_string_lossy());
        let is_nested_jar = key.starts_with("META-INF/jars/") && key.ends_with(".jar");
        if !is_nested_jar && !is_mod_block_asset(&key) {
            continue;
        }
        let mut buf = Vec::with_capacity(entry.size() as usize);
        if entry.read_to_end(&mut buf).is_err() {
            continue;
        }
        if is_nested_jar {
            if depth >= MAX_NESTED_JAR_DEPTH {
                continue;
            }
            match ZipArchive::new(Cursor::new(buf)) {
                Ok(mut nested) => {
                    load_zip_assets(&mut nested, out, &format!("{label}!{key}"), depth + 1);
                }
                Err(e) => tracing::warn!("skipping corrupt nested jar {key} in {label}: {e}"),
            }
        } else {
            out.insert(key, buf);
        }
    }
}

fn load_mods_dir_assets(
    mods_dir: &Path,
    out: &mut HashMap<String, Vec<u8>>,
) -> Result<(), AssetError> {
    let mut jars: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(mods_dir)? {
        let entry = entry?;
        let path = entry.path();
        let is_jar = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jar"));
        if is_jar && entry.file_type()?.is_file() {
            jars.push(path);
        }
    }
    jars.sort();
    let mut loaded_count = 0usize;
    let mut sample_names = Vec::new();
    for jar_path in jars {
        let file = match File::open(&jar_path) {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!("skipping unreadable mod jar {}: {e}", jar_path.display());
                continue;
            }
        };
        let mut archive = match ZipArchive::new(file) {
            Ok(a) => a,
            Err(e) => {
                tracing::warn!("skipping invalid mod jar {}: {e}", jar_path.display());
                continue;
            }
        };
        load_zip_assets(&mut archive, out, &jar_path.display().to_string(), 0);
        loaded_count += 1;
        if let Some(name) = jar_path.file_name().and_then(|n| n.to_str()) {
            sample_names.push(name.to_string());
        }
    }
    tracing::info!(
        "loaded {loaded_count} mod JARs from {} (assets={}; toms_storage={})",
        mods_dir.display(),
        out.len(),
        sample_names
            .iter()
            .any(|n| n.to_ascii_lowercase().contains("toms_storage"))
    );
    Ok(())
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
    fn mod_assets_include_obj_mtl_mcmeta_and_exclude_gui_font_particle() {
        assert!(is_mod_block_asset(
            "assets/create/models/block/cogwheel/block.obj"
        ));
        assert!(is_mod_block_asset(
            "assets/create/models/block/cogwheel/block.mtl"
        ));
        assert!(is_mod_block_asset(
            "assets/create/textures/block/cogwheel_1.png.mcmeta"
        ));
        assert!(is_mod_block_asset(
            "assets/create/textures/block/cogwheel_1.png"
        ));
        assert!(is_mod_block_asset(
            "assets/minecraft/textures/entity/chest/normal.png"
        ));
        assert!(!is_mod_block_asset(
            "assets/minecraft/textures/gui/widgets.png"
        ));
        assert!(!is_mod_block_asset("assets/minecraft/font/default.json"));
        assert!(!is_mod_block_asset(
            "assets/minecraft/textures/particle/generic_0.png"
        ));
        assert!(!is_mod_block_asset("assets/create/sounds/click.ogg"));
    }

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
    fn read_json_strips_utf8_bom() {
        let src = LayeredAssetSource::from_overlay_map(
            HashMap::from([(
                "assets/demo/models/block/bom.json".into(),
                b"\xEF\xBB\xBF{\"value\":7}".to_vec(),
            )]),
            None,
        );
        let parsed = src.read_json("assets/demo/models/block/bom.json").unwrap();
        assert_eq!(parsed["value"], 7);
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

    #[test]
    fn open_with_mods_loads_block_assets_and_respects_priority() {
        let base = std::env::temp_dir().join(format!("hoshisora_mods_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let mods_dir = base.join("mods");
        std::fs::create_dir_all(&mods_dir).unwrap();

        let jar_path = mods_dir.join("sample-mod.jar");
        {
            let f = File::create(&jar_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file(
                "assets/demo/blockstates/crate.json",
                SimpleFileOptions::default(),
            )
            .unwrap();
            zw.write_all(br#"{"variants":{"":{"model":"demo:block/crate"}}}"#)
                .unwrap();
            zw.start_file(
                "assets/demo/models/block/crate.json",
                SimpleFileOptions::default(),
            )
            .unwrap();
            zw.write_all(br#"{"source":"mod"}"#).unwrap();
            zw.start_file("assets/demo/sounds/click.ogg", SimpleFileOptions::default())
                .unwrap();
            zw.write_all(b"ignored-sound").unwrap();
            zw.start_file("com/example/Mod.class", SimpleFileOptions::default())
                .unwrap();
            zw.write_all(b"ignored-class").unwrap();
            zw.finish().unwrap();
        }

        let pack_path = base.join("overlay.zip");
        {
            let f = File::create(&pack_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            zw.start_file(
                "assets/demo/models/block/crate.json",
                SimpleFileOptions::default(),
            )
            .unwrap();
            zw.write_all(br#"{"source":"polymer"}"#).unwrap();
            zw.finish().unwrap();
        }

        let src =
            LayeredAssetSource::open_with_mods(None, Some(&pack_path), Some(&mods_dir)).unwrap();
        assert!(src.contains("assets/demo/blockstates/crate.json"));
        assert!(!src.contains("assets/demo/sounds/click.ogg"));
        assert!(!src.contains("com/example/Mod.class"));
        assert_eq!(
            src.read_json("assets/demo/models/block/crate.json")
                .unwrap()["source"],
            "polymer"
        );

        let src_no_pack = LayeredAssetSource::open_with_mods(None, None, Some(&mods_dir)).unwrap();
        assert_eq!(
            src_no_pack
                .read_json("assets/demo/models/block/crate.json")
                .unwrap()["source"],
            "mod"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn open_with_mods_loads_assets_from_nested_jars_and_skips_corrupt() {
        let base = std::env::temp_dir().join(format!(
            "hoshisora_mods_nested_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&base);
        let mods_dir = base.join("mods");
        std::fs::create_dir_all(&mods_dir).unwrap();

        let nested_bytes = {
            let mut cursor = Cursor::new(Vec::new());
            let mut zw = zip::ZipWriter::new(&mut cursor);
            let opts = SimpleFileOptions::default();
            zw.start_file("assets/nested/blockstates/foo.json", opts)
                .unwrap();
            zw.write_all(br#"{"variants":{"":{"model":"nested:block/foo"}}}"#)
                .unwrap();
            zw.start_file("assets/nested/models/block/foo.json", opts)
                .unwrap();
            zw.write_all(
                br#"{"parent":"minecraft:block/cube_all","textures":{"all":"nested:block/foo"}}"#,
            )
            .unwrap();
            zw.start_file("assets/nested/textures/block/foo.png", opts)
                .unwrap();
            zw.write_all(b"fake-png-bytes").unwrap();
            zw.finish().unwrap();
            cursor.into_inner()
        };

        let jar_path = mods_dir.join("outer-mod.jar");
        {
            let f = File::create(&jar_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default();
            zw.start_file("META-INF/jars/inner.jar", opts).unwrap();
            zw.write_all(&nested_bytes).unwrap();
            zw.start_file("META-INF/jars/broken.jar", opts).unwrap();
            zw.write_all(b"not-a-zip").unwrap();
            zw.finish().unwrap();
        }

        let src = LayeredAssetSource::open_with_mods(None, None, Some(&mods_dir)).unwrap();
        assert!(src.contains("assets/nested/blockstates/foo.json"));
        assert!(src.contains("assets/nested/models/block/foo.json"));
        assert!(src.contains("assets/nested/textures/block/foo.png"));
        assert_eq!(
            src.read_json("assets/nested/models/block/foo.json")
                .unwrap()["textures"]["all"],
            "nested:block/foo"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
