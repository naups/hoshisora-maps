use crate::AssetError;
use serde::Deserialize;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use zip::ZipArchive;

const VERSION_MANIFEST_URL: &str =
    "https://piston-meta.mojang.com/mc/game/version_manifest_v2.json";

const CHEST_SKINS: [&str; 3] = [
    "assets/minecraft/textures/entity/chest/normal.png",
    "assets/minecraft/textures/entity/chest/normal_left.png",
    "assets/minecraft/textures/entity/chest/normal_right.png",
];

fn cache_ready(dir: &Path) -> bool {
    dir.join(".complete").is_file() && CHEST_SKINS.iter().all(|name| dir.join(name).is_file())
}

const EXTRACT_PREFIXES: &[&str] = &[
    "assets/minecraft/blockstates/",
    "assets/minecraft/models/",
    "assets/minecraft/textures/block/",
    "assets/minecraft/textures/colormap/",
];

#[derive(Deserialize)]
struct VersionManifest {
    versions: Vec<VersionEntry>,
}

#[derive(Deserialize)]
struct VersionEntry {
    id: String,
    url: String,
}

#[derive(Deserialize)]
struct VersionMetadata {
    downloads: VersionDownloads,
}

#[derive(Deserialize)]
struct VersionDownloads {
    client: DownloadArtifact,
}

#[derive(Deserialize)]
struct DownloadArtifact {
    url: String,
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Ensures vanilla client blockstates, models, block textures, and colormaps for `mc_version`
/// exist under `cache_dir/<mc_version>/`. Refresh caches predating the chest skins.
pub async fn ensure_vanilla_assets(
    cache_dir: &Path,
    mc_version: &str,
) -> Result<PathBuf, AssetError> {
    if mc_version.is_empty()
        || mc_version.contains("..")
        || mc_version.contains('/')
        || mc_version.contains('\\')
    {
        return Err(AssetError::MissingAsset(format!(
            "invalid minecraft version: {mc_version}"
        )));
    }

    let target = cache_dir.join(mc_version);
    let complete_marker = target.join(".complete");
    if cache_ready(&target) {
        return Ok(target);
    }

    tokio::fs::create_dir_all(&target).await?;

    let client = reqwest::Client::builder()
        .user_agent("hoshisora-maps/0.1")
        .build()?;

    let manifest: VersionManifest = client
        .get(VERSION_MANIFEST_URL)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let version_url = manifest
        .versions
        .into_iter()
        .find(|v| v.id == mc_version)
        .map(|v| v.url)
        .ok_or_else(|| AssetError::MissingAsset(format!("minecraft version {mc_version}")))?;

    let version_meta: VersionMetadata = client
        .get(&version_url)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;

    let jar_bytes = client
        .get(&version_meta.downloads.client.url)
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;

    let tmp_jar = target.join(".client.jar.tmp");
    tokio::fs::write(&tmp_jar, &jar_bytes).await?;
    drop(jar_bytes);

    let tmp_guard = TempFileGuard(tmp_jar.clone());
    let target_clone = target.clone();
    tokio::task::spawn_blocking(move || extract_vanilla_jar(&tmp_jar, &target_clone))
        .await
        .map_err(|e| AssetError::Io(io::Error::other(e)))??;

    drop(tmp_guard);
    tokio::fs::write(&complete_marker, mc_version.as_bytes()).await?;
    Ok(target)
}

/// Extracts only the needed blockstates, models, block textures, and colormaps from a client JAR.
pub(crate) fn extract_vanilla_jar(jar_path: &Path, target: &Path) -> Result<usize, AssetError> {
    let file = File::open(jar_path)?;
    let mut archive = ZipArchive::new(file)?;
    let mut extracted = 0usize;

    for idx in 0..archive.len() {
        let mut entry = archive.by_index(idx)?;
        if entry.is_dir() {
            continue;
        }
        let Some(rel_path) = entry.enclosed_name() else {
            continue;
        };
        let norm = entry.name().replace('\\', "/");
        if !CHEST_SKINS.contains(&norm.as_str())
            && !EXTRACT_PREFIXES.iter().any(|prefix| norm.starts_with(prefix))
        {
            continue;
        }
        let out_path = target.join(rel_path);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut out_file = File::create(&out_path)?;
        io::copy(&mut entry, &mut out_file)?;
        extracted += 1;
    }

    Ok(extracted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    fn unique_temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hoshisora_vanilla_{name}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn ensure_vanilla_assets_returns_immediately_when_complete() {
        let root = unique_temp_dir("complete");
        let version_dir = root.join("26.2");
        std::fs::create_dir_all(&version_dir).unwrap();
        std::fs::write(version_dir.join(".complete"), b"26.2").unwrap();

        assert!(!cache_ready(&version_dir));
        for name in CHEST_SKINS {
            let file = version_dir.join(name);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, b"png").unwrap();
        }
        let out = ensure_vanilla_assets(&root, "26.2").await.unwrap();
        assert_eq!(out, version_dir);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn extract_vanilla_jar_filters_only_required_assets() {
        let root = unique_temp_dir("extract");
        let jar_path = root.join("client.jar");
        {
            let f = File::create(&jar_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = SimpleFileOptions::default();

            zw.start_file("assets/minecraft/blockstates/stone.json", opts)
                .unwrap();
            zw.write_all(b"{}").unwrap();

            zw.start_file("assets/minecraft/models/block/stone.json", opts)
                .unwrap();
            zw.write_all(b"{}").unwrap();

            zw.start_file("assets/minecraft/textures/block/stone.png", opts)
                .unwrap();
            zw.write_all(b"png").unwrap();

            zw.start_file("assets/minecraft/textures/colormap/grass.png", opts)
                .unwrap();
            zw.write_all(b"png").unwrap();

            for name in CHEST_SKINS {
                zw.start_file(name, opts).unwrap();
                zw.write_all(b"png").unwrap();
            }
            zw.start_file("assets/minecraft/sounds/ambient.ogg", opts)
                .unwrap();
            zw.write_all(b"ogg").unwrap();

            zw.start_file("net/minecraft/Main.class", opts).unwrap();
            zw.write_all(b"class").unwrap();

            zw.finish().unwrap();
        }

        let target = root.join("out");
        let count = extract_vanilla_jar(&jar_path, &target).unwrap();
        assert_eq!(count, 4 + CHEST_SKINS.len());
        assert!(CHEST_SKINS.iter().all(|path| target.join(path).is_file()));
        assert!(target.join("assets/minecraft/blockstates/stone.json").is_file());
        assert!(target.join("assets/minecraft/models/block/stone.json").is_file());
        assert!(target.join("assets/minecraft/textures/block/stone.png").is_file());
        assert!(target.join("assets/minecraft/textures/colormap/grass.png").is_file());
        assert!(!target.join("assets/minecraft/sounds/ambient.ogg").exists());
        assert!(!target.join("net/minecraft/Main.class").exists());

        let _ = std::fs::remove_dir_all(&root);
    }
}
