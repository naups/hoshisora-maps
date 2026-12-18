use crate::{DimensionId, HiddenZone, ProtocolError, PublicMarker, UiConfig};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub minecraft: MinecraftConfig,
    #[serde(default)]
    pub render: RenderConfig,
    #[serde(default)]
    pub ui: UiConfig,
    #[serde(default)]
    pub privacy: PrivacyConfig,
    #[serde(default)]
    pub markers: Vec<PublicMarker>,
}

impl AppConfig {
    pub fn from_toml_str(s: &str) -> Result<Self, ProtocolError> {
        Ok(toml::from_str(s)?)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_bind")]
    pub bind: String,
    #[serde(default = "default_base_path")]
    pub base_path: String,
    #[serde(default = "default_trusted_proxies")]
    pub trusted_proxies: Vec<String>,
    #[serde(default = "default_web_dir")]
    pub web_dir: PathBuf,
    #[serde(default = "default_data_dir")]
    pub data_dir: PathBuf,
    #[serde(default = "default_assets_cache_dir")]
    pub assets_cache_dir: PathBuf,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            base_path: default_base_path(),
            trusted_proxies: default_trusted_proxies(),
            web_dir: default_web_dir(),
            data_dir: default_data_dir(),
            assets_cache_dir: default_assets_cache_dir(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinecraftConfig {
    #[serde(default = "default_mc_version")]
    pub mc_version: String,
    #[serde(default = "default_world_dir")]
    pub world_dir: PathBuf,
    #[serde(default = "default_polymer_pack")]
    pub polymer_pack: PathBuf,
    #[serde(default)]
    pub mods_dir: Option<PathBuf>,
    /// Read-only extra asset directories (e.g. client-pack/.cache JARs) layered after mods_dir.
    #[serde(default)]
    pub extra_asset_dirs: Vec<PathBuf>,
    #[serde(default = "default_manifest_path")]
    pub manifest_path: PathBuf,
    #[serde(default = "default_live_socket")]
    pub live_socket: PathBuf,
    #[serde(default = "default_dimensions")]
    pub dimensions: Vec<DimensionId>,
}

impl Default for MinecraftConfig {
    fn default() -> Self {
        Self {
            mc_version: default_mc_version(),
            world_dir: default_world_dir(),
            polymer_pack: default_polymer_pack(),
            mods_dir: None,
            extra_asset_dirs: Vec::new(),
            manifest_path: default_manifest_path(),
            live_socket: default_live_socket(),
            dimensions: default_dimensions(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderConfig {
    #[serde(default = "default_worker_threads")]
    pub worker_threads: usize,
    #[serde(default = "default_scan_interval")]
    pub scan_interval_secs: u64,
    #[serde(default = "default_chunk3d_cache_mb")]
    pub chunk3d_cache_mb: usize,
    #[serde(default = "default_max_3d_radius")]
    pub max_3d_chunk_radius: u8,
    #[serde(default = "default_enable_3d_lod")]
    pub enable_3d_lod: bool,
    #[serde(default = "default_max_3d_lod_level")]
    pub max_3d_lod_level: u8,
    #[serde(default = "default_lod_cache_mb")]
    pub lod_cache_mb: usize,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            worker_threads: default_worker_threads(),
            scan_interval_secs: default_scan_interval(),
            chunk3d_cache_mb: default_chunk3d_cache_mb(),
            max_3d_chunk_radius: default_max_3d_radius(),
            enable_3d_lod: default_enable_3d_lod(),
            max_3d_lod_level: default_max_3d_lod_level(),
            lod_cache_mb: default_lod_cache_mb(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrivacyConfig {
    #[serde(default)]
    pub hidden_zones: Vec<HiddenZone>,
}

fn default_bind() -> String {
    "127.0.0.1:8125".into()
}
fn default_base_path() -> String {
    "/".into()
}
fn default_trusted_proxies() -> Vec<String> {
    vec!["127.0.0.1/32".into(), "::1/128".into()]
}
fn default_web_dir() -> PathBuf {
    PathBuf::from("web/dist")
}
fn default_data_dir() -> PathBuf {
    PathBuf::from("data")
}
fn default_assets_cache_dir() -> PathBuf {
    PathBuf::from("assets-cache")
}
fn default_mc_version() -> String {
    "26.2".into()
}
fn default_world_dir() -> PathBuf {
    PathBuf::from("/home/nnaup/Server/Game/Hoshisora_26.2/world")
}
fn default_polymer_pack() -> PathBuf {
    PathBuf::from("/srv/https/cdn/files/game/minecraft/polymer/resources+pack.zip")
}
fn default_manifest_path() -> PathBuf {
    PathBuf::from("/home/nnaup/Server/Game/Hoshisora_26.2/world/hoshisora-maps-manifest.json")
}
fn default_live_socket() -> PathBuf {
    PathBuf::from("/run/user/1001/hoshisora-maps.sock")
}
fn default_dimensions() -> Vec<DimensionId> {
    vec![
        DimensionId::Overworld,
        DimensionId::TheNether,
        DimensionId::TheEnd,
    ]
}
fn default_worker_threads() -> usize {
    2
}
fn default_scan_interval() -> u64 {
    300
}
fn default_chunk3d_cache_mb() -> usize {
    64
}
fn default_max_3d_radius() -> u8 {
    8
}
fn default_enable_3d_lod() -> bool {
    true
}
fn default_max_3d_lod_level() -> u8 {
    3
}
fn default_lod_cache_mb() -> usize {
    256
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_example_config() {
        let raw = include_str!("../../../config.example.toml");
        let cfg = AppConfig::from_toml_str(raw).unwrap();
        assert_eq!(cfg.server.bind, "127.0.0.1:8125");
        assert_eq!(cfg.render.worker_threads, 2);
        assert!(cfg.render.enable_3d_lod);
        assert_eq!(cfg.render.max_3d_lod_level, 3);
        assert_eq!(cfg.render.lod_cache_mb, 256);
        assert_eq!(cfg.render.max_3d_chunk_radius, 8);
        assert_eq!(cfg.ui, UiConfig::default());
        assert_eq!(cfg.minecraft.mc_version, "26.2");
        assert!(cfg.minecraft.mods_dir.is_none());
        assert_eq!(cfg.minecraft.dimensions.len(), 3);
    }

    #[test]
    fn parse_custom_mc_version_mods_dir_and_no_companion() {
        let raw = r#"
[minecraft]
mc_version = "26.3"
world_dir = "/srv/mc/world"
mods_dir = "/srv/mc/mods"
polymer_pack = ""
manifest_path = ""
live_socket = ""
"#;
        let cfg = AppConfig::from_toml_str(raw).unwrap();
        assert_eq!(cfg.minecraft.mc_version, "26.3");
        assert_eq!(cfg.minecraft.world_dir, PathBuf::from("/srv/mc/world"));
        assert_eq!(cfg.minecraft.mods_dir, Some(PathBuf::from("/srv/mc/mods")));
        assert!(cfg.minecraft.polymer_pack.as_os_str().is_empty());
        assert!(cfg.minecraft.manifest_path.as_os_str().is_empty());
        assert!(cfg.minecraft.live_socket.as_os_str().is_empty());
    }

    #[test]
    fn parse_ui_config_overrides() {
        let raw = r##"
[ui]
title = "Hoshisora Live"
default_3d_radius = 4
default_3d_lod = "far"
default_3d_quality = "ultra"
default_3d_camera = "spectate"
default_fly_speed = 1.75

[[markers]]
id = "spawn"
label = "Spawn"
dimension = "minecraft:overworld"
x = 0.0
y = 64.0
z = 0.0
category = "hub"
color = "#38bdf8"
"##;
        let cfg = AppConfig::from_toml_str(raw).unwrap();
        assert_eq!(cfg.ui.title, "Hoshisora Live");
        assert_eq!(cfg.ui.default_3d_radius, 4);
        assert_eq!(cfg.ui.default_3d_lod, "far");
        assert_eq!(cfg.ui.default_3d_quality, "ultra");
        assert_eq!(cfg.ui.default_3d_camera, "spectate");
        assert_eq!(cfg.ui.default_fly_speed, 1.75);
        assert_eq!(cfg.markers[0].category, "hub");
        assert_eq!(cfg.markers[0].color.as_deref(), Some("#38bdf8"));
    }

    #[test]
    fn parse_render_lod_overrides() {
        let raw = r#"
[render]
enable_3d_lod = false
max_3d_lod_level = 4
lod_cache_mb = 512
"#;
        let cfg = AppConfig::from_toml_str(raw).unwrap();
        assert!(!cfg.render.enable_3d_lod);
        assert_eq!(cfg.render.max_3d_lod_level, 4);
        assert_eq!(cfg.render.lod_cache_mb, 512);
        assert_eq!(cfg.render.max_3d_chunk_radius, 8);
        assert_eq!(RenderConfig::default().max_3d_chunk_radius, 8);
    }
}
