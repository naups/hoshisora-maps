pub mod chunk3d;
#[cfg(feature = "config")]
pub mod config;
pub mod live;
pub mod lod3d;
pub mod manifest;

pub use chunk3d::{
    AIR_MODEL_ID, AtlasModelsBin, BlockModelDef, FaceUv, FilteredChunkShell, FilteredSection,
    H3D1_MAGIC, H3D1_VERSION, HIDDEN_SOLID_MODEL_ID, HM2_FLAG_CUTOUT, HM2_FLAG_EMISSIVE,
    HM2_FLAG_LOD_QUAD, HM2_FLAG_WATER, HM2_FLOATS_PER_VERTEX, HM3D_MAGIC, HM3D_VERSION,
    HM3D_VERSION_V1, ModelCuboid, ModelTriangle, RenderPass,
};
#[cfg(feature = "config")]
pub use config::{AppConfig, MinecraftConfig, PrivacyConfig, RenderConfig, ServerConfig};
pub use live::{
    BrowserLiveEvent, BrowserPlayer, CompanionFrame, LivePlayer, MAX_COMPANION_FRAME_BYTES,
    SpawnPos, WorldBorderInfo, decode_companion_frame, encode_companion_frame,
};
pub use lod3d::{
    HLOD_MAGIC, HLOD_VERSION, LOD_AIR_IDX, LOD_FLAG_CUTOUT, LOD_FLAG_EMISSIVE, LOD_FLAG_OPAQUE,
    LOD_FLAG_WATER, LOD_HIDDEN_IDX, LOD_SECTION_XZ, LOD_SLICE_Y, LodMaterial, LodSection, LodSlice,
};
pub use manifest::{BlockAppearanceEntry, BlockAppearanceManifest, TintKind, VisualKind};

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("invalid magic header")]
    InvalidMagic,
    #[error("unsupported protocol version: {0}")]
    UnsupportedVersion(u8),
    #[error("unexpected end of buffer")]
    UnexpectedEof,
    #[error("frame or payload too large: {0} bytes")]
    TooLarge(usize),
    #[error("invalid data: {0}")]
    InvalidData(String),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[cfg(feature = "config")]
    #[error("toml error: {0}")]
    Toml(#[from] toml::de::Error),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(into = "String", try_from = "String")]
pub enum DimensionId {
    Overworld,
    TheNether,
    TheEnd,
    Custom(String),
}

impl DimensionId {
    #[must_use]
    pub fn as_id(&self) -> &str {
        match self {
            Self::Overworld => "minecraft:overworld",
            Self::TheNether => "minecraft:the_nether",
            Self::TheEnd => "minecraft:the_end",
            Self::Custom(s) => s.as_str(),
        }
    }

    #[must_use]
    pub fn slug(&self) -> String {
        match self {
            Self::Overworld => "overworld".to_string(),
            Self::TheNether => "the_nether".to_string(),
            Self::TheEnd => "the_end".to_string(),
            Self::Custom(s) => s.replace([':', '/'], "_"),
        }
    }

    #[must_use]
    pub fn from_str_loose(s: &str) -> Self {
        match s.trim() {
            "minecraft:overworld" | "overworld" => Self::Overworld,
            "minecraft:the_nether" | "the_nether" | "nether" | "DIM-1" => Self::TheNether,
            "minecraft:the_end" | "the_end" | "end" | "DIM1" => Self::TheEnd,
            other if other.contains(':') => Self::Custom(other.to_string()),
            other => Self::Custom(format!("minecraft:{other}")),
        }
    }

    #[must_use]
    pub fn wire_code(&self) -> u8 {
        match self {
            Self::Overworld => 0,
            Self::TheNether => 1,
            Self::TheEnd => 2,
            Self::Custom(_) => 255,
        }
    }

    #[must_use]
    pub fn from_wire_code(code: u8) -> Self {
        match code {
            0 => Self::Overworld,
            1 => Self::TheNether,
            2 => Self::TheEnd,
            _ => Self::Overworld,
        }
    }

    /// Resolves MC 26.2 `dimensions/<ns>/<path>/region` first, falling back to legacy folders.
    #[must_use]
    pub fn region_dir(&self, world_dir: &Path) -> PathBuf {
        let id = self.as_id();
        let (ns, path) = id.split_once(':').unwrap_or(("minecraft", id));
        let modern = world_dir
            .join("dimensions")
            .join(ns)
            .join(path)
            .join("region");
        if modern.exists() {
            return modern;
        }
        match self {
            Self::Overworld => world_dir.join("region"),
            Self::TheNether => world_dir.join("DIM-1").join("region"),
            Self::TheEnd => world_dir.join("DIM1").join("region"),
            Self::Custom(_) => modern,
        }
    }
}

impl From<DimensionId> for String {
    fn from(d: DimensionId) -> Self {
        d.as_id().to_string()
    }
}

impl TryFrom<String> for DimensionId {
    type Error = String;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        if s.trim().is_empty() {
            return Err("empty dimension id".to_string());
        }
        Ok(Self::from_str_loose(&s))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HiddenZone {
    pub dimension: DimensionId,
    pub min_x: i32,
    pub max_x: i32,
    pub min_z: i32,
    pub max_z: i32,
}

impl HiddenZone {
    #[must_use]
    pub fn contains(&self, dim: &DimensionId, x: i32, z: i32) -> bool {
        &self.dimension == dim
            && x >= self.min_x.min(self.max_x)
            && x <= self.min_x.max(self.max_x)
            && z >= self.min_z.min(self.max_z)
            && z <= self.min_z.max(self.max_z)
    }

    #[must_use]
    pub fn intersects_chunk(&self, dim: &DimensionId, cx: i32, cz: i32) -> bool {
        if &self.dimension != dim {
            return false;
        }
        let c_min_x = cx.saturating_mul(16);
        let c_max_x = c_min_x.saturating_add(15);
        let c_min_z = cz.saturating_mul(16);
        let c_max_z = c_min_z.saturating_add(15);
        c_max_x >= self.min_x.min(self.max_x)
            && c_min_x <= self.min_x.max(self.max_x)
            && c_max_z >= self.min_z.min(self.max_z)
            && c_min_z <= self.min_z.max(self.max_z)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PublicMarker {
    pub id: String,
    pub label: String,
    pub dimension: DimensionId,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    #[serde(default = "default_marker_kind")]
    pub kind: String,
    #[serde(default = "default_marker_category")]
    pub category: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
}

fn default_marker_kind() -> String {
    "pin".to_string()
}

fn default_marker_category() -> String {
    "general".to_string()
}

#[must_use]
pub fn sanitize_marker_color(raw: Option<&str>) -> Option<String> {
    let trimmed = raw?.trim();
    let hex = trimmed.strip_prefix('#')?;
    (hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| format!("#{}", hex.to_ascii_lowercase()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceHeightResponse {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiConfig {
    #[serde(default = "default_ui_title")]
    pub title: String,
    #[serde(default = "default_ui_3d_radius")]
    pub default_3d_radius: u8,
    #[serde(default = "default_ui_3d_lod")]
    pub default_3d_lod: String,
    #[serde(default = "default_ui_3d_quality")]
    pub default_3d_quality: String,
    #[serde(default = "default_ui_3d_camera")]
    pub default_3d_camera: String,
    #[serde(default = "default_ui_fly_speed")]
    pub default_fly_speed: f32,
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            title: default_ui_title(),
            default_3d_radius: default_ui_3d_radius(),
            default_3d_lod: default_ui_3d_lod(),
            default_3d_quality: default_ui_3d_quality(),
            default_3d_camera: default_ui_3d_camera(),
            default_fly_speed: default_ui_fly_speed(),
        }
    }
}

impl UiConfig {
    #[must_use]
    pub fn normalized(&self, max_3d_radius: u8) -> Self {
        let title = self.title.trim();
        let lod = self.default_3d_lod.trim();
        let quality = self.default_3d_quality.trim();
        let camera = self.default_3d_camera.trim();
        Self {
            title: if title.is_empty() {
                default_ui_title()
            } else {
                title.to_string()
            },
            default_3d_radius: self.default_3d_radius.clamp(1, max_3d_radius.max(1)),
            default_3d_lod: if matches!(lod, "off" | "near" | "med" | "far") {
                lod.to_string()
            } else {
                default_ui_3d_lod()
            },
            default_3d_quality: if matches!(quality, "low" | "balanced" | "ultra") {
                quality.to_string()
            } else {
                default_ui_3d_quality()
            },
            default_3d_camera: if matches!(camera, "orbit" | "invert" | "spectate") {
                camera.to_string()
            } else {
                default_ui_3d_camera()
            },
            default_fly_speed: if self.default_fly_speed.is_finite() {
                self.default_fly_speed.clamp(0.5, 3.0)
            } else {
                default_ui_fly_speed()
            },
        }
    }
}

fn default_ui_title() -> String {
    "Hoshisora".to_string()
}
fn default_ui_3d_radius() -> u8 {
    2
}
fn default_ui_3d_lod() -> String {
    "med".to_string()
}
fn default_ui_3d_quality() -> String {
    "balanced".to_string()
}
fn default_ui_3d_camera() -> String {
    "orbit".to_string()
}
fn default_ui_fly_speed() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimensionMeta {
    pub id: String,
    pub slug: String,
    pub name: String,
    pub has_nether_roof: bool,
    pub min_zoom: i8,
    pub max_zoom: i8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct AtlasMeta {
    #[serde(default)]
    pub atlas_width: u32,
    #[serde(default)]
    pub atlas_height: u32,
    #[serde(default)]
    pub tile_size: u32,
    #[serde(default)]
    pub cell_size: u32,
    #[serde(default)]
    pub gutter: u32,
    #[serde(default)]
    pub grid_cols: u32,
    #[serde(default)]
    pub grid_rows: u32,
    #[serde(default)]
    pub tile_count: u32,
    #[serde(default)]
    pub model_count: u32,
    #[serde(default)]
    pub state_count: u32,
    #[serde(default)]
    pub resolved_states: u32,
    #[serde(default)]
    pub resolved_percent: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapMetaResponse {
    pub version: String,
    pub base_path: String,
    pub dimensions: Vec<DimensionMeta>,
    pub spawn: SpawnPos,
    pub world_border: WorldBorderInfo,
    pub assets_revision: String,
    pub max_3d_chunk_radius: u8,
    #[serde(default)]
    pub enable_3d_lod: bool,
    #[serde(default)]
    pub max_3d_lod_level: u8,
    #[serde(default)]
    pub ui: UiConfig,
    #[serde(default)]
    pub atlas_meta: AtlasMeta,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimension_loose_and_slug() {
        assert_eq!(
            DimensionId::from_str_loose("overworld"),
            DimensionId::Overworld
        );
        assert_eq!(DimensionId::from_str_loose("DIM-1"), DimensionId::TheNether);
        assert_eq!(
            DimensionId::from_str_loose("minecraft:the_end"),
            DimensionId::TheEnd
        );
        assert_eq!(DimensionId::TheNether.slug(), "the_nether");
        assert_eq!(DimensionId::Custom("mod:sky".to_string()).slug(), "mod_sky");
    }

    #[test]
    fn hidden_zone_inclusive_bounds_and_chunk_intersection() {
        let z = HiddenZone {
            dimension: DimensionId::Overworld,
            min_x: 100,
            max_x: 120,
            min_z: -32,
            max_z: -16,
        };
        assert!(z.contains(&DimensionId::Overworld, 100, -32));
        assert!(z.contains(&DimensionId::Overworld, 120, -16));
        assert!(!z.contains(&DimensionId::Overworld, 121, -16));
        assert!(!z.contains(&DimensionId::TheNether, 110, -20));

        // Chunk (6, -2) covers x: 96..=111, z: -32..=-17
        assert!(z.intersects_chunk(&DimensionId::Overworld, 6, -2));
        // Chunk (5, -2) covers x: 80..=95
        assert!(!z.intersects_chunk(&DimensionId::Overworld, 5, -2));
    }

    #[test]
    fn map_meta_response_lod_defaults_and_roundtrip() {
        let legacy_json = r#"{
            "version":"0.1.0",
            "base_path":"/",
            "dimensions":[],
            "spawn":{"x":0,"y":64,"z":0},
            "world_border":{"center_x":0.0,"center_z":0.0,"size":1000.0},
            "assets_revision":"rev1",
            "max_3d_chunk_radius":4
        }"#;
        let legacy: MapMetaResponse = serde_json::from_str(legacy_json).unwrap();
        assert!(!legacy.enable_3d_lod);
        assert_eq!(legacy.max_3d_lod_level, 0);
        assert_eq!(legacy.ui, UiConfig::default());

        let with_lod = MapMetaResponse {
            enable_3d_lod: true,
            max_3d_lod_level: 3,
            ..legacy
        };
        let encoded = serde_json::to_string(&with_lod).unwrap();
        let decoded: MapMetaResponse = serde_json::from_str(&encoded).unwrap();
        assert!(decoded.enable_3d_lod);
        assert_eq!(decoded.max_3d_lod_level, 3);
        assert_eq!(decoded.ui, UiConfig::default());
    }

    #[test]
    fn marker_color_sanitization_and_ui_config_normalization() {
        assert_eq!(
            sanitize_marker_color(Some(" #38BDF8 ")),
            Some("#38bdf8".to_string())
        );
        assert_eq!(sanitize_marker_color(Some("38bdf8")), None);
        assert_eq!(sanitize_marker_color(Some("#12345g")), None);
        assert_eq!(sanitize_marker_color(None), None);

        let legacy_marker: PublicMarker = serde_json::from_str(
            r##"{"id":"s","label":"Spawn","dimension":"minecraft:overworld","x":0,"y":64,"z":0}"##,
        )
        .unwrap();
        assert_eq!(legacy_marker.kind, "pin");
        assert_eq!(legacy_marker.category, "general");
        assert_eq!(legacy_marker.color, None);

        let normalized = UiConfig {
            title: "  ".into(),
            default_3d_radius: 12,
            default_3d_lod: "bogus".into(),
            default_3d_quality: "ultra".into(),
            default_3d_camera: "nope".into(),
            default_fly_speed: 9.0,
        }
        .normalized(6);
        assert_eq!(normalized.title, "Hoshisora");
        assert_eq!(normalized.default_3d_radius, 6);
        assert_eq!(normalized.default_3d_lod, "med");
        assert_eq!(normalized.default_3d_quality, "ultra");
        assert_eq!(normalized.default_3d_camera, "orbit");
        assert_eq!(normalized.default_fly_speed, 3.0);

        let surf = SurfaceHeightResponse {
            x: 10,
            y: 65,
            z: -20,
        };
        let sjson = serde_json::to_string(&surf).unwrap();
        assert_eq!(
            serde_json::from_str::<SurfaceHeightResponse>(&sjson).unwrap(),
            surf
        );
    }
}
