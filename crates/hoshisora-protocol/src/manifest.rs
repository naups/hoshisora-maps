use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualKind {
    PolymerBlock,
    DisplayEntity,
    Vanilla,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TintKind {
    #[default]
    None,
    Grass,
    Foliage,
    DryFoliage,
    Water,
    Constant(u32),
}

impl Serialize for TintKind {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::None => serializer.serialize_str("none"),
            Self::Grass => serializer.serialize_str("grass"),
            Self::Foliage => serializer.serialize_str("foliage"),
            Self::DryFoliage => serializer.serialize_str("dry_foliage"),
            Self::Water => serializer.serialize_str("water"),
            Self::Constant(rgb) => serializer.serialize_str(&format!("constant:#{:06X}", rgb & 0xFFFFFF)),
        }
    }
}

impl<'de> Deserialize<'de> for TintKind {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        match s.as_str() {
            "none" | "" => Ok(Self::None),
            "grass" => Ok(Self::Grass),
            "foliage" => Ok(Self::Foliage),
            "dry_foliage" => Ok(Self::DryFoliage),
            "water" => Ok(Self::Water),
            other => {
                if let Some(hex) = other.strip_prefix("constant:#") {
                    u32::from_str_radix(hex, 16)
                        .map(|v| Self::Constant(v & 0xFFFFFF))
                        .map_err(serde::de::Error::custom)
                } else {
                    Err(serde::de::Error::custom(format!("unknown tint kind: {other}")))
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockAppearanceEntry {
    pub visual_kind: VisualKind,
    #[serde(default)]
    pub client_blockstate: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub textures: BTreeMap<String, String>,
    #[serde(default)]
    pub tint: TintKind,
    #[serde(default)]
    pub light_emission: u8,
    #[serde(default = "default_true")]
    pub opaque: bool,
    #[serde(default)]
    pub waterlogged: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockAppearanceManifest {
    pub schema_version: u32,
    pub mc_version: String,
    pub generated_at: u64,
    pub blocks: BTreeMap<String, BlockAppearanceEntry>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_json_roundtrip_and_constant_tint() {
        let mut blocks = BTreeMap::new();
        let mut textures = BTreeMap::new();
        textures.insert("top".into(), "farmersdelight:block/stove_top_on".into());
        blocks.insert(
            "farmersdelight:stove[facing=north,lit=true]".into(),
            BlockAppearanceEntry {
                visual_kind: VisualKind::PolymerBlock,
                client_blockstate: Some("minecraft:bricks".into()),
                model_id: Some("farmersdelight:block/stove_on".into()),
                textures,
                tint: TintKind::Constant(0xFFAA33),
                light_emission: 13,
                opaque: true,
                waterlogged: false,
            },
        );
        let manifest = BlockAppearanceManifest {
            schema_version: 1,
            mc_version: "26.2".into(),
            generated_at: 1_796_130_000,
            blocks,
        };
        let json = serde_json::to_string(&manifest).unwrap();
        assert!(json.contains("\"constant:#FFAA33\""));
        let decoded: BlockAppearanceManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, manifest);
    }
}
