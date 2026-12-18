use crate::AnvilError;
use serde::Deserialize;
use std::collections::BTreeMap;

const BLOCKS_PER_SECTION: usize = 4096;
const BIOMES_PER_SECTION: usize = 64;
const COLUMNS_PER_CHUNK: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockStateRef {
    pub name: String,
    pub properties: BTreeMap<String, String>,
}

impl BlockStateRef {
    #[must_use]
    pub fn canonical_key(&self) -> String {
        if self.properties.is_empty() {
            return self.name.clone();
        }
        let mut out = String::with_capacity(self.name.len() + self.properties.len() * 16 + 2);
        out.push_str(&self.name);
        out.push('[');
        for (i, (k, v)) in self.properties.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(k);
            out.push('=');
            out.push_str(v);
        }
        out.push(']');
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkSection {
    pub y: i8,
    pub block_palette: Vec<BlockStateRef>,
    /// 4096 palette indices ordered `(ly << 8) | (lz << 4) | lx`, or empty if section has no `block_states`.
    pub block_indices: Vec<u16>,
    pub biome_palette: Vec<String>,
    /// 64 biome palette indices ordered `(by << 4) | (bz << 2) | bx` (4x4x4 cells), or empty if absent.
    pub biome_indices: Vec<u16>,
    /// Optional 2048-byte nibble array (`4 bits` per block, `(ly << 8) | (lz << 4) | lx`).
    pub sky_light: Option<Vec<u8>>,
    /// Optional 2048-byte nibble array (`4 bits` per block, `(ly << 8) | (lz << 4) | lx`).
    pub block_light: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Heightmaps {
    pub world_surface: Option<Vec<u16>>,
    pub motion_blocking: Option<Vec<u16>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkData {
    pub data_version: i32,
    pub x_pos: i32,
    pub y_pos: i32,
    pub z_pos: i32,
    pub status: String,
    pub sections: Vec<ChunkSection>,
    pub heightmaps: Option<Heightmaps>,
}

#[derive(Deserialize)]
struct RawChunk {
    #[serde(rename = "DataVersion")]
    data_version: i32,
    #[serde(rename = "xPos")]
    x_pos: i32,
    #[serde(rename = "yPos", default)]
    y_pos: i32,
    #[serde(rename = "zPos")]
    z_pos: i32,
    #[serde(rename = "Status", default)]
    status: String,
    #[serde(default)]
    sections: Vec<RawSection>,
    #[serde(rename = "Heightmaps", default)]
    heightmaps: Option<RawHeightmaps>,
}

#[derive(Deserialize)]
struct RawSection {
    #[serde(rename = "Y")]
    y: i8,
    #[serde(default)]
    block_states: Option<RawBlockStates>,
    #[serde(default)]
    biomes: Option<RawBiomes>,
    #[serde(rename = "SkyLight", default)]
    sky_light: Option<fastnbt::ByteArray>,
    #[serde(rename = "BlockLight", default)]
    block_light: Option<fastnbt::ByteArray>,
}

#[derive(Deserialize)]
struct RawBlockStates {
    #[serde(default)]
    palette: Vec<RawBlockStateEntry>,
    #[serde(default)]
    data: Option<fastnbt::LongArray>,
}

struct RawBlockStateEntry {
    name: String,
    properties: BTreeMap<String, String>,
}

impl<'de> Deserialize<'de> for RawBlockStateEntry {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct EntryVisitor;

        impl<'de> serde::de::Visitor<'de> for EntryVisitor {
            type Value = RawBlockStateEntry;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a block state string or compound")
            }

            // MC 26.3+ homogeneous TAG_List<TAG_String> palette entry (e.g. "minecraft:air")
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(RawBlockStateEntry {
                    name: v.to_owned(),
                    properties: BTreeMap::new(),
                })
            }

            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(RawBlockStateEntry {
                    name: v,
                    properties: BTreeMap::new(),
                })
            }

            // Supports legacy {"Name","Properties"} and MC 26.3+ {"id","properties"} / {"":"..."}
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut name: Option<String> = None;
                let mut properties: BTreeMap<String, String> = BTreeMap::new();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "Name" | "id" | "" => {
                            name = Some(map.next_value()?);
                        }
                        "Properties" | "properties" => {
                            properties = map.next_value()?;
                        }
                        _ => {
                            let _: serde::de::IgnoredAny = map.next_value()?;
                        }
                    }
                }
                let name = name.ok_or_else(|| serde::de::Error::missing_field("Name"))?;
                Ok(RawBlockStateEntry { name, properties })
            }
        }

        deserializer.deserialize_any(EntryVisitor)
    }
}

#[derive(Deserialize)]
struct RawBiomes {
    #[serde(default)]
    palette: Vec<String>,
    #[serde(default)]
    data: Option<fastnbt::LongArray>,
}

#[derive(Deserialize)]
struct RawHeightmaps {
    #[serde(rename = "WORLD_SURFACE", default)]
    world_surface: Option<fastnbt::LongArray>,
    #[serde(rename = "MOTION_BLOCKING", default)]
    motion_blocking: Option<fastnbt::LongArray>,
}

#[inline]
fn ceil_log2(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        (usize::BITS - (n - 1).leading_zeros()) as usize
    }
}

/// Unpacks MC 1.16+ non-spanning bit-packed `u64` words (`floor(64 / bits)` entries per word).
#[must_use]
pub fn unpack_non_spanning(longs: &[i64], count: usize, bits: usize) -> Vec<u16> {
    if count == 0 || bits == 0 || bits > 16 {
        return vec![0; count];
    }
    let per_long = 64 / bits;
    let mask = (1u64 << bits) - 1;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let word = longs.get(i / per_long).copied().unwrap_or(0) as u64;
        let shift = (i % per_long) * bits;
        out.push(((word >> shift) & mask) as u16);
    }
    out
}

fn decode_paletted(
    palette_len: usize,
    data: Option<fastnbt::LongArray>,
    count: usize,
    min_bits: usize,
    kind: &str,
) -> Result<Vec<u16>, AnvilError> {
    if palette_len == 0 {
        return Ok(Vec::new());
    }
    if palette_len == 1 {
        return Ok(vec![0; count]);
    }
    let Some(longs) = data else {
        return Err(AnvilError::InvalidChunkData(format!(
            "missing {kind} data array for palette of length {palette_len}"
        )));
    };
    let bits = ceil_log2(palette_len).max(min_bits);
    let per_long = 64 / bits;
    let needed_longs = count.div_ceil(per_long);
    if longs.len() < needed_longs {
        return Err(AnvilError::InvalidChunkData(format!(
            "{kind} data too short: got {} longs, expected at least {needed_longs} (bits={bits})",
            longs.len()
        )));
    }
    let indices = unpack_non_spanning(&longs, count, bits);
    if let Some(&bad) = indices.iter().find(|&&idx| idx as usize >= palette_len) {
        return Err(AnvilError::InvalidChunkData(format!(
            "{kind} palette index {bad} out of bounds (palette len {palette_len})"
        )));
    }
    Ok(indices)
}

fn unpack_heightmap(longs: &[i64]) -> Vec<u16> {
    if longs.is_empty() {
        return Vec::new();
    }
    let bits = (1..=16)
        .find(|&b| COLUMNS_PER_CHUNK.div_ceil(64 / b) == longs.len())
        .unwrap_or(9);
    unpack_non_spanning(longs, COLUMNS_PER_CHUNK, bits)
}

#[inline]
fn byte_array_to_u8(arr: fastnbt::ByteArray) -> Vec<u8> {
    arr.into_inner().into_iter().map(|b| b as u8).collect()
}

#[inline]
fn nibble_at(arr: &[u8], idx: usize) -> u8 {
    arr.get(idx / 2)
        .map_or(0, |&b| (b >> ((idx & 1) * 4)) & 0x0F)
}

impl ChunkData {
    pub fn from_nbt_bytes(bytes: &[u8]) -> Result<Self, AnvilError> {
        let raw: RawChunk =
            fastnbt::from_bytes(bytes).map_err(|e| AnvilError::Nbt(e.to_string()))?;

        let mut sections = Vec::with_capacity(raw.sections.len());
        for sec in raw.sections {
            let (block_palette, block_indices) = match sec.block_states {
                Some(bs) => {
                    let palette: Vec<BlockStateRef> = bs
                        .palette
                        .into_iter()
                        .map(|e| BlockStateRef {
                            name: e.name,
                            properties: e.properties,
                        })
                        .collect();
                    let indices = decode_paletted(
                        palette.len(),
                        bs.data,
                        BLOCKS_PER_SECTION,
                        4,
                        "block_states",
                    )?;
                    (palette, indices)
                }
                None => (Vec::new(), Vec::new()),
            };

            let (biome_palette, biome_indices) = match sec.biomes {
                Some(bm) => {
                    let indices = decode_paletted(
                        bm.palette.len(),
                        bm.data,
                        BIOMES_PER_SECTION,
                        1,
                        "biomes",
                    )?;
                    (bm.palette, indices)
                }
                None => (Vec::new(), Vec::new()),
            };

            sections.push(ChunkSection {
                y: sec.y,
                block_palette,
                block_indices,
                biome_palette,
                biome_indices,
                sky_light: sec.sky_light.map(byte_array_to_u8),
                block_light: sec.block_light.map(byte_array_to_u8),
            });
        }

        let heightmaps = raw.heightmaps.map(|hm| Heightmaps {
            world_surface: hm.world_surface.map(|la| unpack_heightmap(&la)),
            motion_blocking: hm.motion_blocking.map(|la| unpack_heightmap(&la)),
        });

        Ok(Self {
            data_version: raw.data_version,
            x_pos: raw.x_pos,
            y_pos: raw.y_pos,
            z_pos: raw.z_pos,
            status: raw.status,
            sections,
            heightmaps,
        })
    }

    #[must_use]
    pub fn is_full(&self) -> bool {
        matches!(self.status.as_str(), "minecraft:full" | "full")
    }

    #[must_use]
    pub fn section_at(&self, sy: i8) -> Option<&ChunkSection> {
        self.sections.iter().find(|s| s.y == sy)
    }

    #[must_use]
    pub fn block_at(&self, lx: usize, y: i32, lz: usize) -> Option<&BlockStateRef> {
        if lx >= 16 || lz >= 16 {
            return None;
        }
        let sy = i8::try_from(y.div_euclid(16)).ok()?;
        let ly = y.rem_euclid(16) as usize;
        let sec = self.section_at(sy)?;
        let idx = (ly << 8) | (lz << 4) | lx;
        let pal_idx = *sec.block_indices.get(idx)? as usize;
        sec.block_palette.get(pal_idx)
    }

    #[must_use]
    pub fn biome_at(&self, lx: usize, y: i32, lz: usize) -> Option<&str> {
        if lx >= 16 || lz >= 16 {
            return None;
        }
        let sy = i8::try_from(y.div_euclid(16)).ok()?;
        let ly = y.rem_euclid(16) as usize;
        let sec = self.section_at(sy)?;
        let idx = ((ly >> 2) << 4) | ((lz >> 2) << 2) | (lx >> 2);
        let pal_idx = *sec.biome_indices.get(idx)? as usize;
        sec.biome_palette.get(pal_idx).map(String::as_str)
    }

    #[must_use]
    pub fn sky_light_at(&self, lx: usize, y: i32, lz: usize) -> u8 {
        if lx >= 16 || lz >= 16 {
            return 0;
        }
        let Ok(sy) = i8::try_from(y.div_euclid(16)) else {
            return if y > 0 { 15 } else { 0 };
        };
        let ly = y.rem_euclid(16) as usize;
        if let Some(arr) = self.section_at(sy).and_then(|s| s.sky_light.as_deref()) {
            return nibble_at(arr, (ly << 8) | (lz << 4) | lx);
        }
        // Sections strictly above the highest stored SkyLight section are open sky (15);
        // omitted sections below it are dark (0).
        let sky_limit = self
            .sections
            .iter()
            .filter(|s| s.sky_light.is_some())
            .map(|s| s.y)
            .max()
            .or_else(|| self.sections.iter().map(|s| s.y).max());
        if sky_limit.is_some_and(|max_y| sy > max_y) {
            15
        } else {
            0
        }
    }

    #[must_use]
    pub fn block_light_at(&self, lx: usize, y: i32, lz: usize) -> u8 {
        if lx >= 16 || lz >= 16 {
            return 0;
        }
        let Ok(sy) = i8::try_from(y.div_euclid(16)) else {
            return 0;
        };
        let ly = y.rem_euclid(16) as usize;
        let idx = (ly << 8) | (lz << 4) | lx;
        self.section_at(sy)
            .and_then(|s| s.block_light.as_deref())
            .map_or(0, |arr| nibble_at(arr, idx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fastnbt::{ByteArray, LongArray};
    use serde::Serialize;

    #[derive(Serialize)]
    struct TestChunk {
        #[serde(rename = "DataVersion")]
        data_version: i32,
        #[serde(rename = "xPos")]
        x_pos: i32,
        #[serde(rename = "yPos")]
        y_pos: i32,
        #[serde(rename = "zPos")]
        z_pos: i32,
        #[serde(rename = "Status")]
        status: String,
        sections: Vec<TestSection>,
        #[serde(rename = "Heightmaps", skip_serializing_if = "Option::is_none")]
        heightmaps: Option<TestHeightmaps>,
    }

    #[derive(Serialize)]
    struct TestSection {
        #[serde(rename = "Y")]
        y: i8,
        #[serde(skip_serializing_if = "Option::is_none")]
        block_states: Option<TestBlockStates>,
        #[serde(skip_serializing_if = "Option::is_none")]
        biomes: Option<TestBiomes>,
        #[serde(rename = "SkyLight", skip_serializing_if = "Option::is_none")]
        sky_light: Option<ByteArray>,
        #[serde(rename = "BlockLight", skip_serializing_if = "Option::is_none")]
        block_light: Option<ByteArray>,
    }

    #[derive(Serialize)]
    struct TestBlockStates {
        palette: Vec<TestBlockStateEntry>,
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<LongArray>,
    }

    #[derive(Serialize)]
    struct TestBlockStateEntry {
        #[serde(rename = "Name")]
        name: String,
        #[serde(rename = "Properties", skip_serializing_if = "BTreeMap::is_empty")]
        properties: BTreeMap<String, String>,
    }

    #[derive(Serialize)]
    struct TestBiomes {
        palette: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<LongArray>,
    }

    #[derive(Serialize)]
    struct TestHeightmaps {
        #[serde(rename = "WORLD_SURFACE", skip_serializing_if = "Option::is_none")]
        world_surface: Option<LongArray>,
    }

    fn pack_non_spanning_padded(values: &[u16], bits: usize) -> Vec<i64> {
        let per_long = 64 / bits;
        let used_bits = per_long * bits;
        let padding_mask = if used_bits < 64 {
            !0u64 << used_bits
        } else {
            0
        };
        let mut longs = vec![padding_mask; values.len().div_ceil(per_long)];
        let mask = (1u64 << bits) - 1;
        for (i, &val) in values.iter().enumerate() {
            let shift = (i % per_long) * bits;
            longs[i / per_long] |= (u64::from(val) & mask) << shift;
        }
        longs.into_iter().map(|w| w as i64).collect()
    }

    #[test]
    fn unpack_non_spanning_skips_u64_padding_for_all_widths() {
        for bits in [4usize, 5, 6, 7, 8, 9, 12] {
            let count = if bits == 9 { 256 } else { 4096 };
            let max_val = ((1u32 << bits) - 1) as u16;
            let expected: Vec<u16> = (0..count)
                .map(|i| ((i * 73 + bits * 17) as u16) & max_val)
                .collect();
            let packed = pack_non_spanning_padded(&expected, bits);
            let actual = unpack_non_spanning(&packed, count, bits);
            assert_eq!(actual, expected, "mismatch for bits={bits}");
        }
    }

    #[test]
    fn block_state_canonical_key_sorts_properties() {
        let plain = BlockStateRef {
            name: "minecraft:stone".into(),
            properties: BTreeMap::new(),
        };
        assert_eq!(plain.canonical_key(), "minecraft:stone");

        let mut props = BTreeMap::new();
        props.insert("lit".into(), "true".into());
        props.insert("facing".into(), "north".into());
        let stove = BlockStateRef {
            name: "farmersdelight:stove".into(),
            properties: props,
        };
        assert_eq!(
            stove.canonical_key(),
            "farmersdelight:stove[facing=north,lit=true]"
        );
    }

    #[test]
    fn parses_chunk_palettes_lights_and_status() {
        let palette: Vec<TestBlockStateEntry> = (0..17)
            .map(|i| TestBlockStateEntry {
                name: format!("minecraft:block_{i}"),
                properties: BTreeMap::new(),
            })
            .collect();
        let mut block_vals = vec![0u16; BLOCKS_PER_SECTION];
        let target_idx = (15usize << 8) | (2usize << 4) | 3usize;
        block_vals[target_idx] = 16; // requires 5 bits!

        let biome_vals: Vec<u16> = (0..BIOMES_PER_SECTION).map(|i| (i % 3) as u16).collect();
        let mut sky = vec![0i8; 2048];
        // Even nibble at idx=0 -> low nibble 0xA, odd nibble at idx=1 -> high nibble 0x5
        sky[0] = 0x5Au8 as i8;
        let mut blk_light = vec![0i8; 2048];
        blk_light[target_idx / 2] = (13u8 << ((target_idx & 1) * 4)) as i8;

        let ws_vals: Vec<u16> = (0..COLUMNS_PER_CHUNK).map(|i| (64 + i % 20) as u16).collect();

        let nbt = fastnbt::to_bytes(&TestChunk {
            data_version: 4554,
            x_pos: -2,
            y_pos: -4,
            z_pos: 5,
            status: "minecraft:full".into(),
            sections: vec![
                TestSection {
                    y: -4,
                    block_states: Some(TestBlockStates {
                        palette: vec![TestBlockStateEntry {
                            name: "minecraft:bedrock".into(),
                            properties: BTreeMap::new(),
                        }],
                        data: None,
                    }),
                    biomes: Some(TestBiomes {
                        palette: vec!["minecraft:deep_dark".into()],
                        data: None,
                    }),
                    sky_light: None,
                    block_light: None,
                },
                TestSection {
                    y: -1,
                    block_states: Some(TestBlockStates {
                        palette,
                        data: Some(LongArray::new(pack_non_spanning_padded(&block_vals, 5))),
                    }),
                    biomes: Some(TestBiomes {
                        palette: vec![
                            "minecraft:plains".into(),
                            "minecraft:forest".into(),
                            "minecraft:ocean".into(),
                        ],
                        data: Some(LongArray::new(pack_non_spanning_padded(&biome_vals, 2))),
                    }),
                    sky_light: Some(ByteArray::new(sky)),
                    block_light: Some(ByteArray::new(blk_light)),
                },
                TestSection {
                    y: 0,
                    block_states: Some(TestBlockStates {
                        palette: vec![TestBlockStateEntry {
                            name: "minecraft:air".into(),
                            properties: BTreeMap::new(),
                        }],
                        data: None,
                    }),
                    biomes: None,
                    sky_light: None,
                    block_light: None,
                },
            ],
            heightmaps: Some(TestHeightmaps {
                world_surface: Some(LongArray::new(pack_non_spanning_padded(&ws_vals, 9))),
            }),
        })
        .unwrap();

        let chunk = ChunkData::from_nbt_bytes(&nbt).unwrap();
        assert_eq!(chunk.data_version, 4554);
        assert!(chunk.is_full());
        assert_eq!(chunk.block_at(0, -64, 0).unwrap().name, "minecraft:bedrock");
        assert_eq!(chunk.biome_at(5, -60, 7), Some("minecraft:deep_dark"));
        assert_eq!(chunk.block_at(3, -1, 2).unwrap().name, "minecraft:block_16");
        assert_eq!(chunk.block_at(0, -16, 0).unwrap().name, "minecraft:block_0");
        assert_eq!(chunk.biome_at(4, -16, 0), Some("minecraft:forest"));
        assert_eq!(chunk.sky_light_at(0, -16, 0), 10);
        assert_eq!(chunk.sky_light_at(1, -16, 0), 5);
        assert_eq!(chunk.sky_light_at(0, -64, 0), 0); // below SkyLight section -> 0
        assert_eq!(chunk.sky_light_at(0, 5, 0), 15); // above max SkyLight section (-1) -> 15
        assert_eq!(chunk.sky_light_at(0, 320, 0), 15); // above max section -> 15
        assert_eq!(chunk.block_light_at(3, -1, 2), 13);
        assert_eq!(
            chunk.heightmaps.as_ref().unwrap().world_surface.as_ref().unwrap()[0],
            64
        );
    }

    #[test]
    fn non_full_status_is_reported() {
        let nbt = fastnbt::to_bytes(&TestChunk {
            data_version: 4903,
            x_pos: 0,
            y_pos: -4,
            z_pos: 0,
            status: "minecraft:features".into(),
            sections: Vec::new(),
            heightmaps: None,
        })
        .unwrap();
        let chunk = ChunkData::from_nbt_bytes(&nbt).unwrap();
        assert!(!chunk.is_full());

        let legacy_nbt = fastnbt::to_bytes(&TestChunk {
            data_version: 4554,
            x_pos: 0,
            y_pos: -4,
            z_pos: 0,
            status: "full".into(),
            sections: Vec::new(),
            heightmaps: None,
        })
        .unwrap();
        let legacy = ChunkData::from_nbt_bytes(&legacy_nbt).unwrap();
        assert!(legacy.is_full());
    }

    #[test]
    fn parses_mc_26_3_string_and_mixed_id_palettes() {
        use std::collections::HashMap;
        use fastnbt::Value;

        // Section 0: homogeneous TAG_List<TAG_String> palette
        let mut sec0 = HashMap::new();
        sec0.insert("Y".to_string(), Value::Byte(0));
        let mut bs0 = HashMap::new();
        bs0.insert(
            "palette".to_string(),
            Value::List(vec![Value::String("minecraft:air".into())]),
        );
        sec0.insert("block_states".to_string(), Value::Compound(bs0));

        // Section 1: heterogeneous TAG_List<TAG_Compound> with {"":"..."} and {"id":"...","properties":{...}}
        let mut sec1 = HashMap::new();
        sec1.insert("Y".to_string(), Value::Byte(1));
        let mut wrapped_str = HashMap::new();
        wrapped_str.insert(String::new(), Value::String("minecraft:stone".into()));
        let mut props = HashMap::new();
        props.insert("facing".to_string(), Value::String("south".into()));
        props.insert("waterlogged".to_string(), Value::String("false".into()));
        let mut with_props = HashMap::new();
        with_props.insert(
            "id".to_string(),
            Value::String("minecraft:oak_stairs".into()),
        );
        with_props.insert("properties".to_string(), Value::Compound(props));

        let mut indices = vec![0u16; BLOCKS_PER_SECTION];
        indices[1] = 1;
        let mut bs1 = HashMap::new();
        bs1.insert(
            "palette".to_string(),
            Value::List(vec![
                Value::Compound(wrapped_str),
                Value::Compound(with_props),
            ]),
        );
        bs1.insert(
            "data".to_string(),
            Value::LongArray(LongArray::new(pack_non_spanning_padded(&indices, 4))),
        );
        sec1.insert("block_states".to_string(), Value::Compound(bs1));

        let mut root = HashMap::new();
        root.insert("DataVersion".to_string(), Value::Int(5023));
        root.insert("xPos".to_string(), Value::Int(0));
        root.insert("yPos".to_string(), Value::Int(0));
        root.insert("zPos".to_string(), Value::Int(0));
        root.insert("Status".to_string(), Value::String("minecraft:full".into()));
        root.insert(
            "sections".to_string(),
            Value::List(vec![Value::Compound(sec0), Value::Compound(sec1)]),
        );

        let nbt = fastnbt::to_bytes(&Value::Compound(root)).unwrap();
        let chunk = ChunkData::from_nbt_bytes(&nbt).unwrap();
        assert_eq!(chunk.data_version, 5023);
        assert_eq!(chunk.block_at(0, 0, 0).unwrap().name, "minecraft:air");
        assert_eq!(chunk.block_at(0, 16, 0).unwrap().name, "minecraft:stone");
        assert_eq!(
            chunk.block_at(1, 16, 0).unwrap().canonical_key(),
            "minecraft:oak_stairs[facing=south,waterlogged=false]"
        );
    }
}
