use crate::ProtocolError;
use crate::chunk3d::{pack_indices, unpack_indices};
use serde::{Deserialize, Serialize};

pub const HLOD_MAGIC: [u8; 4] = *b"HLOD";
pub const HLOD_VERSION: u8 = 2;
pub const LOD_SECTION_XZ: usize = 32;
pub const LOD_SLICE_Y: usize = 16;
pub const LOD_AIR_IDX: u16 = 0;
pub const LOD_HIDDEN_IDX: u16 = 1;
pub const LOD_FLAG_OPAQUE: u8 = 1;
pub const LOD_FLAG_WATER: u8 = 2;
pub const LOD_FLAG_CUTOUT: u8 = 4;
pub const LOD_FLAG_EMISSIVE: u8 = 8;

const SLICE_VOXELS: usize = LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y;
const HEIGHT_NIBBLE_BYTES: usize = SLICE_VOXELS / 2;
// 12-bit packing caps total palette entries (2 reserved + materials) at 4096.
const MAX_LOD_MATERIALS: usize = 4094;
const HEADER_LEN: usize = 18;
const MATERIAL_BYTES: usize = 8;
const SLICE_HEADER_LEN: usize = 4;
const SLICE_FLAG_LIGHT: u8 = 1;
const SLICE_FLAG_HEIGHTS: u8 = 2;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LodMaterial {
    pub top_rgb: [u8; 3],
    pub side_rgb: [u8; 3],
    pub alpha: u8,
    pub flags: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LodSlice {
    pub slice_y: i16,
    /// `0` or `16_384` entries ordered `y * 1024 + z * 32 + x`.
    pub voxel_indices: Vec<u16>,
    /// `0` or `16_384` entries packed `(sky << 4) | block`.
    pub light: Vec<u8>,
    /// `0` or `16_384` entries in `0..=15` recording highest occupied sub-layer `dy`.
    #[serde(default)]
    pub top_heights: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LodSection {
    pub level: u8,
    pub sx: i32,
    pub sz: i32,
    pub materials: Vec<LodMaterial>,
    pub slices: Vec<LodSlice>,
}

fn bits_for_lod_palette(palette_len: usize) -> u8 {
    match palette_len {
        0..=1 => 0,
        2..=16 => 4,
        17..=32 => 5,
        33..=64 => 6,
        65..=256 => 8,
        257..=1024 => 10,
        _ => 12,
    }
}

impl LodSection {
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        if self.materials.len() > MAX_LOD_MATERIALS {
            return Err(ProtocolError::TooLarge(self.materials.len()));
        }
        let mat_count = self.materials.len() as u16;
        let slice_count = u16::try_from(self.slices.len())
            .map_err(|_| ProtocolError::TooLarge(self.slices.len()))?;
        let palette_total = self.materials.len() + 2;

        let mut out = Vec::with_capacity(
            HEADER_LEN + self.materials.len() * MATERIAL_BYTES + self.slices.len() * 64,
        );
        out.extend_from_slice(&HLOD_MAGIC);
        out.push(HLOD_VERSION);
        out.push(self.level);
        out.extend_from_slice(&self.sx.to_le_bytes());
        out.extend_from_slice(&self.sz.to_le_bytes());
        out.extend_from_slice(&mat_count.to_le_bytes());
        out.extend_from_slice(&slice_count.to_le_bytes());

        for mat in &self.materials {
            out.extend_from_slice(&mat.top_rgb);
            out.extend_from_slice(&mat.side_rgb);
            out.push(mat.alpha);
            out.push(mat.flags);
        }

        for slice in &self.slices {
            if !slice.voxel_indices.is_empty() && slice.voxel_indices.len() != SLICE_VOXELS {
                return Err(ProtocolError::InvalidData(format!(
                    "lod slice voxel_indices must be 0 or {SLICE_VOXELS}"
                )));
            }
            if !slice.light.is_empty() && slice.light.len() != SLICE_VOXELS {
                return Err(ProtocolError::InvalidData(format!(
                    "lod slice light must be 0 or {SLICE_VOXELS}"
                )));
            }
            if !slice.top_heights.is_empty() && slice.top_heights.len() != SLICE_VOXELS {
                return Err(ProtocolError::InvalidData(format!(
                    "lod slice top_heights must be 0 or {SLICE_VOXELS}"
                )));
            }
            for &h in &slice.top_heights {
                if h > 15 {
                    return Err(ProtocolError::InvalidData(format!(
                        "lod top_height {h} exceeds 15"
                    )));
                }
            }
            for &idx in &slice.voxel_indices {
                if usize::from(idx) >= palette_total {
                    return Err(ProtocolError::InvalidData(format!(
                        "lod voxel index {idx} out of bounds for {} materials",
                        self.materials.len()
                    )));
                }
            }

            let bits = if slice.voxel_indices.is_empty() {
                0
            } else {
                bits_for_lod_palette(palette_total)
            };
            let flags = (if slice.light.is_empty() {
                0
            } else {
                SLICE_FLAG_LIGHT
            }) | (if slice.top_heights.is_empty() {
                0
            } else {
                SLICE_FLAG_HEIGHTS
            });

            out.extend_from_slice(&slice.slice_y.to_le_bytes());
            out.push(bits);
            out.push(flags);
            if bits != 0 {
                out.extend_from_slice(&pack_indices(&slice.voxel_indices, bits));
            }
            if !slice.light.is_empty() {
                out.extend_from_slice(&slice.light);
            }
            if !slice.top_heights.is_empty() {
                for pair in slice.top_heights.chunks_exact(2) {
                    out.push((pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4));
                }
            }
        }

        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < 4 {
            return Err(ProtocolError::UnexpectedEof);
        }
        if buf[0..4] != HLOD_MAGIC {
            return Err(ProtocolError::InvalidMagic);
        }
        if buf.len() < 5 {
            return Err(ProtocolError::UnexpectedEof);
        }
        if buf[4] != HLOD_VERSION {
            return Err(ProtocolError::UnsupportedVersion(buf[4]));
        }
        if buf.len() < HEADER_LEN {
            return Err(ProtocolError::UnexpectedEof);
        }

        let level = buf[5];
        let sx = i32::from_le_bytes(buf[6..10].try_into().unwrap());
        let sz = i32::from_le_bytes(buf[10..14].try_into().unwrap());
        let mat_count = usize::from(u16::from_le_bytes(buf[14..16].try_into().unwrap()));
        let slice_count = usize::from(u16::from_le_bytes(buf[16..18].try_into().unwrap()));
        if mat_count > MAX_LOD_MATERIALS {
            return Err(ProtocolError::TooLarge(mat_count));
        }

        let mut pos = HEADER_LEN;
        if buf.len() - pos < mat_count * MATERIAL_BYTES {
            return Err(ProtocolError::UnexpectedEof);
        }

        let mut materials = Vec::with_capacity(mat_count);
        for _ in 0..mat_count {
            materials.push(LodMaterial {
                top_rgb: [buf[pos], buf[pos + 1], buf[pos + 2]],
                side_rgb: [buf[pos + 3], buf[pos + 4], buf[pos + 5]],
                alpha: buf[pos + 6],
                flags: buf[pos + 7],
            });
            pos += MATERIAL_BYTES;
        }

        if buf.len() - pos < slice_count * SLICE_HEADER_LEN {
            return Err(ProtocolError::UnexpectedEof);
        }

        let palette_total = mat_count + 2;
        let mut slices = Vec::with_capacity(slice_count);
        for _ in 0..slice_count {
            if buf.len() - pos < SLICE_HEADER_LEN {
                return Err(ProtocolError::UnexpectedEof);
            }
            let slice_y = i16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap());
            let bits = buf[pos + 2];
            let flags = buf[pos + 3];
            pos += SLICE_HEADER_LEN;

            if !matches!(bits, 0 | 4 | 5 | 6 | 8 | 10 | 12) {
                return Err(ProtocolError::InvalidData(format!(
                    "invalid lod bit width {bits}"
                )));
            }

            let voxel_indices = if bits == 0 {
                Vec::new()
            } else {
                let packed_len = (SLICE_VOXELS * usize::from(bits)) / 8;
                if buf.len() - pos < packed_len {
                    return Err(ProtocolError::UnexpectedEof);
                }
                let indices = unpack_indices(&buf[pos..pos + packed_len], SLICE_VOXELS, bits)?;
                pos += packed_len;
                for &idx in &indices {
                    if usize::from(idx) >= palette_total {
                        return Err(ProtocolError::InvalidData(format!(
                            "lod voxel index {idx} out of bounds for {mat_count} materials"
                        )));
                    }
                }
                indices
            };

            let light = if flags & SLICE_FLAG_LIGHT != 0 {
                if buf.len() - pos < SLICE_VOXELS {
                    return Err(ProtocolError::UnexpectedEof);
                }
                let v = buf[pos..pos + SLICE_VOXELS].to_vec();
                pos += SLICE_VOXELS;
                v
            } else {
                Vec::new()
            };

            let top_heights = if flags & SLICE_FLAG_HEIGHTS != 0 {
                if buf.len() - pos < HEIGHT_NIBBLE_BYTES {
                    return Err(ProtocolError::UnexpectedEof);
                }
                let mut v = Vec::with_capacity(SLICE_VOXELS);
                for &b in &buf[pos..pos + HEIGHT_NIBBLE_BYTES] {
                    v.push(b & 0x0F);
                    v.push(b >> 4);
                }
                pos += HEIGHT_NIBBLE_BYTES;
                v
            } else {
                Vec::new()
            };

            slices.push(LodSlice {
                slice_y,
                voxel_indices,
                light,
                top_heights,
            });
        }

        Ok(Self {
            level,
            sx,
            sz,
            materials,
            slices,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_material(i: usize) -> LodMaterial {
        LodMaterial {
            top_rgb: [(i & 0xFF) as u8, ((i >> 3) & 0xFF) as u8, 0x7A],
            side_rgb: [0x50, (i & 0xFF) as u8, 0x30],
            alpha: 200 + (i % 56) as u8,
            flags: match i % 4 {
                0 => LOD_FLAG_OPAQUE,
                1 => LOD_FLAG_WATER,
                2 => LOD_FLAG_CUTOUT,
                _ => LOD_FLAG_OPAQUE | LOD_FLAG_EMISSIVE,
            },
        }
    }

    #[test]
    fn hlod_roundtrip_multiple_bit_widths_and_light() {
        // Material counts exercise bit widths 4, 5, 6, 8, 10, 12 (materials.len() + 2).
        for (idx, (mat_count, with_light)) in [
            (0usize, false),
            (1, true),
            (14, false),
            (15, true),
            (31, false),
            (63, true),
            (255, false),
            (1023, true),
            (4094, false),
        ]
        .into_iter()
        .enumerate()
        {
            let palette_total = mat_count + 2;
            let materials: Vec<LodMaterial> = (0..mat_count).map(sample_material).collect();
            let voxel_indices: Vec<u16> = (0..SLICE_VOXELS)
                .map(|v| (v % palette_total) as u16)
                .collect();
            let light = if with_light {
                (0..SLICE_VOXELS)
                    .map(|v| (((v % 16) as u8) << 4) | (((v * 3) % 16) as u8))
                    .collect()
            } else {
                Vec::new()
            };

            let top_heights = if idx % 2 == 0 {
                (0..SLICE_VOXELS).map(|v| (v % 16) as u8).collect()
            } else {
                Vec::new()
            };

            let section = LodSection {
                level: (idx % 4 + 1) as u8,
                sx: -7,
                sz: 42,
                materials,
                slices: vec![
                    LodSlice {
                        slice_y: -2,
                        voxel_indices: Vec::new(),
                        light: Vec::new(),
                        top_heights: Vec::new(),
                    },
                    LodSlice {
                        slice_y: 4,
                        voxel_indices,
                        light,
                        top_heights,
                    },
                ],
            };

            let encoded = section.encode().unwrap();
            let decoded = LodSection::decode(&encoded).unwrap();
            assert_eq!(decoded, section);
        }
    }

    #[test]
    fn hlod_encode_rejects_invalid_inputs() {
        let too_many_mats = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: vec![sample_material(0); MAX_LOD_MATERIALS + 1],
            slices: Vec::new(),
        };
        assert!(matches!(
            too_many_mats.encode(),
            Err(ProtocolError::TooLarge(4095))
        ));

        let bad_voxels_len = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: vec![sample_material(0)],
            slices: vec![LodSlice {
                slice_y: 0,
                voxel_indices: vec![LOD_AIR_IDX; 10],
                light: Vec::new(),
                top_heights: Vec::new(),
            }],
        };
        assert!(matches!(
            bad_voxels_len.encode(),
            Err(ProtocolError::InvalidData(_))
        ));

        let bad_light_len = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: vec![sample_material(0)],
            slices: vec![LodSlice {
                slice_y: 0,
                voxel_indices: Vec::new(),
                light: vec![0xFF; 128],
                top_heights: Vec::new(),
            }],
        };
        assert!(matches!(
            bad_light_len.encode(),
            Err(ProtocolError::InvalidData(_))
        ));

        let bad_heights_len = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: vec![sample_material(0)],
            slices: vec![LodSlice {
                slice_y: 0,
                voxel_indices: Vec::new(),
                light: Vec::new(),
                top_heights: vec![0; 128],
            }],
        };
        assert!(matches!(
            bad_heights_len.encode(),
            Err(ProtocolError::InvalidData(_))
        ));

        let oob_height = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: vec![sample_material(0)],
            slices: vec![LodSlice {
                slice_y: 0,
                voxel_indices: Vec::new(),
                light: Vec::new(),
                top_heights: {
                    let mut v = vec![0u8; SLICE_VOXELS];
                    v[5] = 16;
                    v
                },
            }],
        };
        assert!(matches!(
            oob_height.encode(),
            Err(ProtocolError::InvalidData(_))
        ));

        let oob_voxel_idx = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: Vec::new(),
            slices: vec![LodSlice {
                slice_y: 0,
                voxel_indices: {
                    let mut v = vec![LOD_HIDDEN_IDX; SLICE_VOXELS];
                    v[100] = 2;
                    v
                },
                light: Vec::new(),
                top_heights: Vec::new(),
            }],
        };
        assert!(matches!(
            oob_voxel_idx.encode(),
            Err(ProtocolError::InvalidData(_))
        ));
    }

    #[test]
    fn hlod_decode_rejects_malformed_and_truncated() {
        assert!(matches!(
            LodSection::decode(b"BAD!"),
            Err(ProtocolError::InvalidMagic)
        ));
        assert!(matches!(
            LodSection::decode(b"HLOD\x01\x00"),
            Err(ProtocolError::UnsupportedVersion(1))
        ));
        assert!(matches!(
            LodSection::decode(b"HLOD\x03\x00"),
            Err(ProtocolError::UnsupportedVersion(3))
        ));
        assert!(matches!(
            LodSection::decode(b"HLOD\x02\x01\x00"),
            Err(ProtocolError::UnexpectedEof)
        ));

        // TooLarge material count in header.
        let mut too_large_hdr = vec![0u8; HEADER_LEN];
        too_large_hdr[0..4].copy_from_slice(&HLOD_MAGIC);
        too_large_hdr[4] = HLOD_VERSION;
        too_large_hdr[14..16].copy_from_slice(&4095u16.to_le_bytes());
        assert!(matches!(
            LodSection::decode(&too_large_hdr),
            Err(ProtocolError::TooLarge(4095))
        ));

        // Valid encoded section with light + top_heights, then corrupt / truncate.
        let valid = LodSection {
            level: 2,
            sx: 1,
            sz: -1,
            materials: vec![sample_material(0)],
            slices: vec![LodSlice {
                slice_y: 0,
                voxel_indices: vec![2; SLICE_VOXELS],
                light: vec![0xF0; SLICE_VOXELS],
                top_heights: vec![7; SLICE_VOXELS],
            }],
        };
        let enc = valid.encode().unwrap();

        // Truncated inside top_heights payload.
        assert!(matches!(
            LodSection::decode(&enc[..enc.len() - 1]),
            Err(ProtocolError::UnexpectedEof)
        ));
        // Truncated inside light payload.
        assert!(matches!(
            LodSection::decode(&enc[..enc.len() - HEIGHT_NIBBLE_BYTES - 1]),
            Err(ProtocolError::UnexpectedEof)
        ));
        // Truncated inside packed voxel payload.
        assert!(matches!(
            LodSection::decode(&enc[..HEADER_LEN + MATERIAL_BYTES + SLICE_HEADER_LEN + 10]),
            Err(ProtocolError::UnexpectedEof)
        ));

        // Invalid bit width (7).
        let mut bad_bits = enc.clone();
        bad_bits[HEADER_LEN + MATERIAL_BYTES + 2] = 7;
        assert!(matches!(
            LodSection::decode(&bad_bits),
            Err(ProtocolError::InvalidData(_))
        ));

        // Out-of-bounds voxel index in packed stream (index 5 when palette_total == 3).
        let mut bad_idx = enc;
        bad_idx[HEADER_LEN + MATERIAL_BYTES + SLICE_HEADER_LEN] = 0x55;
        assert!(matches!(
            LodSection::decode(&bad_idx),
            Err(ProtocolError::InvalidData(_))
        ));
    }
}
