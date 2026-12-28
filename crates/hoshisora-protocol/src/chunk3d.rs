use crate::{ProtocolError, TintKind};
use serde::{Deserialize, Serialize};

pub const H3D1_MAGIC: [u8; 4] = *b"H3D1";
pub const H3D1_VERSION: u8 = 1;
pub const AIR_MODEL_ID: u16 = 0;
pub const HIDDEN_SOLID_MODEL_ID: u16 = 0xFFFF;

pub const HM3D_MAGIC: [u8; 4] = *b"HM3D";
pub const HM3D_VERSION: u8 = 2;
pub const HM3D_VERSION_V1: u8 = 1;

/// HM2 vertex layout: pos(3), local_uv(2), atlas_rect(4), tint(4: rgb + alpha/light), flags(1).
pub const HM2_FLOATS_PER_VERTEX: usize = 14;
pub const HM2_FLAG_LOD_QUAD: f32 = 1.0;
pub const HM2_FLAG_EMISSIVE: f32 = 2.0;
pub const HM2_FLAG_WATER: f32 = 4.0;
pub const HM2_FLAG_CUTOUT: f32 = 8.0;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilteredSection {
    pub y: i8,
    pub palette: Vec<u16>,
    /// 4096 palette indices ordered `y * 256 + z * 16 + x`.
    pub block_indices: Vec<u16>,
    /// Optional 2048-byte nibble array (`4 bits` per block) or empty if uniform 0.
    pub skylight: Vec<u8>,
    /// Optional 2048-byte nibble array (`4 bits` per block) or empty if uniform 0.
    pub blocklight: Vec<u8>,
    /// 64 RGB colors (`0xRRGGBB`) for 4x4x4 biome cells, or empty for default tint.
    pub biome_tints: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilteredChunkShell {
    pub cx: i32,
    pub cz: i32,
    pub min_section: i8,
    pub sections: Vec<FilteredSection>,
}

fn bits_for_palette(palette_len: usize) -> u8 {
    match palette_len {
        0..=1 => 0,
        2..=16 => 4,
        17..=32 => 5,
        33..=64 => 6,
        65..=256 => 8,
        _ => 12,
    }
}

pub(crate) fn pack_indices(indices: &[u16], bits: u8) -> Vec<u8> {
    if bits == 0 {
        return Vec::new();
    }
    let total_bits = indices.len() * (bits as usize);
    let mut out = vec![0u8; total_bits.div_ceil(8)];
    let mut bit_pos = 0usize;
    let mask = (1u32 << bits) - 1;
    for &idx in indices {
        let val = (idx as u32) & mask;
        for b in 0..(bits as usize) {
            if (val >> b) & 1 != 0 {
                out[bit_pos / 8] |= 1 << (bit_pos % 8);
            }
            bit_pos += 1;
        }
    }
    out
}

pub(crate) fn unpack_indices(
    buf: &[u8],
    count: usize,
    bits: u8,
) -> Result<Vec<u16>, ProtocolError> {
    if bits == 0 {
        return Ok(vec![0u16; count]);
    }
    let needed = (count * (bits as usize)).div_ceil(8);
    if buf.len() < needed {
        return Err(ProtocolError::UnexpectedEof);
    }
    let mut out = Vec::with_capacity(count);
    let mut bit_pos = 0usize;
    for _ in 0..count {
        let mut val = 0u16;
        for b in 0..(bits as usize) {
            if (buf[bit_pos / 8] >> (bit_pos % 8)) & 1 != 0 {
                val |= 1 << b;
            }
            bit_pos += 1;
        }
        out.push(val);
    }
    Ok(out)
}

impl FilteredChunkShell {
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut out = Vec::with_capacity(14 + self.sections.len() * 256);
        out.extend_from_slice(&H3D1_MAGIC);
        out.push(H3D1_VERSION);
        out.extend_from_slice(&self.cx.to_le_bytes());
        out.extend_from_slice(&self.cz.to_le_bytes());
        out.push(self.min_section as u8);
        let sec_count = u8::try_from(self.sections.len())
            .map_err(|_| ProtocolError::TooLarge(self.sections.len()))?;
        out.push(sec_count);

        for sec in &self.sections {
            if !sec.block_indices.is_empty() && sec.block_indices.len() != 4096 {
                return Err(ProtocolError::InvalidData(
                    "section block_indices must be 0 or 4096".into(),
                ));
            }
            out.push(sec.y as u8);
            let pal_len = u16::try_from(sec.palette.len())
                .map_err(|_| ProtocolError::TooLarge(sec.palette.len()))?;
            out.extend_from_slice(&pal_len.to_le_bytes());
            for &m in &sec.palette {
                out.extend_from_slice(&m.to_le_bytes());
            }
            let bits = if sec.block_indices.is_empty() {
                0
            } else {
                bits_for_palette(sec.palette.len())
            };
            out.push(bits);
            let packed = pack_indices(&sec.block_indices, bits);
            out.extend_from_slice(&(packed.len() as u16).to_le_bytes());
            out.extend_from_slice(&packed);

            let flags = ((!sec.skylight.is_empty()) as u8)
                | (((!sec.blocklight.is_empty()) as u8) << 1)
                | (((!sec.biome_tints.is_empty()) as u8) << 2);
            out.push(flags);
            if !sec.skylight.is_empty() {
                if sec.skylight.len() != 2048 {
                    return Err(ProtocolError::InvalidData(
                        "skylight must be 2048 bytes".into(),
                    ));
                }
                out.extend_from_slice(&sec.skylight);
            }
            if !sec.blocklight.is_empty() {
                if sec.blocklight.len() != 2048 {
                    return Err(ProtocolError::InvalidData(
                        "blocklight must be 2048 bytes".into(),
                    ));
                }
                out.extend_from_slice(&sec.blocklight);
            }
            if !sec.biome_tints.is_empty() {
                if sec.biome_tints.len() != 64 {
                    return Err(ProtocolError::InvalidData(
                        "biome_tints must be 64 entries".into(),
                    ));
                }
                for &rgb in &sec.biome_tints {
                    out.extend_from_slice(&rgb.to_le_bytes()[..3]);
                }
            }
        }
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < 15 {
            return Err(ProtocolError::UnexpectedEof);
        }
        if buf[0..4] != H3D1_MAGIC {
            return Err(ProtocolError::InvalidMagic);
        }
        if buf[4] != H3D1_VERSION {
            return Err(ProtocolError::UnsupportedVersion(buf[4]));
        }
        let cx = i32::from_le_bytes(buf[5..9].try_into().unwrap());
        let cz = i32::from_le_bytes(buf[9..13].try_into().unwrap());
        let min_section = buf[13] as i8;
        let sec_count = buf[14] as usize;
        let mut pos = 15usize;
        let mut sections = Vec::with_capacity(sec_count);

        for _ in 0..sec_count {
            if pos + 4 > buf.len() {
                return Err(ProtocolError::UnexpectedEof);
            }
            let y = buf[pos] as i8;
            let pal_len = u16::from_le_bytes(buf[pos + 1..pos + 3].try_into().unwrap()) as usize;
            pos += 3;
            if pos + pal_len * 2 + 3 > buf.len() {
                return Err(ProtocolError::UnexpectedEof);
            }
            let mut palette = Vec::with_capacity(pal_len);
            for _ in 0..pal_len {
                palette.push(u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap()));
                pos += 2;
            }
            let bits = buf[pos];
            let packed_len = u16::from_le_bytes(buf[pos + 1..pos + 3].try_into().unwrap()) as usize;
            pos += 3;
            if !matches!(bits, 0 | 4 | 5 | 6 | 8 | 12) {
                return Err(ProtocolError::InvalidData(format!(
                    "invalid bit width {bits}"
                )));
            }
            if pos + packed_len + 1 > buf.len() {
                return Err(ProtocolError::UnexpectedEof);
            }
            let block_indices = unpack_indices(&buf[pos..pos + packed_len], 4096, bits)?;
            pos += packed_len;
            let flags = buf[pos];
            pos += 1;

            let skylight = if flags & 1 != 0 {
                if pos + 2048 > buf.len() {
                    return Err(ProtocolError::UnexpectedEof);
                }
                let v = buf[pos..pos + 2048].to_vec();
                pos += 2048;
                v
            } else {
                Vec::new()
            };
            let blocklight = if flags & 2 != 0 {
                if pos + 2048 > buf.len() {
                    return Err(ProtocolError::UnexpectedEof);
                }
                let v = buf[pos..pos + 2048].to_vec();
                pos += 2048;
                v
            } else {
                Vec::new()
            };
            let biome_tints = if flags & 4 != 0 {
                if pos + 64 * 3 > buf.len() {
                    return Err(ProtocolError::UnexpectedEof);
                }
                let mut v = Vec::with_capacity(64);
                for _ in 0..64 {
                    let rgb = u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], 0]);
                    v.push(rgb);
                    pos += 3;
                }
                v
            } else {
                Vec::new()
            };

            sections.push(FilteredSection {
                y,
                palette,
                block_indices,
                skylight,
                blocklight,
                biome_tints,
            });
        }

        Ok(Self {
            cx,
            cz,
            min_section,
            sections,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum RenderPass {
    Opaque = 0,
    Cutout = 1,
    Translucent = 2,
}

impl TryFrom<u8> for RenderPass {
    type Error = ProtocolError;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            0 => Ok(Self::Opaque),
            1 => Ok(Self::Cutout),
            2 => Ok(Self::Translucent),
            _ => Err(ProtocolError::InvalidData(format!(
                "invalid render pass {v}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceUv {
    pub u0: f32,
    pub v0: f32,
    pub u1: f32,
    pub v1: f32,
    pub tint: bool,
    /// `0..=5` for cardinal cull direction, `255` = never cull.
    pub cull_face: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCuboid {
    pub from: [f32; 3],
    pub to: [f32; 3],
    /// Order: `-Y, +Y, -Z, +Z, -X, +X` (down, up, north, south, west, east).
    pub faces: [Option<FaceUv>; 6],
    /// `0` = none, `1` = X, `2` = Y, `3` = Z
    pub rot_axis: u8,
    pub rot_angle: f32,
    pub rot_origin: [f32; 3],
}

/// One textured triangle of an arbitrary (OBJ) mesh, in block-local units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModelTriangle {
    /// Positions ordered counter-clockwise when seen from the front.
    pub pos: [[f32; 3]; 3],
    /// Texture coordinates in Minecraft `0.0..=16.0` space, one per `pos` entry.
    pub uv: [[f32; 2]; 3],
    pub tex_id: u16,
    pub tint: bool,
    /// `0..=5` cardinal face whose opaque neighbour hides this triangle, `255` = never cull.
    pub cull_face: u8,
    /// `1`=X `2`=Y `3`=Z `0`=none; dominant axis of the face normal, used for directional shading.
    pub normal_axis: u8,
    /// Sign of the dominant normal component (`true` = positive).
    pub normal_positive: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockModelDef {
    pub id: u16,
    pub pass: RenderPass,
    pub is_full_cube: bool,
    pub opaque: bool,
    pub submerged: bool,
    pub light_emission: u8,
    pub tint: TintKind,
    pub cuboids: Vec<ModelCuboid>,
    /// Atlas texture indices referenced by `triangles`, in `tex_id` order.
    pub textures: Vec<String>,
    pub triangles: Vec<ModelTriangle>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasModelsBin {
    pub atlas_width: u16,
    pub atlas_height: u16,
    pub models: Vec<BlockModelDef>,
}

impl AtlasModelsBin {
    pub fn encode(&self) -> Result<Vec<u8>, ProtocolError> {
        let mut out = Vec::with_capacity(13 + self.models.len() * 64);
        out.extend_from_slice(&HM3D_MAGIC);
        out.push(HM3D_VERSION);
        out.extend_from_slice(&self.atlas_width.to_le_bytes());
        out.extend_from_slice(&self.atlas_height.to_le_bytes());
        let count = u32::try_from(self.models.len())
            .map_err(|_| ProtocolError::TooLarge(self.models.len()))?;
        out.extend_from_slice(&count.to_le_bytes());

        for m in &self.models {
            out.extend_from_slice(&m.id.to_le_bytes());
            out.push(m.pass as u8);
            let flags =
                (m.is_full_cube as u8) | ((m.opaque as u8) << 1) | ((m.submerged as u8) << 2);
            out.push(flags);
            out.push(m.light_emission);
            let (tint_tag, tint_rgb) = match m.tint {
                TintKind::None => (0u8, 0u32),
                TintKind::Grass => (1, 0),
                TintKind::Foliage => (2, 0),
                TintKind::DryFoliage => (3, 0),
                TintKind::Water => (4, 0),
                TintKind::Constant(c) => (5, c),
            };
            out.push(tint_tag);
            out.extend_from_slice(&tint_rgb.to_le_bytes()[..3]);
            let cub_len = u16::try_from(m.cuboids.len())
                .map_err(|_| ProtocolError::TooLarge(m.cuboids.len()))?;
            out.extend_from_slice(&cub_len.to_le_bytes());
            for c in &m.cuboids {
                for f in c.from {
                    out.extend_from_slice(&f.to_le_bytes());
                }
                for f in c.to {
                    out.extend_from_slice(&f.to_le_bytes());
                }
                out.push(c.rot_axis);
                out.extend_from_slice(&c.rot_angle.to_le_bytes());
                for f in c.rot_origin {
                    out.extend_from_slice(&f.to_le_bytes());
                }
                let mut mask = 0u8;
                for (i, face) in c.faces.iter().enumerate() {
                    if face.is_some() {
                        mask |= 1 << i;
                    }
                }
                out.push(mask);
                for face in c.faces.iter().flatten() {
                    out.extend_from_slice(&face.u0.to_le_bytes());
                    out.extend_from_slice(&face.v0.to_le_bytes());
                    out.extend_from_slice(&face.u1.to_le_bytes());
                    out.extend_from_slice(&face.v1.to_le_bytes());
                    out.push(face.tint as u8);
                    out.push(face.cull_face);
                }
            }
            let tex_len = u16::try_from(m.textures.len())
                .map_err(|_| ProtocolError::TooLarge(m.textures.len()))?;
            out.extend_from_slice(&tex_len.to_le_bytes());
            for t in &m.textures {
                let bytes = t.as_bytes();
                let len =
                    u16::try_from(bytes.len()).map_err(|_| ProtocolError::TooLarge(bytes.len()))?;
                out.extend_from_slice(&len.to_le_bytes());
                out.extend_from_slice(bytes);
            }
            let tri_len = u32::try_from(m.triangles.len())
                .map_err(|_| ProtocolError::TooLarge(m.triangles.len()))?;
            out.extend_from_slice(&tri_len.to_le_bytes());
            for t in &m.triangles {
                for p in t.pos {
                    out.extend_from_slice(&p[0].to_le_bytes());
                    out.extend_from_slice(&p[1].to_le_bytes());
                    out.extend_from_slice(&p[2].to_le_bytes());
                }
                for uv in t.uv {
                    out.extend_from_slice(&uv[0].to_le_bytes());
                    out.extend_from_slice(&uv[1].to_le_bytes());
                }
                out.extend_from_slice(&t.tex_id.to_le_bytes());
                out.push(t.tint as u8);
                out.push(t.cull_face);
                out.push(t.normal_axis);
                out.push(t.normal_positive as u8);
            }
        }
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, ProtocolError> {
        if buf.len() < 13 {
            return Err(ProtocolError::UnexpectedEof);
        }
        if buf[0..4] != HM3D_MAGIC {
            return Err(ProtocolError::InvalidMagic);
        }
        let has_triangles = match buf[4] {
            HM3D_VERSION_V1 => false,
            HM3D_VERSION => true,
            v => return Err(ProtocolError::UnsupportedVersion(v)),
        };
        let atlas_width = u16::from_le_bytes(buf[5..7].try_into().unwrap());
        let atlas_height = u16::from_le_bytes(buf[7..9].try_into().unwrap());
        let count = u32::from_le_bytes(buf[9..13].try_into().unwrap()) as usize;
        let mut pos = 13usize;
        let mut models = Vec::with_capacity(count.min(65536));

        let read_f32 = |buf: &[u8], pos: &mut usize| -> Result<f32, ProtocolError> {
            if *pos + 4 > buf.len() {
                return Err(ProtocolError::UnexpectedEof);
            }
            let v = f32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(v)
        };

        for _ in 0..count {
            if pos + 11 > buf.len() {
                return Err(ProtocolError::UnexpectedEof);
            }
            let id = u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap());
            let pass = RenderPass::try_from(buf[pos + 2])?;
            let flags = buf[pos + 3];
            let is_full_cube = flags & 1 != 0;
            let opaque = flags & 2 != 0;
            let submerged = flags & 4 != 0;
            let light_emission = buf[pos + 4];
            let tint_tag = buf[pos + 5];
            let tint_rgb = u32::from_le_bytes([buf[pos + 6], buf[pos + 7], buf[pos + 8], 0]);
            let tint = match tint_tag {
                0 => TintKind::None,
                1 => TintKind::Grass,
                2 => TintKind::Foliage,
                3 => TintKind::DryFoliage,
                4 => TintKind::Water,
                5 => TintKind::Constant(tint_rgb),
                _ => return Err(ProtocolError::InvalidData("invalid tint tag".into())),
            };
            let cub_len = u16::from_le_bytes(buf[pos + 9..pos + 11].try_into().unwrap()) as usize;
            pos += 11;

            let mut cuboids = Vec::with_capacity(cub_len);
            for _ in 0..cub_len {
                let from = [
                    read_f32(buf, &mut pos)?,
                    read_f32(buf, &mut pos)?,
                    read_f32(buf, &mut pos)?,
                ];
                let to = [
                    read_f32(buf, &mut pos)?,
                    read_f32(buf, &mut pos)?,
                    read_f32(buf, &mut pos)?,
                ];
                if pos >= buf.len() {
                    return Err(ProtocolError::UnexpectedEof);
                }
                let rot_axis = buf[pos];
                pos += 1;
                let rot_angle = read_f32(buf, &mut pos)?;
                let rot_origin = [
                    read_f32(buf, &mut pos)?,
                    read_f32(buf, &mut pos)?,
                    read_f32(buf, &mut pos)?,
                ];
                if pos >= buf.len() {
                    return Err(ProtocolError::UnexpectedEof);
                }
                let mask = buf[pos];
                pos += 1;
                let mut faces: [Option<FaceUv>; 6] = [None; 6];
                for (i, slot) in faces.iter_mut().enumerate() {
                    if mask & (1 << i) != 0 {
                        let u0 = read_f32(buf, &mut pos)?;
                        let v0 = read_f32(buf, &mut pos)?;
                        let u1 = read_f32(buf, &mut pos)?;
                        let v1 = read_f32(buf, &mut pos)?;
                        if pos + 2 > buf.len() {
                            return Err(ProtocolError::UnexpectedEof);
                        }
                        let tint = buf[pos] != 0;
                        let cull_face = buf[pos + 1];
                        pos += 2;
                        *slot = Some(FaceUv {
                            u0,
                            v0,
                            u1,
                            v1,
                            tint,
                            cull_face,
                        });
                    }
                }
                cuboids.push(ModelCuboid {
                    from,
                    to,
                    faces,
                    rot_axis,
                    rot_angle,
                    rot_origin,
                });
            }
            let (textures, triangles) = if has_triangles {
                if pos + 2 > buf.len() {
                    return Err(ProtocolError::UnexpectedEof);
                }
                let tex_len = u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                let mut textures = Vec::with_capacity(tex_len);
                for _ in 0..tex_len {
                    if pos + 2 > buf.len() {
                        return Err(ProtocolError::UnexpectedEof);
                    }
                    let len = u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap()) as usize;
                    pos += 2;
                    if pos + len > buf.len() {
                        return Err(ProtocolError::UnexpectedEof);
                    }
                    let texture = std::str::from_utf8(&buf[pos..pos + len])
                        .map_err(|_| ProtocolError::InvalidData("invalid texture name".into()))?
                        .to_string();
                    pos += len;
                    textures.push(texture);
                }
                if pos + 4 > buf.len() {
                    return Err(ProtocolError::UnexpectedEof);
                }
                let tri_len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let mut triangles = Vec::with_capacity(tri_len);
                for _ in 0..tri_len {
                    let pos_data = [
                        [
                            read_f32(buf, &mut pos)?,
                            read_f32(buf, &mut pos)?,
                            read_f32(buf, &mut pos)?,
                        ],
                        [
                            read_f32(buf, &mut pos)?,
                            read_f32(buf, &mut pos)?,
                            read_f32(buf, &mut pos)?,
                        ],
                        [
                            read_f32(buf, &mut pos)?,
                            read_f32(buf, &mut pos)?,
                            read_f32(buf, &mut pos)?,
                        ],
                    ];
                    let uv = [
                        [read_f32(buf, &mut pos)?, read_f32(buf, &mut pos)?],
                        [read_f32(buf, &mut pos)?, read_f32(buf, &mut pos)?],
                        [read_f32(buf, &mut pos)?, read_f32(buf, &mut pos)?],
                    ];
                    if pos + 5 > buf.len() {
                        return Err(ProtocolError::UnexpectedEof);
                    }
                    let tex_id = u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap());
                    let tint = buf[pos + 2] != 0;
                    let cull_face = buf[pos + 3];
                    let normal_axis = buf[pos + 4];
                    let normal_positive = if pos + 6 > buf.len() {
                        return Err(ProtocolError::UnexpectedEof);
                    } else {
                        buf[pos + 5] != 0
                    };
                    pos += 6;
                    if normal_axis > 3 {
                        return Err(ProtocolError::InvalidData(
                            "invalid triangle normal axis".into(),
                        ));
                    }
                    if cull_face > 5 && cull_face != 255 {
                        return Err(ProtocolError::InvalidData(
                            "invalid triangle cull face".into(),
                        ));
                    }
                    triangles.push(ModelTriangle {
                        pos: pos_data,
                        uv,
                        tex_id,
                        tint,
                        cull_face,
                        normal_axis,
                        normal_positive,
                    });
                }
                (textures, triangles)
            } else {
                (Vec::new(), Vec::new())
            };
            models.push(BlockModelDef {
                id,
                pass,
                is_full_cube,
                opaque,
                submerged,
                light_emission,
                tint,
                cuboids,
                textures,
                triangles,
            });
        }
        Ok(Self {
            atlas_width,
            atlas_height,
            models,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h3d1_roundtrip_multiple_palette_sizes() {
        for pal_size in [1usize, 2, 16, 25, 64, 300] {
            let palette: Vec<u16> = (0..pal_size).map(|i| i as u16).collect();
            let block_indices: Vec<u16> = (0..4096).map(|i| (i % pal_size) as u16).collect();
            let shell = FilteredChunkShell {
                cx: -12,
                cz: 34,
                min_section: -4,
                sections: vec![FilteredSection {
                    y: 4,
                    palette,
                    block_indices,
                    skylight: vec![0xAA; 2048],
                    blocklight: Vec::new(),
                    biome_tints: vec![0x79C05A; 64],
                }],
            };
            let enc = shell.encode().unwrap();
            let dec = FilteredChunkShell::decode(&enc).unwrap();
            assert_eq!(dec, shell);
        }
    }

    #[test]
    fn h3d1_rejects_malformed() {
        assert!(matches!(
            FilteredChunkShell::decode(b"BAD!000000000000"),
            Err(ProtocolError::InvalidMagic)
        ));
        assert!(matches!(
            FilteredChunkShell::decode(b"H3D1\x09\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"),
            Err(ProtocolError::UnsupportedVersion(9))
        ));
        assert!(matches!(
            FilteredChunkShell::decode(b"H3D1"),
            Err(ProtocolError::UnexpectedEof)
        ));
    }

    #[test]
    fn hm3d_roundtrip() {
        let mut bin = AtlasModelsBin {
            atlas_width: 512,
            atlas_height: 512,
            models: vec![
                BlockModelDef {
                    id: 42,
                    pass: RenderPass::Cutout,
                    is_full_cube: false,
                    opaque: false,
                    submerged: true,
                    light_emission: 13,
                    tint: TintKind::Grass,
                    cuboids: vec![ModelCuboid {
                        from: [0.0, 0.0, 0.0],
                        to: [1.0, 0.5, 1.0],
                        faces: [
                            Some(FaceUv {
                                u0: 0.0,
                                v0: 0.0,
                                u1: 0.0625,
                                v1: 0.0625,
                                tint: true,
                                cull_face: 0,
                            }),
                            None,
                            None,
                            None,
                            None,
                            None,
                        ],
                        rot_axis: 2,
                        rot_angle: 90.0,
                        rot_origin: [0.5, 0.5, 0.5],
                    }],
                    textures: Vec::new(),
                    triangles: Vec::new(),
                },
                BlockModelDef {
                    id: 43,
                    pass: RenderPass::Opaque,
                    is_full_cube: true,
                    opaque: true,
                    submerged: false,
                    light_emission: 0,
                    tint: TintKind::None,
                    cuboids: Vec::new(),
                    textures: Vec::new(),
                    triangles: Vec::new(),
                },
            ],
        };
        bin.models.push(BlockModelDef {
            id: 44,
            pass: RenderPass::Cutout,
            is_full_cube: false,
            opaque: false,
            submerged: false,
            light_emission: 0,
            tint: TintKind::None,
            cuboids: Vec::new(),
            textures: vec!["create:block/cogwheel_1".into()],
            triangles: vec![ModelTriangle {
                pos: [[0.25, 0.5, 0.25], [0.75, 0.5, 0.25], [0.5, 1.0, 0.5]],
                uv: [[0.0, 0.0], [16.0, 0.0], [8.0, 16.0]],
                tex_id: 0,
                tint: false,
                cull_face: 255,
                normal_axis: 1,
                normal_positive: true,
            }],
        });
        let enc = bin.encode().unwrap();
        let dec = AtlasModelsBin::decode(&enc).unwrap();
        assert_eq!(dec, bin);
        assert!(dec.models[0].submerged);
        assert!(!dec.models[1].submerged);
        assert_eq!(dec.models[2].triangles.len(), 1);
        assert_eq!(
            dec.models[2].textures,
            vec!["create:block/cogwheel_1".to_string()]
        );
    }

    #[test]
    fn hm3d_v1_buffer_still_decodes_without_triangles() {
        let v1 = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![BlockModelDef {
                id: 1,
                pass: RenderPass::Opaque,
                is_full_cube: true,
                opaque: true,
                submerged: false,
                light_emission: 0,
                tint: TintKind::None,
                cuboids: Vec::new(),
                textures: Vec::new(),
                triangles: Vec::new(),
            }],
        };
        let mut bytes = v1.encode().unwrap();
        bytes[4] = HM3D_VERSION_V1;
        bytes.truncate(bytes.len() - 6);
        let dec = AtlasModelsBin::decode(&bytes).unwrap();
        assert_eq!(dec.models.len(), 1);
        assert!(dec.models[0].triangles.is_empty());
        assert!(dec.models[0].textures.is_empty());
        assert!(matches!(
            AtlasModelsBin::decode(&bytes[..4]),
            Err(ProtocolError::UnexpectedEof)
        ));
    }
}
