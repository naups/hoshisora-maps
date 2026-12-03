use crate::mesher::{
    FACE_SPECS, MeshBuffers, PassBuckets, box_face_positions, light_level_curve,
};
use hoshisora_protocol::{
    LOD_AIR_IDX, LOD_FLAG_CUTOUT, LOD_FLAG_EMISSIVE, LOD_FLAG_OPAQUE, LOD_FLAG_WATER,
    LOD_HIDDEN_IDX, LOD_SECTION_XZ, LOD_SLICE_Y, LodMaterial, LodSection, LodSlice, RenderPass,
};
use std::collections::HashMap;

const SLICE_VOXELS: usize = LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y;
const MAX_MASK_LEN: usize = LOD_SECTION_XZ * LOD_SECTION_XZ;

#[derive(Default, Clone, Copy)]
pub struct LodNeighbors<'a> {
    pub neg_x: Option<&'a LodSection>,
    pub pos_x: Option<&'a LodSection>,
    pub neg_z: Option<&'a LodSection>,
    pub pos_z: Option<&'a LodSection>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct LodGreedyCell {
    mat_idx: u16,
    light_byte: u8,
}

struct LodLookup<'a> {
    section: &'a LodSection,
    slices_by_y: HashMap<i16, &'a LodSlice>,
    min_slice_y: i16,
    has_any_light: bool,
    has_skylight: bool,
}

impl<'a> LodLookup<'a> {
    fn new(section: &'a LodSection) -> Self {
        let slices_by_y: HashMap<i16, &LodSlice> =
            section.slices.iter().map(|sl| (sl.slice_y, sl)).collect();
        let min_slice_y = section
            .slices
            .iter()
            .map(|sl| sl.slice_y)
            .min()
            .unwrap_or(0);
        let has_any_light = section
            .slices
            .iter()
            .any(|sl| sl.light.len() == SLICE_VOXELS);
        let has_skylight = section
            .slices
            .iter()
            .any(|sl| sl.light.len() == SLICE_VOXELS && sl.light.iter().any(|&b| b >= 0x10));
        Self {
            section,
            slices_by_y,
            min_slice_y,
            has_any_light,
            has_skylight,
        }
    }
}

struct NeighborLookups<'a> {
    neg_x: Option<LodLookup<'a>>,
    pos_x: Option<LodLookup<'a>>,
    neg_z: Option<LodLookup<'a>>,
    pos_z: Option<LodLookup<'a>>,
}

impl<'a> NeighborLookups<'a> {
    fn new(neighbors: LodNeighbors<'a>) -> Self {
        Self {
            neg_x: neighbors.neg_x.map(LodLookup::new),
            pos_x: neighbors.pos_x.map(LodLookup::new),
            neg_z: neighbors.neg_z.map(LodLookup::new),
            pos_z: neighbors.pos_z.map(LodLookup::new),
        }
    }
}

struct LodClip {
    s: i32,
    half_s: i32,
    wx_sec: i32,
    wz_sec: i32,
    min_x: i32,
    max_x: i32,
    min_z: i32,
    max_z: i32,
    active: bool,
}

impl LodClip {
    #[inline]
    fn contains_cell(&self, lx: i32, lz: i32) -> bool {
        if !self.active {
            return false;
        }
        let cx = self.wx_sec + lx * self.s + self.half_s;
        let cz = self.wz_sec + lz * self.s + self.half_s;
        cx >= self.min_x && cx < self.max_x && cz >= self.min_z && cz < self.max_z
    }
}

enum NeighborState<'a> {
    MissingSection,
    Cell {
        idx: u16,
        mat: Option<&'a LodMaterial>,
        light: u8,
    },
}

/// Meshes a single `LodSection` into `Opaque` + `Translucent` interleaved buffers,
/// excluding voxels whose footprint center lies within `[clip_min_x, clip_max_x) × [clip_min_z, clip_max_z)`.
#[must_use]
pub fn mesh_lod_section(
    section: &LodSection,
    clip_min_x: i32,
    clip_max_x: i32,
    clip_min_z: i32,
    clip_max_z: i32,
) -> MeshBuffers {
    mesh_lod_section_with_neighbors(
        section,
        LodNeighbors::default(),
        clip_min_x,
        clip_max_x,
        clip_min_z,
        clip_max_z,
        0,
    )
}

/// Meshes a `LodSection` with optional cardinal neighbors for cross-section face culling,
/// inner world-space clip exclusion, and 16×16 quadrant masking (`quad_mask` bits `0..=3`).
#[must_use]
pub fn mesh_lod_section_with_neighbors(
    section: &LodSection,
    neighbors: LodNeighbors<'_>,
    clip_min_x: i32,
    clip_max_x: i32,
    clip_min_z: i32,
    clip_max_z: i32,
    quad_mask: u8,
) -> MeshBuffers {
    if section.slices.is_empty() || section.level > 16 || (quad_mask & 0x0F) == 0x0F {
        return MeshBuffers::default();
    }

    let s = 1i32 << section.level;
    let half_s = s >> 1;
    let wx_sec = section
        .sx
        .saturating_mul(LOD_SECTION_XZ as i32)
        .saturating_mul(s);
    let wz_sec = section
        .sz
        .saturating_mul(LOD_SECTION_XZ as i32)
        .saturating_mul(s);

    let clip = LodClip {
        s,
        half_s,
        wx_sec,
        wz_sec,
        min_x: clip_min_x,
        max_x: clip_max_x,
        min_z: clip_min_z,
        max_z: clip_max_z,
        active: clip_min_x < clip_max_x && clip_min_z < clip_max_z,
    };

    let mut clipped_xz = [false; LOD_SECTION_XZ * LOD_SECTION_XZ];
    for lz in 0..LOD_SECTION_XZ {
        let qz = usize::from(lz >= LOD_SECTION_XZ / 2);
        for lx in 0..LOD_SECTION_XZ {
            let qx = usize::from(lx >= LOD_SECTION_XZ / 2);
            let q_masked = (quad_mask & (1u8 << (qz * 2 + qx))) != 0;
            clipped_xz[lz * LOD_SECTION_XZ + lx] =
                q_masked || clip.contains_cell(lx as i32, lz as i32);
        }
    }

    let self_lookup = LodLookup::new(section);
    let nbrs = NeighborLookups::new(neighbors);
    let default_sky_light = if !self_lookup.has_any_light || self_lookup.has_skylight {
        0xF0
    } else {
        0x00
    };

    let mut buckets = PassBuckets::default();

    for slice in &section.slices {
        if slice.voxel_indices.len() != SLICE_VOXELS {
            continue;
        }
        let wy_slice = i32::from(slice.slice_y)
            .saturating_mul(LOD_SLICE_Y as i32)
            .saturating_mul(s);

        for (face_idx, spec) in FACE_SPECS.iter().enumerate() {
            let (slice_count, u_len, v_len) = face_grid_dims(face_idx);
            for slice_pos in 0..slice_count {
                let mut mask: [Option<LodGreedyCell>; MAX_MASK_LEN] = [None; MAX_MASK_LEN];
                let mut any_cell = false;

                for iv in 0..v_len {
                    for iu in 0..u_len {
                        let (lx, ly, lz) = lod_slice_to_local(face_idx, slice_pos, iu, iv);
                        if clipped_xz[lz * LOD_SECTION_XZ + lx] {
                            continue;
                        }
                        let idx = ly * LOD_SECTION_XZ * LOD_SECTION_XZ + lz * LOD_SECTION_XZ + lx;
                        let voxel_idx = slice.voxel_indices[idx];
                        if voxel_idx < 2 {
                            continue;
                        }
                        let mat_idx = voxel_idx - 2;
                        let Some(mat) = section.materials.get(usize::from(mat_idx)) else {
                            continue;
                        };
                        if mat.alpha == 0 {
                            continue;
                        }

                        let nbr_light = match neighbor_state(
                            &self_lookup,
                            &nbrs,
                            &clip,
                            &clipped_xz,
                            slice,
                            [lx, ly, lz],
                            spec.normal,
                        ) {
                            NeighborState::MissingSection => {
                                if is_lod_translucent(mat)
                                    || ((mat.flags & LOD_FLAG_OPAQUE) != 0
                                        && is_above_opaque_or_hidden(&self_lookup, slice, lx, ly, lz))
                                {
                                    continue;
                                }
                                default_sky_light
                            }
                            NeighborState::Cell {
                                idx: nbr_idx,
                                mat: nbr_mat,
                                light,
                            } => {
                                if is_face_culled(mat, face_idx, nbr_idx, nbr_mat) {
                                    continue;
                                }
                                light
                            }
                        };

                        let self_light = slice_light(
                            slice,
                            idx,
                            self_lookup.has_any_light,
                            self_lookup.has_skylight,
                            self_lookup.min_slice_y,
                        );
                        let sky = (self_light >> 4).max(nbr_light >> 4);
                        let mut blk = (self_light & 0x0F).max(nbr_light & 0x0F);
                        if (mat.flags & LOD_FLAG_EMISSIVE) != 0 {
                            blk = 15;
                        }
                        let light_byte = (sky << 4) | blk;

                        mask[iv * u_len + iu] = Some(LodGreedyCell {
                            mat_idx,
                            light_byte,
                        });
                        any_cell = true;
                    }
                }

                if !any_cell {
                    continue;
                }

                for iv in 0..v_len {
                    let mut iu = 0usize;
                    while iu < u_len {
                        let Some(cell) = mask[iv * u_len + iu] else {
                            iu += 1;
                            continue;
                        };
                        let mut w = 1usize;
                        while iu + w < u_len && mask[iv * u_len + iu + w] == Some(cell) {
                            w += 1;
                        }
                        let mut h = 1usize;
                        while iv + h < v_len
                            && mask[(iv + h) * u_len + iu..][..w]
                                .iter()
                                .all(|&m| m == Some(cell))
                        {
                            h += 1;
                        }
                        for dy in 0..h {
                            mask[(iv + dy) * u_len + iu..][..w].fill(None);
                        }

                        let mat = &section.materials[usize::from(cell.mat_idx)];
                        let (min_pt, max_pt) = lod_greedy_bounds(
                            face_idx, slice_pos, iu, iv, w, h, s, wx_sec, wy_slice, wz_sec,
                        );
                        let positions = box_face_positions(spec.corners, min_pt, max_pt);
                        let face_rgb = if face_idx <= 1 {
                            mat.top_rgb
                        } else {
                            mat.side_rgb
                        };
                        let sky = (cell.light_byte >> 4) & 0x0F;
                        let blk = cell.light_byte & 0x0F;
                        let light_factor = light_level_curve(sky).max(light_level_curve(blk));
                        let warm = if blk > sky && blk >= 4 {
                            [1.0f32, 0.96, 0.88]
                        } else {
                            [1.0f32, 1.0, 1.0]
                        };
                        let tint = [
                            (f32::from(face_rgb[0]) / 255.0) * spec.shade * warm[0],
                            (f32::from(face_rgb[1]) / 255.0) * spec.shade * warm[1],
                            (f32::from(face_rgb[2]) / 255.0) * spec.shade * warm[2],
                        ];
                        let alpha = f32::from(mat.alpha) / 255.0;
                        let pass = if is_lod_translucent(mat) {
                            RenderPass::Translucent
                        } else {
                            RenderPass::Opaque
                        };
                        buckets.for_pass_mut(pass).push_quad_raw(
                            positions,
                            [[alpha, light_factor]; 4],
                            [0.0; 4],
                            [tint; 4],
                            false,
                        );

                        iu += w;
                    }
                }
            }
        }
    }

    buckets.into_ordered()
}

#[inline]
fn face_grid_dims(face_idx: usize) -> (usize, usize, usize) {
    match face_idx {
        0 | 1 => (LOD_SLICE_Y, LOD_SECTION_XZ, LOD_SECTION_XZ),
        _ => (LOD_SECTION_XZ, LOD_SECTION_XZ, LOD_SLICE_Y),
    }
}

#[inline]
fn lod_slice_to_local(
    face_idx: usize,
    slice_pos: usize,
    iu: usize,
    iv: usize,
) -> (usize, usize, usize) {
    match face_idx {
        0 | 1 => (iu, slice_pos, iv),
        2 | 3 => (iu, iv, slice_pos),
        _ => (slice_pos, iv, iu),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn lod_greedy_bounds(
    face_idx: usize,
    slice_pos: usize,
    iu: usize,
    iv: usize,
    w: usize,
    h: usize,
    s: i32,
    wx_sec: i32,
    wy_slice: i32,
    wz_sec: i32,
) -> ([f32; 3], [f32; 3]) {
    let sf = s as f32;
    match face_idx {
        0 | 1 => {
            let x0 = (wx_sec + (iu as i32) * s) as f32;
            let y0 = (wy_slice + (slice_pos as i32) * s) as f32;
            let z0 = (wz_sec + (iv as i32) * s) as f32;
            ([x0, y0, z0], [x0 + (w as i32 * s) as f32, y0 + sf, z0 + (h as i32 * s) as f32])
        }
        2 | 3 => {
            let x0 = (wx_sec + (iu as i32) * s) as f32;
            let y0 = (wy_slice + (iv as i32) * s) as f32;
            let z0 = (wz_sec + (slice_pos as i32) * s) as f32;
            ([x0, y0, z0], [x0 + (w as i32 * s) as f32, y0 + (h as i32 * s) as f32, z0 + sf])
        }
        _ => {
            let x0 = (wx_sec + (slice_pos as i32) * s) as f32;
            let y0 = (wy_slice + (iv as i32) * s) as f32;
            let z0 = (wz_sec + (iu as i32) * s) as f32;
            ([x0, y0, z0], [x0 + sf, y0 + (h as i32 * s) as f32, z0 + (w as i32 * s) as f32])
        }
    }
}

#[inline]
fn slice_light(
    slice: &LodSlice,
    idx: usize,
    has_any_light: bool,
    has_skylight: bool,
    min_slice_y: i16,
) -> u8 {
    if slice.light.len() == SLICE_VOXELS {
        slice.light[idx]
    } else if !has_any_light || (slice.voxel_indices.is_empty() && has_skylight && slice.slice_y > min_slice_y) {
        0xF0
    } else {
        0x00
    }
}

fn is_above_opaque_or_hidden(
    lookup: &LodLookup<'_>,
    slice: &LodSlice,
    lx: usize,
    ly: usize,
    lz: usize,
) -> bool {
    let above_idx = if ly + 1 < LOD_SLICE_Y {
        let idx = (ly + 1) * LOD_SECTION_XZ * LOD_SECTION_XZ + lz * LOD_SECTION_XZ + lx;
        slice.voxel_indices[idx]
    } else {
        let idx = lz * LOD_SECTION_XZ + lx;
        match slice
            .slice_y
            .checked_add(1)
            .and_then(|y| lookup.slices_by_y.get(&y).copied())
        {
            Some(above_slice) if above_slice.voxel_indices.len() == SLICE_VOXELS => {
                above_slice.voxel_indices[idx]
            }
            _ => LOD_AIR_IDX,
        }
    };
    above_idx == LOD_HIDDEN_IDX
        || (above_idx >= 2
            && lookup
                .section
                .materials
                .get(usize::from(above_idx - 2))
                .is_some_and(|m| (m.flags & LOD_FLAG_OPAQUE) != 0))
}

fn neighbor_state<'a>(
    self_lookup: &LodLookup<'a>,
    nbrs: &NeighborLookups<'a>,
    clip: &LodClip,
    clipped_xz: &[bool; LOD_SECTION_XZ * LOD_SECTION_XZ],
    slice: &'a LodSlice,
    local: [usize; 3],
    normal: [i32; 3],
) -> NeighborState<'a> {
    let nx = local[0] as i32 + normal[0];
    let ny = local[1] as i32 + normal[1];
    let nz = local[2] as i32 + normal[2];
    let default_sky_light = if !self_lookup.has_any_light || self_lookup.has_skylight {
        0xF0
    } else {
        0x00
    };

    if nx < 0 || nx >= LOD_SECTION_XZ as i32 || nz < 0 || nz >= LOD_SECTION_XZ as i32 {
        if clip.contains_cell(nx, nz) {
            return NeighborState::Cell {
                idx: LOD_AIR_IDX,
                mat: None,
                light: default_sky_light,
            };
        }

        let (nbr_lookup, nxu, nzu) = if nx < 0 {
            (nbrs.neg_x.as_ref(), LOD_SECTION_XZ - 1, local[2])
        } else if nx >= LOD_SECTION_XZ as i32 {
            (nbrs.pos_x.as_ref(), 0, local[2])
        } else if nz < 0 {
            (nbrs.neg_z.as_ref(), local[0], LOD_SECTION_XZ - 1)
        } else {
            (nbrs.pos_z.as_ref(), local[0], 0)
        };
        let Some(nbr) = nbr_lookup else {
            return NeighborState::MissingSection;
        };

        let target_slice = nbr.slices_by_y.get(&slice.slice_y).copied();
        let nidx = local[1] * LOD_SECTION_XZ * LOD_SECTION_XZ + nzu * LOD_SECTION_XZ + nxu;
        let nbr_default_sky = if (!self_lookup.has_any_light && !nbr.has_any_light)
            || self_lookup.has_skylight
            || nbr.has_skylight
        {
            0xF0
        } else {
            0x00
        };
        let light = match target_slice {
            Some(ts) => slice_light(ts, nidx, nbr.has_any_light, nbr.has_skylight, nbr.min_slice_y),
            None => {
                if nbr.section.slices.is_empty() || slice.slice_y >= nbr.min_slice_y {
                    nbr_default_sky
                } else {
                    0x00
                }
            }
        };
        let idx = match target_slice {
            Some(ts) if ts.voxel_indices.len() == SLICE_VOXELS => ts.voxel_indices[nidx],
            _ => LOD_AIR_IDX,
        };
        let mat = (idx >= 2)
            .then(|| nbr.section.materials.get(usize::from(idx - 2)))
            .flatten();
        return NeighborState::Cell { idx, mat, light };
    }

    let (target_slice, target_slice_y, ty) = if ny < 0 {
        let sy = slice.slice_y.saturating_sub(1);
        let found = slice
            .slice_y
            .checked_sub(1)
            .and_then(|y| self_lookup.slices_by_y.get(&y).copied());
        (found, sy, LOD_SLICE_Y - 1)
    } else if ny >= LOD_SLICE_Y as i32 {
        let sy = slice.slice_y.saturating_add(1);
        let found = slice
            .slice_y
            .checked_add(1)
            .and_then(|y| self_lookup.slices_by_y.get(&y).copied());
        (found, sy, 0)
    } else {
        (Some(slice), slice.slice_y, ny as usize)
    };

    let nxu = nx as usize;
    let nzu = nz as usize;
    let nidx = ty * LOD_SECTION_XZ * LOD_SECTION_XZ + nzu * LOD_SECTION_XZ + nxu;
    let light = match target_slice {
        Some(ts) => slice_light(
            ts,
            nidx,
            self_lookup.has_any_light,
            self_lookup.has_skylight,
            self_lookup.min_slice_y,
        ),
        None => {
            if target_slice_y >= self_lookup.min_slice_y {
                default_sky_light
            } else {
                0x00
            }
        }
    };

    if clipped_xz[nzu * LOD_SECTION_XZ + nxu] {
        return NeighborState::Cell {
            idx: LOD_AIR_IDX,
            mat: None,
            light,
        };
    }

    let idx = match target_slice {
        Some(ts) if ts.voxel_indices.len() == SLICE_VOXELS => ts.voxel_indices[nidx],
        _ => LOD_AIR_IDX,
    };
    let mat = (idx >= 2)
        .then(|| self_lookup.section.materials.get(usize::from(idx - 2)))
        .flatten();
    NeighborState::Cell { idx, mat, light }
}

#[inline]
fn is_lod_translucent(mat: &LodMaterial) -> bool {
    (mat.flags & LOD_FLAG_WATER) != 0
        || (mat.alpha < 255 && (mat.flags & (LOD_FLAG_OPAQUE | LOD_FLAG_CUTOUT)) == 0)
}

#[inline]
fn is_face_culled(
    self_mat: &LodMaterial,
    face_idx: usize,
    nbr_idx: u16,
    nbr_mat: Option<&LodMaterial>,
) -> bool {
    if nbr_idx == LOD_HIDDEN_IDX {
        return true;
    }
    let Some(nbr_mat) = nbr_mat else {
        return false;
    };
    if (nbr_mat.flags & LOD_FLAG_OPAQUE) != 0 {
        return true;
    }
    let is_water = (self_mat.flags & LOD_FLAG_WATER) != 0;
    if is_lod_translucent(self_mat) {
        if is_water {
            return is_lod_translucent(nbr_mat);
        }
        return is_lod_translucent(nbr_mat)
            && (face_idx != 1 || (nbr_mat.flags & LOD_FLAG_WATER) == 0);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesher::FLOATS_PER_VERTEX;

    fn empty_slice(slice_y: i16) -> LodSlice {
        LodSlice {
            slice_y,
            voxel_indices: vec![LOD_AIR_IDX; SLICE_VOXELS],
            light: Vec::new(),
        }
    }

    fn set_voxel(slice: &mut LodSlice, lx: usize, ly: usize, lz: usize, val: u16) {
        slice.voxel_indices[ly * 1024 + lz * 32 + lx] = val;
    }

    #[test]
    fn greedy_merges_flat_lod_terrain_culls_hidden_and_sets_tile_rect_zero() {
        let grass_mat = LodMaterial {
            top_rgb: [100, 200, 80],
            side_rgb: [120, 90, 60],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
        };
        // Case 1: 4x4 flat terrain at y=1 encased below and on all 4 sides by LOD_HIDDEN_IDX.
        // Scale level = 1 -> s = 2 -> 4x4 voxels span 8x8 world blocks, greedy-merged into 1 top quad.
        let mut slice = empty_slice(0);
        for z in 2..=7 {
            for x in 2..=7 {
                set_voxel(&mut slice, x, 0, z, LOD_HIDDEN_IDX);
                if (3..=6).contains(&x) && (3..=6).contains(&z) {
                    set_voxel(&mut slice, x, 1, z, 2);
                } else {
                    set_voxel(&mut slice, x, 1, z, LOD_HIDDEN_IDX);
                }
            }
        }
        let section = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: vec![grass_mat.clone()],
            slices: vec![slice],
        };
        let mesh = mesh_lod_section(&section, 0, 0, 0, 0);
        assert_eq!(mesh.vertices.len(), 4 * FLOATS_PER_VERTEX);
        assert_eq!(mesh.indices.len(), 6);
        assert_eq!(mesh.opaque_index_count, 6);
        assert_eq!(mesh.cutout_index_count, 0);

        for k in 0..4 {
            let v = &mesh.vertices[k * FLOATS_PER_VERTEX..(k + 1) * FLOATS_PER_VERTEX];
            assert_eq!(&v[3..5], &[1.0, 1.0]);
            assert_eq!(&v[5..9], &[0.0, 0.0, 0.0, 0.0]);
            assert!((v[1] - 4.0).abs() < 1e-4);
            // top_rgb: [100, 200, 80] * 1.0 -> G > R > B
            assert!(v[10] > v[9] && v[9] > v[11]);
        }
        // Check span: x in 6..=14, z in 6..=14
        assert!((mesh.vertices[0] - 6.0).abs() < 1e-4);
        assert!((mesh.vertices[2 * FLOATS_PER_VERTEX] - 14.0).abs() < 1e-4);
        assert!((mesh.vertices[2 * FLOATS_PER_VERTEX + 2] - 14.0).abs() < 1e-4);

        // Case 2: Pure LOD_HIDDEN_IDX slice emits 0 faces.
        let hidden_section = LodSection {
            level: 2,
            sx: 0,
            sz: 0,
            materials: vec![grass_mat],
            slices: vec![LodSlice {
                slice_y: 0,
                voxel_indices: vec![LOD_HIDDEN_IDX; SLICE_VOXELS],
                light: Vec::new(),
            }],
        };
        let hidden_mesh = mesh_lod_section(&hidden_section, 0, 0, 0, 0);
        assert!(hidden_mesh.vertices.is_empty());
        assert!(hidden_mesh.indices.is_empty());
    }

    #[test]
    fn excludes_inner_clip_rectangle_and_separates_water_pass_and_emissive() {
        let stone = LodMaterial {
            top_rgb: [128, 128, 128],
            side_rgb: [64, 64, 64],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
        };
        let water = LodMaterial {
            top_rgb: [60, 120, 230],
            side_rgb: [40, 100, 210],
            alpha: 178,
            flags: LOD_FLAG_WATER,
        };
        let glow = LodMaterial {
            top_rgb: [255, 220, 120],
            side_rgb: [255, 200, 100],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE | LOD_FLAG_EMISSIVE,
        };

        // level = 2 -> s = 4 -> voxel (0,0,0) covers [0..4), center = (2, 2); voxel (4,0,4) covers [16..20), center = (18, 18)
        let mut slice = empty_slice(0);
        slice.light = vec![0x00; SLICE_VOXELS];
        // Stone inside clip [0, 16) x [0, 16) -> must be skipped completely.
        set_voxel(&mut slice, 0, 0, 0, 2);
        set_voxel(&mut slice, 3, 0, 3, 2);
        // Stone outside clip at (4, 0, 4) -> world x=[16..20), z=[16..20)
        set_voxel(&mut slice, 4, 0, 4, 2);
        // Adjacent water blocks at (6, 0, 4) and (7, 0, 4) -> shared interior face culled, greedy-merged top quad in translucent!
        set_voxel(&mut slice, 6, 0, 4, 3);
        set_voxel(&mut slice, 7, 0, 4, 3);
        // Emissive block in dark space at (10, 0, 4) -> full emissive despite 0x00 light!
        set_voxel(&mut slice, 10, 0, 4, 4);

        let section = LodSection {
            level: 2,
            sx: 0,
            sz: 0,
            materials: vec![stone, water, glow],
            slices: vec![slice],
        };
        let mesh = mesh_lod_section(&section, 0, 16, 0, 16);
        // 2 isolated opaque blocks (stone at 4,0,4 and glow at 10,0,4) = 12 quads = 72 opaque indices;
        // 2x1x1 water prism = 6 merged quads = 36 translucent indices.
        assert_eq!(mesh.opaque_index_count, 72);
        assert_eq!(mesh.cutout_index_count, 0);
        assert_eq!(mesh.indices.len(), 72 + 36);

        // No vertices exist inside [0..16) x [0..16).
        for v in mesh.vertices.chunks_exact(FLOATS_PER_VERTEX) {
            assert!(v[0] >= 16.0 || v[2] >= 16.0);
            assert_eq!(&v[5..9], &[0.0, 0.0, 0.0, 0.0]);
        }

        // Translucent water vertices carry alpha = 178/255 in local_uv.x.
        let water_first_idx = mesh.indices[72] as usize * FLOATS_PER_VERTEX;
        assert!((mesh.vertices[water_first_idx + 3] - (178.0 / 255.0)).abs() < 1e-5);

        // Emissive block top at x=[40..44) carries light_factor=1.0 vs dark stone light_factor=0.16.
        let find_top_r_and_light = |x_start: f32| -> (f32, f32) {
            mesh.indices
                .chunks_exact(6)
                .find_map(|tri| {
                    let v0 = &mesh.vertices[tri[0] as usize * FLOATS_PER_VERTEX..];
                    let v2 = &mesh.vertices[tri[2] as usize * FLOATS_PER_VERTEX..];
                    ((v0[1] - 4.0).abs() < 1e-4
                        && (v2[1] - 4.0).abs() < 1e-4
                        && (v0[0] - x_start).abs() < 1e-4)
                        .then_some((v0[9], v0[4]))
                })
                .unwrap()
        };
        let (stone_r, stone_light) = find_top_r_and_light(16.0);
        let (glow_r, glow_light) = find_top_r_and_light(40.0);
        assert!((stone_light - 0.16).abs() < 1e-4);
        assert!((glow_light - 1.0).abs() < 1e-4);
        assert!(glow_r * glow_light > stone_r * stone_light * 5.0);
    }

    #[test]
    fn cross_slice_culling_and_light_boundary_prevent_false_merge() {
        let mat = LodMaterial {
            top_rgb: [200, 200, 200],
            side_rgb: [100, 100, 100],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
        };
        let mut bot = empty_slice(0);
        bot.light = vec![0xF0; SLICE_VOXELS];
        let mut top = empty_slice(1);
        top.light = vec![0xF0; SLICE_VOXELS];

        // Stack (2, 15, 2) in slice 0 directly under (2, 0, 2) in slice 1 -> shared y=16 face culled.
        set_voxel(&mut bot, 2, 15, 2, 2);
        set_voxel(&mut top, 2, 0, 2, 2);

        // Two adjacent voxels at (8, 0, 2) and (9, 0, 2) with different light (0xF0 vs 0x40) -> do not greedy-merge.
        set_voxel(&mut bot, 8, 0, 2, 2);
        set_voxel(&mut bot, 9, 0, 2, 2);
        bot.light[1024 + 2 * 32 + 9] = 0x40; // air above (9,0,2)
        bot.light[2 * 32 + 9] = 0x40; // self (9,0,2)

        let section = LodSection {
            level: 0,
            sx: 0,
            sz: 0,
            materials: vec![mat],
            slices: vec![bot, top],
        };
        let mesh = mesh_lod_section(&section, 0, 0, 0, 0);
        // Verify ZERO quads at y = 16.0 across x=2..3, z=2..3.
        let seam_y16 = mesh.indices.chunks_exact(6).filter(|tri| {
            [0, 1, 2, 5].iter().all(|&k| {
                let v = &mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                (v[1] - 16.0).abs() < 1e-4 && (2.0..=3.0).contains(&v[0])
            })
        });
        assert_eq!(seam_y16.count(), 0);

        // Verify top faces at (8,0,2) and (9,0,2) at y=1.0 stayed split (2 distinct quads with different light_factor).
        let split_tops: Vec<f32> = mesh
            .indices
            .chunks_exact(6)
            .filter_map(|tri| {
                let v0 = &mesh.vertices[tri[0] as usize * FLOATS_PER_VERTEX..];
                let v2 = &mesh.vertices[tri[2] as usize * FLOATS_PER_VERTEX..];
                ((v0[1] - 1.0).abs() < 1e-4
                    && (v2[1] - 1.0).abs() < 1e-4
                    && (v0[2] - 2.0).abs() < 1e-4
                    && v0[0] >= 7.9
                    && v2[0] <= 10.1)
                    .then_some(v0[4])
            })
            .collect();
        assert_eq!(split_tops.len(), 2);
        assert!((split_tops[0] - split_tops[1]).abs() > 0.1);
    }

    #[test]
    fn cross_section_neighbors_eliminate_opaque_and_water_seam_faces() {
        let stone = LodMaterial {
            top_rgb: [120, 120, 120],
            side_rgb: [100, 100, 100],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
        };
        let water = LodMaterial {
            top_rgb: [60, 120, 230],
            side_rgb: [40, 100, 210],
            alpha: 178,
            flags: LOD_FLAG_WATER,
        };
        let ice = LodMaterial {
            top_rgb: [160, 200, 255],
            side_rgb: [150, 190, 245],
            alpha: 200,
            flags: 0,
        };

        let mut sa = empty_slice(0);
        set_voxel(&mut sa, 31, 1, 5, 2); // stone
        set_voxel(&mut sa, 31, 1, 10, 3); // water
        set_voxel(&mut sa, 31, 1, 14, 4); // ice
        set_voxel(&mut sa, 31, 1, 20, 2); // stone facing air in neighbor
        set_voxel(&mut sa, 10, 1, 31, 2); // stone facing +Z neighbor
        let sec_a = LodSection {
            level: 0,
            sx: 0,
            sz: 0,
            materials: vec![stone.clone(), water.clone(), ice.clone()],
            slices: vec![sa],
        };

        // Reverse palette order in pos_x neighbor to verify material-based (not index-based) culling.
        let mut sb = empty_slice(0);
        set_voxel(&mut sb, 0, 1, 5, 4); // stone
        set_voxel(&mut sb, 0, 1, 10, 3); // water
        set_voxel(&mut sb, 0, 1, 14, 2); // ice
        let sec_b = LodSection {
            level: 0,
            sx: 1,
            sz: 0,
            materials: vec![ice, water, stone.clone()],
            slices: vec![sb],
        };

        let mut sz = empty_slice(0);
        set_voxel(&mut sz, 10, 1, 0, 2);
        let sec_z = LodSection {
            level: 0,
            sx: 0,
            sz: 1,
            materials: vec![stone],
            slices: vec![sz],
        };

        let mesh = mesh_lod_section_with_neighbors(
            &sec_a,
            LodNeighbors {
                pos_x: Some(&sec_b),
                pos_z: Some(&sec_z),
                ..Default::default()
            },
            0,
            0,
            0,
            0,
            0,
        );

        let seam_x32_matched = mesh.indices.chunks_exact(6).filter(|tri| {
            [0, 1, 2, 5].iter().all(|&k| {
                let v = &mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                (v[0] - 32.0).abs() < 1e-4 && v[2] <= 16.0
            })
        });
        assert_eq!(seam_x32_matched.count(), 0);

        let exposed_x32_cliff = mesh.indices.chunks_exact(6).filter(|tri| {
            [0, 1, 2, 5].iter().all(|&k| {
                let v = &mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                (v[0] - 32.0).abs() < 1e-4 && v[2] >= 19.9 && v[2] <= 21.1
            })
        });
        assert_eq!(exposed_x32_cliff.count(), 1);

        let seam_z32 = mesh.indices.chunks_exact(6).filter(|tri| {
            [0, 1, 2, 5].iter().all(|&k| {
                let v = &mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                (v[2] - 32.0).abs() < 1e-4
            })
        });
        assert_eq!(seam_z32.count(), 0);
    }

    #[test]
    fn unknown_neighbor_culls_water_and_underground_borders_but_keeps_surface_rim() {
        let stone = LodMaterial {
            top_rgb: [128, 128, 128],
            side_rgb: [96, 96, 96],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
        };
        let water = LodMaterial {
            top_rgb: [60, 120, 230],
            side_rgb: [40, 100, 210],
            alpha: 178,
            flags: LOD_FLAG_WATER,
        };
        let mut s0 = empty_slice(0);
        set_voxel(&mut s0, 31, 0, 4, 2); // underground (stone directly above) -> border culled
        set_voxel(&mut s0, 31, 1, 4, 2); // surface rim (air above) -> border kept
        set_voxel(&mut s0, 31, 15, 6, 2); // underground across slice boundary (hidden above) -> culled
        set_voxel(&mut s0, 31, 1, 10, 3); // water border -> culled

        let mut s1 = empty_slice(1);
        set_voxel(&mut s1, 31, 0, 6, LOD_HIDDEN_IDX);

        let section = LodSection {
            level: 0,
            sx: 0,
            sz: 0,
            materials: vec![stone, water],
            slices: vec![s0, s1],
        };
        let mesh = mesh_lod_section_with_neighbors(&section, LodNeighbors::default(), 0, 0, 0, 0, 0);

        let x32_quads: Vec<[f32; 4]> = mesh
            .indices
            .chunks_exact(6)
            .filter_map(|tri| {
                let all_x32 = [0, 1, 2, 5].iter().all(|&k| {
                    let v = &mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                    (v[0] - 32.0).abs() < 1e-4
                });
                if !all_x32 {
                    return None;
                }
                let ys = [0, 1, 2, 5]
                    .map(|k| mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX + 1]);
                let zs = [0, 1, 2, 5]
                    .map(|k| mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX + 2]);
                Some([
                    ys.into_iter().fold(f32::INFINITY, f32::min),
                    ys.into_iter().fold(f32::NEG_INFINITY, f32::max),
                    zs.into_iter().fold(f32::INFINITY, f32::min),
                    zs.into_iter().fold(f32::NEG_INFINITY, f32::max),
                ])
            })
            .collect();

        // Only the exposed surface rim at y=1..2, z=4..5 stays on x=32.
        assert_eq!(x32_quads.len(), 1);
        assert!((x32_quads[0][0] - 1.0).abs() < 1e-4);
        assert!((x32_quads[0][1] - 2.0).abs() < 1e-4);
        assert!((x32_quads[0][2] - 4.0).abs() < 1e-4);
        assert!((x32_quads[0][3] - 5.0).abs() < 1e-4);
    }

    #[test]
    fn quad_mask_excludes_masked_quadrants_and_emits_light_factor_and_warm_tint() {
        let white = LodMaterial {
            top_rgb: [255, 255, 255],
            side_rgb: [255, 255, 255],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
        };
        let mut slice = empty_slice(0);
        slice.light = vec![0x00; SLICE_VOXELS];
        // Q0 (2,0,2): blk=10 -> warm tint + light_level_curve(10)
        set_voxel(&mut slice, 2, 0, 2, 2);
        slice.light[1024 + 2 * 32 + 2] = 0x0A;
        // Q1 (20,0,2): sky=15 -> neutral tint + 1.0
        set_voxel(&mut slice, 20, 0, 2, 2);
        slice.light[1024 + 2 * 32 + 20] = 0xF0;
        // Q2 (2,0,20): 0x00 -> neutral tint + 0.16
        set_voxel(&mut slice, 2, 0, 20, 2);
        // Q3 (20,0,20): blk=3 (<4) -> neutral tint + light_level_curve(3)
        set_voxel(&mut slice, 20, 0, 20, 2);
        slice.light[1024 + 20 * 32 + 20] = 0x03;

        let section = LodSection {
            level: 0,
            sx: 0,
            sz: 0,
            materials: vec![white],
            slices: vec![slice],
        };

        // Mask Q0 (bit 0) + Q2 (bit 2) -> only Q1 and Q3 remain.
        let mesh_east =
            mesh_lod_section_with_neighbors(&section, LodNeighbors::default(), 0, 0, 0, 0, 0b0101);
        assert_eq!(mesh_east.indices.len(), 72);
        for v in mesh_east.vertices.chunks_exact(FLOATS_PER_VERTEX) {
            assert!(v[0] >= 16.0);
        }

        let find_top = |mesh: &MeshBuffers, x0: f32, z0: f32| -> ([f32; 2], [f32; 3]) {
            mesh.indices
                .chunks_exact(6)
                .find_map(|tri| {
                    let v0 = &mesh.vertices[tri[0] as usize * FLOATS_PER_VERTEX..];
                    let v2 = &mesh.vertices[tri[2] as usize * FLOATS_PER_VERTEX..];
                    ((v0[1] - 1.0).abs() < 1e-4
                        && (v2[1] - 1.0).abs() < 1e-4
                        && (v0[0] - x0).abs() < 1e-4
                        && (v0[2] - z0).abs() < 1e-4)
                        .then_some(([v0[3], v0[4]], [v0[9], v0[10], v0[11]]))
                })
                .unwrap()
        };

        let (q1_uv, q1_tint) = find_top(&mesh_east, 20.0, 2.0);
        assert!((q1_uv[0] - 1.0).abs() < 1e-5 && (q1_uv[1] - 1.0).abs() < 1e-5);
        assert_eq!(q1_tint, [1.0, 1.0, 1.0]);

        let (q3_uv, q3_tint) = find_top(&mesh_east, 20.0, 20.0);
        assert!((q3_uv[1] - light_level_curve(3)).abs() < 1e-5);
        assert_eq!(q3_tint, [1.0, 1.0, 1.0]);

        // Mask Q1 (bit 1) + Q3 (bit 3) -> only Q0 and Q2 remain.
        let mesh_west =
            mesh_lod_section_with_neighbors(&section, LodNeighbors::default(), 0, 0, 0, 0, 0b1010);
        assert_eq!(mesh_west.indices.len(), 72);
        for v in mesh_west.vertices.chunks_exact(FLOATS_PER_VERTEX) {
            assert!(v[0] <= 16.0);
        }

        let (q0_uv, q0_tint) = find_top(&mesh_west, 2.0, 2.0);
        assert!((q0_uv[1] - light_level_curve(10)).abs() < 1e-5);
        assert!((q0_tint[0] - 1.0).abs() < 1e-5);
        assert!((q0_tint[1] - 0.96).abs() < 1e-5);
        assert!((q0_tint[2] - 0.88).abs() < 1e-5);

        let (q2_uv, q2_tint) = find_top(&mesh_west, 2.0, 20.0);
        assert!((q2_uv[1] - 0.16).abs() < 1e-5);
        assert_eq!(q2_tint, [1.0, 1.0, 1.0]);

        let mesh_none =
            mesh_lod_section_with_neighbors(&section, LodNeighbors::default(), 0, 0, 0, 0, 0x0F);
        assert!(mesh_none.vertices.is_empty());
    }
}
