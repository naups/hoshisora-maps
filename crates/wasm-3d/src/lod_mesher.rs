use crate::mesher::{
    FACE_SPECS, MeshBuffers, PassBuckets, box_face_positions, light_level_curve,
};
use hoshisora_protocol::{
    LOD_AIR_IDX, LOD_FLAG_CUTOUT, LOD_FLAG_EMISSIVE, LOD_FLAG_OPAQUE, LOD_FLAG_WATER,
    LOD_HIDDEN_IDX, LOD_SECTION_XZ, LOD_SLICE_Y, LodMaterial, LodSection, LodSlice, RenderPass,
};

const SLICE_VOXELS: usize = LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y;
const MAX_MASK_LEN: usize = LOD_SECTION_XZ * LOD_SECTION_XZ;
const WATER_SURFACE_INSET: f32 = 0.125;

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
    y_bot_sub: i8,
    y_top_sub: u8,
    water_inset: bool,
}

struct LodLookup<'a> {
    section: &'a LodSection,
    slices_sorted: bool,
    min_slice_y: i16,
    has_any_light: bool,
    has_skylight: bool,
}

impl<'a> LodLookup<'a> {
    fn new(section: &'a LodSection) -> Self {
        let slices_sorted = section
            .slices
            .windows(2)
            .all(|w| w[0].slice_y < w[1].slice_y);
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
            slices_sorted,
            min_slice_y,
            has_any_light,
            has_skylight,
        }
    }

    #[inline]
    fn slice_at(&self, sy: i16) -> Option<&'a LodSlice> {
        if self.slices_sorted {
            self.section
                .slices
                .binary_search_by_key(&sy, |sl| sl.slice_y)
                .ok()
                .map(|idx| &self.section.slices[idx])
        } else {
            self.section.slices.iter().find(|sl| sl.slice_y == sy)
        }
    }
}

#[inline]
fn slice_top_sub(slice: &LodSlice, idx: usize, max_sub: u8) -> u8 {
    if slice.top_heights.len() == SLICE_VOXELS {
        (slice.top_heights[idx] + 1).min(max_sub)
    } else {
        max_sub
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
        top_sub: u8,
        clipped: bool,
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
    let step_y = (s / 16).max(1) as f32;
    let max_sub = s.min(16) as u8;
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
        if slice.voxel_indices.len() != SLICE_VOXELS
            || !slice.voxel_indices.iter().any(|&v| v >= 2)
        {
            continue;
        }
        let wy_slice = i32::from(slice.slice_y)
            .saturating_mul(LOD_SLICE_Y as i32)
            .saturating_mul(s);

        for face_idx in [0usize, 2, 3, 4, 5, 1] {
            let spec = &FACE_SPECS[face_idx];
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

                        let self_top_sub = slice_top_sub(slice, idx, max_sub);
                        let self_water_inset = (mat.flags & LOD_FLAG_WATER) != 0
                            && !is_above_water_or_opaque(&self_lookup, slice, lx, ly, lz);
                        let mut y_bot_sub: i8 = 0;
                        let mut y_top_sub: u8 = self_top_sub;
                        let water_inset = face_idx != 0 && self_water_inset;

                        let nbr_light = match neighbor_state(
                            &self_lookup,
                            &nbrs,
                            &clip,
                            &clipped_xz,
                            slice,
                            [lx, ly, lz],
                            spec.normal,
                            max_sub,
                        ) {
                            NeighborState::MissingSection => {
                                if is_lod_translucent(mat)
                                    || ((mat.flags & LOD_FLAG_OPAQUE) != 0
                                        && is_above_opaque_or_hidden(&self_lookup, slice, lx, ly, lz))
                                {
                                    continue;
                                }
                                if face_idx >= 2 && (mat.flags & LOD_FLAG_OPAQUE) != 0 {
                                    y_bot_sub = -(max_sub as i8);
                                }
                                default_sky_light
                            }
                            NeighborState::Cell {
                                idx: nbr_idx,
                                mat: nbr_mat,
                                light,
                                top_sub: nbr_top_sub,
                                clipped,
                            } => {
                                let culled = is_face_culled(mat, face_idx, nbr_idx, nbr_mat)
                                    && (face_idx != 1 || self_top_sub >= max_sub)
                                    && (face_idx != 0
                                        || is_lod_translucent(mat)
                                        || nbr_top_sub >= max_sub);
                                if culled {
                                    if face_idx >= 2
                                        && !is_lod_translucent(mat)
                                        && nbr_top_sub < self_top_sub
                                    {
                                        y_bot_sub = nbr_top_sub as i8;
                                        y_top_sub = self_top_sub;
                                    } else if clipped
                                        && face_idx >= 2
                                        && (mat.flags & LOD_FLAG_OPAQUE) != 0
                                        && !is_above_opaque_or_hidden(&self_lookup, slice, lx, ly, lz)
                                    {
                                        y_bot_sub = -(max_sub as i8);
                                        y_top_sub = self_top_sub;
                                    } else {
                                        continue;
                                    }
                                } else if clipped
                                    && face_idx >= 2
                                    && (mat.flags & LOD_FLAG_OPAQUE) != 0
                                    && !is_above_opaque_or_hidden(&self_lookup, slice, lx, ly, lz)
                                    && !is_below_opaque_or_hidden(&self_lookup, slice, lx, ly, lz)
                                {
                                    y_bot_sub = -(max_sub as i8);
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
                            y_bot_sub,
                            y_top_sub,
                            water_inset,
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
                        let allow_v_merge = face_idx <= 1
                            || (cell.y_bot_sub == 0
                                && cell.y_top_sub == max_sub
                                && !cell.water_inset);
                        let mut h = 1usize;
                        if allow_v_merge {
                            while iv + h < v_len
                                && mask[(iv + h) * u_len + iu..][..w]
                                    .iter()
                                    .all(|&m| m == Some(cell))
                            {
                                h += 1;
                            }
                        }
                        for dy in 0..h {
                            mask[(iv + dy) * u_len + iu..][..w].fill(None);
                        }

                        let mat = &section.materials[usize::from(cell.mat_idx)];
                        let (min_pt, max_pt) = lod_greedy_bounds(
                            face_idx,
                            slice_pos,
                            iu,
                            iv,
                            w,
                            h,
                            s,
                            step_y,
                            cell.y_bot_sub,
                            cell.y_top_sub,
                            cell.water_inset,
                            wx_sec,
                            wy_slice,
                            wz_sec,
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
    step_y: f32,
    y_bot_sub: i8,
    y_top_sub: u8,
    water_inset: bool,
    wx_sec: i32,
    wy_slice: i32,
    wz_sec: i32,
) -> ([f32; 3], [f32; 3]) {
    let sf = s as f32;
    let inset = if water_inset { WATER_SURFACE_INSET } else { 0.0 };
    match face_idx {
        0 | 1 => {
            let x0 = (wx_sec + (iu as i32) * s) as f32;
            let y0 = (wy_slice + (slice_pos as i32) * s) as f32;
            let z0 = (wz_sec + (iv as i32) * s) as f32;
            let y1 = if face_idx == 1 {
                y0 + f32::from(y_top_sub) * step_y - inset
            } else {
                y0 + sf
            };
            ([x0, y0, z0], [x0 + (w as i32 * s) as f32, y1, z0 + (h as i32 * s) as f32])
        }
        2 | 3 => {
            let x0 = (wx_sec + (iu as i32) * s) as f32;
            let y_base = (wy_slice + (iv as i32) * s) as f32;
            let z0 = (wz_sec + (slice_pos as i32) * s) as f32;
            let y0 = y_base + f32::from(y_bot_sub) * step_y;
            let y1 = if h == 1 {
                y_base + f32::from(y_top_sub) * step_y - inset
            } else {
                y_base + (h as i32 * s) as f32
            };
            ([x0, y0, z0], [x0 + (w as i32 * s) as f32, y1, z0 + sf])
        }
        _ => {
            let x0 = (wx_sec + (slice_pos as i32) * s) as f32;
            let y_base = (wy_slice + (iv as i32) * s) as f32;
            let z0 = (wz_sec + (iu as i32) * s) as f32;
            let y0 = y_base + f32::from(y_bot_sub) * step_y;
            let y1 = if h == 1 {
                y_base + f32::from(y_top_sub) * step_y - inset
            } else {
                y_base + (h as i32 * s) as f32
            };
            ([x0, y0, z0], [x0 + sf, y1, z0 + (w as i32 * s) as f32])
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

fn above_voxel_idx(
    lookup: &LodLookup<'_>,
    slice: &LodSlice,
    lx: usize,
    ly: usize,
    lz: usize,
) -> u16 {
    if ly + 1 < LOD_SLICE_Y {
        let idx = (ly + 1) * LOD_SECTION_XZ * LOD_SECTION_XZ + lz * LOD_SECTION_XZ + lx;
        slice.voxel_indices[idx]
    } else {
        let idx = lz * LOD_SECTION_XZ + lx;
        match slice.slice_y.checked_add(1).and_then(|y| lookup.slice_at(y)) {
            Some(above_slice) if above_slice.voxel_indices.len() == SLICE_VOXELS => {
                above_slice.voxel_indices[idx]
            }
            _ => LOD_AIR_IDX,
        }
    }
}

fn is_above_opaque_or_hidden(
    lookup: &LodLookup<'_>,
    slice: &LodSlice,
    lx: usize,
    ly: usize,
    lz: usize,
) -> bool {
    let above_idx = above_voxel_idx(lookup, slice, lx, ly, lz);
    above_idx == LOD_HIDDEN_IDX
        || (above_idx >= 2
            && lookup
                .section
                .materials
                .get(usize::from(above_idx - 2))
                .is_some_and(|m| (m.flags & LOD_FLAG_OPAQUE) != 0))
}

fn below_voxel_idx(
    lookup: &LodLookup<'_>,
    slice: &LodSlice,
    lx: usize,
    ly: usize,
    lz: usize,
) -> u16 {
    if ly > 0 {
        let idx = (ly - 1) * LOD_SECTION_XZ * LOD_SECTION_XZ + lz * LOD_SECTION_XZ + lx;
        slice.voxel_indices[idx]
    } else {
        let idx = (LOD_SLICE_Y - 1) * LOD_SECTION_XZ * LOD_SECTION_XZ + lz * LOD_SECTION_XZ + lx;
        match slice.slice_y.checked_sub(1).and_then(|y| lookup.slice_at(y)) {
            Some(below_slice) if below_slice.voxel_indices.len() == SLICE_VOXELS => {
                below_slice.voxel_indices[idx]
            }
            _ => LOD_AIR_IDX,
        }
    }
}

fn is_below_opaque_or_hidden(
    lookup: &LodLookup<'_>,
    slice: &LodSlice,
    lx: usize,
    ly: usize,
    lz: usize,
) -> bool {
    let below_idx = below_voxel_idx(lookup, slice, lx, ly, lz);
    below_idx == LOD_HIDDEN_IDX
        || (below_idx >= 2
            && lookup
                .section
                .materials
                .get(usize::from(below_idx - 2))
                .is_some_and(|m| (m.flags & LOD_FLAG_OPAQUE) != 0))
}

fn is_above_water_or_opaque(
    lookup: &LodLookup<'_>,
    slice: &LodSlice,
    lx: usize,
    ly: usize,
    lz: usize,
) -> bool {
    let above_idx = above_voxel_idx(lookup, slice, lx, ly, lz);
    above_idx == LOD_HIDDEN_IDX
        || (above_idx >= 2
            && lookup
                .section
                .materials
                .get(usize::from(above_idx - 2))
                .is_some_and(|m| (m.flags & (LOD_FLAG_OPAQUE | LOD_FLAG_WATER)) != 0))
}

#[allow(clippy::too_many_arguments)]
fn neighbor_state<'a>(
    self_lookup: &LodLookup<'a>,
    nbrs: &NeighborLookups<'a>,
    clip: &LodClip,
    clipped_xz: &[bool; LOD_SECTION_XZ * LOD_SECTION_XZ],
    slice: &'a LodSlice,
    local: [usize; 3],
    normal: [i32; 3],
    max_sub: u8,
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

        let target_slice = nbr.slice_at(slice.slice_y);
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
        let top_sub = target_slice.map_or(max_sub, |ts| slice_top_sub(ts, nidx, max_sub));
        let mat = (idx >= 2)
            .then(|| nbr.section.materials.get(usize::from(idx - 2)))
            .flatten();
        return NeighborState::Cell {
            idx,
            mat,
            light,
            top_sub,
            clipped: normal[1] == 0 && clip.contains_cell(nx, nz),
        };
    }

    let (target_slice, target_slice_y, ty) = if ny < 0 {
        let sy = slice.slice_y.saturating_sub(1);
        let found = slice.slice_y.checked_sub(1).and_then(|y| self_lookup.slice_at(y));
        (found, sy, LOD_SLICE_Y - 1)
    } else if ny >= LOD_SLICE_Y as i32 {
        let sy = slice.slice_y.saturating_add(1);
        let found = slice.slice_y.checked_add(1).and_then(|y| self_lookup.slice_at(y));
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

    let idx = match target_slice {
        Some(ts) if ts.voxel_indices.len() == SLICE_VOXELS => ts.voxel_indices[nidx],
        _ => LOD_AIR_IDX,
    };
    let top_sub = target_slice.map_or(max_sub, |ts| slice_top_sub(ts, nidx, max_sub));
    let mat = (idx >= 2)
        .then(|| self_lookup.section.materials.get(usize::from(idx - 2)))
        .flatten();
    NeighborState::Cell {
        idx,
        mat,
        light,
        top_sub,
        clipped: normal[1] == 0 && clipped_xz[nzu * LOD_SECTION_XZ + nxu],
    }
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
            return is_lod_translucent(nbr_mat)
                || (face_idx != 1 && (nbr_mat.flags & LOD_FLAG_CUTOUT) != 0);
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
            top_heights: Vec::new(),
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
                top_heights: Vec::new(),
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

        // Exposed surface rim at y=1..2, z=4..5 emits a 1-voxel downward skirt (y=0.0..2.0) on x=32.
        assert_eq!(x32_quads.len(), 1);
        assert!((x32_quads[0][0] - 0.0).abs() < 1e-4);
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

    #[test]
    fn hlod_v2_exact_top_heights_water_inset_step_faces_and_clipped_skirts() {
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

        // L1 (s = 2): slice_y = 1, ly = 15 -> wy_voxel = 32 + 30 = 62 (covers Y = [62..64)).
        let mut s = empty_slice(1);
        s.top_heights = vec![0u8; SLICE_VOXELS];
        // Flat ground y=62 (top_height = 0 -> top = 63.0) at (2, 15, 2) and (3, 15, 2),
        // bordering clipped L0 at x < 4 (voxel lx=0..1 clipped -> (2,15,2) at wx=4..6 borders Clipped at wx=4).
        set_voxel(&mut s, 2, 15, 2, 2);
        s.top_heights[15 * 1024 + 2 * 32 + 2] = 0; // top = 63.0
        set_voxel(&mut s, 3, 15, 2, 2);
        s.top_heights[15 * 1024 + 2 * 32 + 3] = 1; // top = 64.0 (1-block step up!)
        // Surface water at (6, 15, 2) with top_height = 0 -> top = 62.875.
        set_voxel(&mut s, 6, 15, 2, 3);
        s.top_heights[15 * 1024 + 2 * 32 + 6] = 0;

        let section = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: vec![stone, water],
            slices: vec![s],
        };
        let mesh = mesh_lod_section(&section, 0, 4, 0, 16);

        // Verify top (+Y) heights: 63.0 at x=4..6, 64.0 at x=6..8, 62.875 for water at x=12..14.
        let mut tops = Vec::new();
        for tri in mesh.indices.chunks_exact(6) {
            let v0 = &mesh.vertices[tri[0] as usize * FLOATS_PER_VERTEX..];
            let v1 = &mesh.vertices[tri[1] as usize * FLOATS_PER_VERTEX..];
            let v2 = &mesh.vertices[tri[2] as usize * FLOATS_PER_VERTEX..];
            if (v0[1] - v1[1]).abs() < 1e-4 && (v0[1] - v2[1]).abs() < 1e-4 && (v2[0] - v0[0]).abs() > 0.5 && (v2[2] - v0[2]).abs() > 0.5 {
                tops.push((v0[0], v0[1]));
            }
        }
        assert!(tops.iter().any(|&(x, y)| (x - 4.0).abs() < 1e-4 && (y - 63.0).abs() < 1e-4));
        assert!(tops.iter().any(|&(x, y)| (x - 6.0).abs() < 1e-4 && (y - 64.0).abs() < 1e-4));
        assert!(tops.iter().any(|&(x, y)| (x - 12.0).abs() < 1e-4 && (y - 62.875).abs() < 1e-4));

        // Verify step face at x=6.0 spans y = 63.0..64.0 (NOT culled and NOT full 62..64).
        let step_quad = mesh.indices.chunks_exact(6).find(|tri| {
            [0, 1, 2, 5].iter().all(|&k| {
                let v = &mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                (v[0] - 6.0).abs() < 1e-4
            })
        }).expect("step face at x=6.0 missing");
        let step_ys: Vec<f32> = [0, 1, 2, 5]
            .iter()
            .map(|&k| mesh.vertices[step_quad[k] as usize * FLOATS_PER_VERTEX + 1])
            .collect();
        let step_min_y = step_ys.iter().copied().fold(f32::INFINITY, f32::min);
        let step_max_y = step_ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!((step_min_y - 63.0).abs() < 1e-4);
        assert!((step_max_y - 64.0).abs() < 1e-4);

        // Verify clipped border at x=4.0 emits a 1-voxel downward skirt (62.0 - 2.0 = 60.0 .. 63.0).
        let skirt_quad = mesh.indices.chunks_exact(6).find(|tri| {
            [0, 1, 2, 5].iter().all(|&k| {
                let v = &mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                (v[0] - 4.0).abs() < 1e-4
            })
        }).expect("skirt quad at x=4.0 missing");
        let skirt_min_y = [0, 1, 2, 5]
            .iter()
            .map(|&k| mesh.vertices[skirt_quad[k] as usize * FLOATS_PER_VERTEX + 1])
            .fold(f32::INFINITY, f32::min);
        assert!((skirt_min_y - 60.0).abs() < 1e-4);

        // Verify tight MeshBuffers.bounds wraps the actual geometry (not [0,0,0]).
        assert!((mesh.bounds[0] - 4.0).abs() < 1e-4);
        assert!((mesh.bounds[1] - 60.0).abs() < 1e-4);
        assert!((mesh.bounds[2] - 4.0).abs() < 1e-4);
        assert!((mesh.bounds[3] - 14.0).abs() < 1e-4);
        assert!((mesh.bounds[4] - 64.0).abs() < 1e-4);
        assert!((mesh.bounds[5] - 6.0).abs() < 1e-4);
    }

    #[test]
    fn clipped_border_culls_water_and_underground_keeps_surface_skirt_and_overhangs() {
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

        // L1 (s = 2): clip x < 4 (lx = 0..1 clipped).
        let mut s = empty_slice(0);
        // Stone column at lx=2 (bordering clipped lx=1): underground at ly=1 (clipped neighbor also stone), surface at ly=2 (clipped neighbor also stone).
        set_voxel(&mut s, 1, 1, 2, 2);
        set_voxel(&mut s, 1, 2, 2, 2);
        set_voxel(&mut s, 2, 1, 2, 2);
        set_voxel(&mut s, 2, 2, 2, 2);
        // Water column at lx=2, lz=5 bordering clipped water at lx=1, lz=5 -> 0 border curtains!
        set_voxel(&mut s, 1, 2, 5, 3);
        set_voxel(&mut s, 2, 2, 5, 3);
        // Overhang at (6, 4, 6) with top_heights=0 (sub_top=1 < max_sub=2) directly under (6, 5, 6) -> +Y and -Y faces NOT culled!
        s.top_heights = vec![1u8; SLICE_VOXELS];
        set_voxel(&mut s, 6, 4, 6, 2);
        s.top_heights[4 * 1024 + 6 * 32 + 6] = 0;
        set_voxel(&mut s, 6, 5, 6, 2);

        let section = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: vec![stone, water],
            slices: vec![s],
        };
        let mesh = mesh_lod_section(&section, 0, 4, 0, 16);

        // Border x=4.0 at z=10..12 (water) must have ZERO quads; at z=4..6 (stone) must have ONLY 1 skirt quad at surface ly=2 (y=2..6), zero at underground ly=1.
        let x4_quads: Vec<[f32; 4]> = mesh
            .indices
            .chunks_exact(6)
            .filter_map(|tri| {
                let all_x4 = [0, 1, 2, 5].iter().all(|&k| {
                    let v = &mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                    (v[0] - 4.0).abs() < 1e-4
                });
                if !all_x4 {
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
        assert_eq!(x4_quads.len(), 1);
        assert!((x4_quads[0][0] - 2.0).abs() < 1e-4);
        assert!((x4_quads[0][1] - 6.0).abs() < 1e-4);
        assert!((x4_quads[0][2] - 4.0).abs() < 1e-4);
        assert!((x4_quads[0][3] - 6.0).abs() < 1e-4);

        // Overhang faces at x=12..14, z=12..14: top of (6,4,6) at y=9.0 and bottom of (6,5,6) at y=10.0 must both exist.
        let has_y_plane = |target_y: f32| -> bool {
            mesh.indices.chunks_exact(6).any(|tri| {
                [0, 1, 2, 5].iter().all(|&k| {
                    let v = &mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                    (v[1] - target_y).abs() < 1e-4 && v[0] >= 11.9 && v[0] <= 14.1 && v[2] >= 11.9 && v[2] <= 14.1
                })
            })
        };
        assert!(has_y_plane(9.0));
        assert!(has_y_plane(10.0));
    }

    #[test]
    fn submerged_water_culls_side_and_bottom_faces_against_partial_seabed_and_cutout() {
        let seabed = LodMaterial {
            top_rgb: [130, 125, 120],
            side_rgb: [130, 125, 120],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
        };
        let water = LodMaterial {
            top_rgb: [44, 81, 158],
            side_rgb: [44, 81, 158],
            alpha: 176,
            flags: LOD_FLAG_WATER,
        };
        let kelp = LodMaterial {
            top_rgb: [40, 110, 60],
            side_rgb: [40, 110, 60],
            alpha: 255,
            flags: LOD_FLAG_CUTOUT,
        };

        // L1 (s = 2):
        // - Water at (2, 1, 2) with top_heights=1, surrounded horizontally by:
        //   - partial-height seabed at (3, 1, 2) with top_heights=0 (nbr_top_sub=1 < self_top_sub=2)
        //   - kelp cutout at (1, 1, 2)
        //   - water above at (2, 2, 2)
        // - Partial-height seabed at (2, 0, 2) directly below water (2, 1, 2) with top_heights=0
        let mut s = empty_slice(0);
        s.top_heights = vec![1u8; SLICE_VOXELS];
        set_voxel(&mut s, 2, 0, 2, 2); // seabed below water with th=0
        s.top_heights[2 * 32 + 2] = 0;
        set_voxel(&mut s, 2, 1, 2, 3); // submerged water
        set_voxel(&mut s, 3, 1, 2, 2); // adjacent seabed with th=0
        s.top_heights[1024 + 2 * 32 + 3] = 0;
        set_voxel(&mut s, 1, 1, 2, 4); // adjacent kelp cutout
        set_voxel(&mut s, 2, 2, 2, 3); // surface water above

        let section = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: vec![seabed, water, kelp],
            slices: vec![s],
        };
        let mesh = mesh_lod_section(&section, 0, 0, 0, 0);

        // Translucent pass must NOT emit any dark side quad at x=6.0 (against seabed th=0)
        // or at x=4.0 (against kelp), nor a bottom quad at y=2.0 (above seabed th=0)!
        let trans_indices = &mesh.indices[mesh.opaque_index_count as usize + mesh.cutout_index_count as usize..];
        for tri in trans_indices.chunks_exact(6) {
            let ys: Vec<f32> = [0, 1, 2, 5]
                .iter()
                .map(|&k| mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX + 1])
                .collect();
            let xs: Vec<f32> = [0, 1, 2, 5]
                .iter()
                .map(|&k| mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX])
                .collect();
            let submerged = ys.iter().all(|&y| y <= 4.01);
            let all_x6 = xs.iter().all(|&x| (x - 6.0).abs() < 1e-4);
            let all_x4 = xs.iter().all(|&x| (x - 4.0).abs() < 1e-4);
            let all_y2 = ys.iter().all(|&y| (y - 2.0).abs() < 1e-4);
            assert!(
                !(submerged && (all_x6 || all_x4 || all_y2)),
                "unexpected submerged translucent quad xs={xs:?} ys={ys:?}"
            );
        }
    }
}
