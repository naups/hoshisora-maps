use crate::mesher::{FACE_SPECS, MeshBuffers, PassBuckets, box_face_positions, light_rgb};
use hoshisora_protocol::{
    LOD_AIR_IDX, LOD_FLAG_CUTOUT, LOD_FLAG_EMISSIVE, LOD_FLAG_OPAQUE, LOD_FLAG_WATER,
    LOD_HIDDEN_IDX, LOD_SECTION_XZ, LOD_SLICE_Y, LodMaterial, LodSection, LodSlice, RenderPass,
};
use std::collections::HashMap;

const SLICE_VOXELS: usize = LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y;
const MAX_MASK_LEN: usize = LOD_SECTION_XZ * LOD_SECTION_XZ;

#[derive(Clone, Copy, PartialEq, Eq)]
struct LodGreedyCell {
    mat_idx: u16,
    light_byte: u8,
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
    if section.slices.is_empty() || section.level > 16 {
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

    let mut clipped_xz = [false; LOD_SECTION_XZ * LOD_SECTION_XZ];
    for lz in 0..LOD_SECTION_XZ {
        let cz = wz_sec + (lz as i32) * s + half_s;
        let in_z = cz >= clip_min_z && cz < clip_max_z;
        if !in_z {
            continue;
        }
        for lx in 0..LOD_SECTION_XZ {
            let cx = wx_sec + (lx as i32) * s + half_s;
            clipped_xz[lz * LOD_SECTION_XZ + lx] = cx >= clip_min_x && cx < clip_max_x;
        }
    }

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

                        let (nbr_idx, nbr_light) = neighbor_at(
                            &slices_by_y,
                            &clipped_xz,
                            slice,
                            [lx, ly, lz],
                            spec.normal,
                            min_slice_y,
                            has_any_light,
                            has_skylight,
                        );
                        if is_face_culled(&section.materials, voxel_idx, mat, face_idx, nbr_idx) {
                            continue;
                        }

                        let self_light =
                            slice_light(slice, idx, has_any_light, has_skylight, min_slice_y);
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
                        let l = light_rgb((cell.light_byte >> 4) & 0x0F, cell.light_byte & 0x0F);
                        let tint = [
                            (f32::from(face_rgb[0]) / 255.0) * spec.shade * l[0],
                            (f32::from(face_rgb[1]) / 255.0) * spec.shade * l[1],
                            (f32::from(face_rgb[2]) / 255.0) * spec.shade * l[2],
                        ];
                        let alpha = f32::from(mat.alpha) / 255.0;
                        let pass = if is_lod_translucent(mat) {
                            RenderPass::Translucent
                        } else {
                            RenderPass::Opaque
                        };
                        buckets.for_pass_mut(pass).push_quad_raw(
                            positions,
                            [[alpha, 0.0]; 4],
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

#[allow(clippy::too_many_arguments)]
fn neighbor_at(
    slices_by_y: &HashMap<i16, &LodSlice>,
    clipped_xz: &[bool; LOD_SECTION_XZ * LOD_SECTION_XZ],
    slice: &LodSlice,
    local: [usize; 3],
    normal: [i32; 3],
    min_slice_y: i16,
    has_any_light: bool,
    has_skylight: bool,
) -> (u16, u8) {
    let nx = local[0] as i32 + normal[0];
    let ny = local[1] as i32 + normal[1];
    let nz = local[2] as i32 + normal[2];
    let default_sky_light = if !has_any_light || has_skylight { 0xF0 } else { 0x00 };

    if nx < 0 || nx >= LOD_SECTION_XZ as i32 || nz < 0 || nz >= LOD_SECTION_XZ as i32 {
        return (LOD_AIR_IDX, default_sky_light);
    }

    let (target_slice, target_slice_y, ty) = if ny < 0 {
        let sy = slice.slice_y.saturating_sub(1);
        let found = slice.slice_y.checked_sub(1).and_then(|y| slices_by_y.get(&y).copied());
        (found, sy, LOD_SLICE_Y - 1)
    } else if ny >= LOD_SLICE_Y as i32 {
        let sy = slice.slice_y.saturating_add(1);
        let found = slice.slice_y.checked_add(1).and_then(|y| slices_by_y.get(&y).copied());
        (found, sy, 0)
    } else {
        (Some(slice), slice.slice_y, ny as usize)
    };

    let nxu = nx as usize;
    let nzu = nz as usize;
    let nidx = ty * LOD_SECTION_XZ * LOD_SECTION_XZ + nzu * LOD_SECTION_XZ + nxu;
    let light = match target_slice {
        Some(ts) => slice_light(ts, nidx, has_any_light, has_skylight, min_slice_y),
        None => {
            if target_slice_y >= min_slice_y {
                default_sky_light
            } else {
                0x00
            }
        }
    };

    if clipped_xz[nzu * LOD_SECTION_XZ + nxu] {
        return (LOD_AIR_IDX, light);
    }

    let id = match target_slice {
        Some(ts) if ts.voxel_indices.len() == SLICE_VOXELS => ts.voxel_indices[nidx],
        _ => LOD_AIR_IDX,
    };
    (id, light)
}

#[inline]
fn is_lod_translucent(mat: &LodMaterial) -> bool {
    (mat.flags & LOD_FLAG_WATER) != 0
        || (mat.alpha < 255 && (mat.flags & (LOD_FLAG_OPAQUE | LOD_FLAG_CUTOUT)) == 0)
}

#[inline]
fn is_face_culled(
    materials: &[LodMaterial],
    self_idx: u16,
    self_mat: &LodMaterial,
    face_idx: usize,
    nbr_idx: u16,
) -> bool {
    if nbr_idx == LOD_HIDDEN_IDX {
        return true;
    }
    if nbr_idx < 2 {
        return false;
    }
    let Some(nbr_mat) = materials.get(usize::from(nbr_idx - 2)) else {
        return false;
    };
    if (nbr_mat.flags & LOD_FLAG_OPAQUE) != 0 {
        return true;
    }
    let is_water = (self_mat.flags & LOD_FLAG_WATER) != 0;
    if is_water && (nbr_mat.flags & LOD_FLAG_WATER) != 0 {
        return true;
    }
    if is_lod_translucent(self_mat) {
        return nbr_idx == self_idx
            || (!is_water && face_idx != 1 && (nbr_mat.flags & LOD_FLAG_WATER) != 0);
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
            assert_eq!(&v[3..5], &[1.0, 0.0]);
            assert_eq!(&v[5..9], &[0.0, 0.0, 0.0, 0.0]);
            assert!((v[1] - 4.0).abs() < 1e-4);
            // top_rgb: [100, 200, 80] * 1.0 * 1.0 -> G > R > B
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

        // Emissive block top at x=[40..44) is much brighter than dark stone top at x=[16..20).
        let find_top_r = |x_start: f32| -> f32 {
            mesh.indices
                .chunks_exact(6)
                .find_map(|tri| {
                    let v0 = &mesh.vertices[tri[0] as usize * FLOATS_PER_VERTEX..];
                    let v2 = &mesh.vertices[tri[2] as usize * FLOATS_PER_VERTEX..];
                    ((v0[1] - 4.0).abs() < 1e-4
                        && (v2[1] - 4.0).abs() < 1e-4
                        && (v0[0] - x_start).abs() < 1e-4)
                        .then_some(v0[9])
                })
                .unwrap()
        };
        let stone_r = find_top_r(16.0);
        let glow_r = find_top_r(40.0);
        assert!(glow_r > stone_r * 5.0);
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

        // Verify top faces at (8,0,2) and (9,0,2) at y=1.0 stayed split (2 distinct quads with different brightness).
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
                    .then_some(v0[9])
            })
            .collect();
        assert_eq!(split_tops.len(), 2);
        assert!((split_tops[0] - split_tops[1]).abs() > 0.1);
    }
}
