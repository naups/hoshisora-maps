use hoshisora_protocol::{
    AIR_MODEL_ID, AtlasModelsBin, BlockModelDef, FaceUv, FilteredChunkShell, FilteredSection,
    HIDDEN_SOLID_MODEL_ID, HM2_FLAG_CUTOUT, HM2_FLAG_WATER, HM2_FLOATS_PER_VERTEX, ModelCuboid,
    ModelTriangle, RenderPass, TintKind,
};
use std::collections::HashMap;

pub const FLOATS_PER_VERTEX: usize = HM2_FLOATS_PER_VERTEX;
const MAX_WATER_DEPTH: u8 = 12;
const AO_CURVE: [f32; 4] = [1.0, 0.78, 0.58, 0.42];
const DEFAULT_GRASS_RGB: [u8; 3] = [0x91, 0xBD, 0x59];
const DEFAULT_FOLIAGE_RGB: [u8; 3] = [0x77, 0xAB, 0x2F];
const DEFAULT_DRY_FOLIAGE_RGB: [u8; 3] = [0xA3, 0x93, 0x6B];
const DEFAULT_WATER_RGB: [u8; 3] = [0x3F, 0x76, 0xE4];
const WHITE_RGB: [u8; 3] = [255, 255, 255];
const OVERLAY_NUDGE: f32 = 0.0015;

pub(crate) struct FaceSpec {
    pub(crate) normal: [i32; 3],
    pub(crate) shade: f32,
    pub(crate) corners: [[u8; 3]; 4],
    ao_tangents: [([i32; 3], [i32; 3]); 4],
}

/// Cardinal face table ordered `-Y, +Y, -Z, +Z, -X, +X` (down, up, north, south, west, east)
/// with CCW outward winding and matching per-corner AO tangent pairs.
pub(crate) const FACE_SPECS: [FaceSpec; 6] = [
    // 0: -Y (Down)
    FaceSpec {
        normal: [0, -1, 0],
        shade: 0.5,
        corners: [[0, 0, 1], [0, 0, 0], [1, 0, 0], [1, 0, 1]],
        ao_tangents: [
            ([-1, 0, 0], [0, 0, 1]),
            ([-1, 0, 0], [0, 0, -1]),
            ([1, 0, 0], [0, 0, -1]),
            ([1, 0, 0], [0, 0, 1]),
        ],
    },
    // 1: +Y (Up)
    FaceSpec {
        normal: [0, 1, 0],
        shade: 1.0,
        corners: [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]],
        ao_tangents: [
            ([-1, 0, 0], [0, 0, -1]),
            ([-1, 0, 0], [0, 0, 1]),
            ([1, 0, 0], [0, 0, 1]),
            ([1, 0, 0], [0, 0, -1]),
        ],
    },
    // 2: -Z (North)
    FaceSpec {
        normal: [0, 0, -1],
        shade: 0.8,
        corners: [[1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]],
        ao_tangents: [
            ([1, 0, 0], [0, 1, 0]),
            ([1, 0, 0], [0, -1, 0]),
            ([-1, 0, 0], [0, -1, 0]),
            ([-1, 0, 0], [0, 1, 0]),
        ],
    },
    // 3: +Z (South)
    FaceSpec {
        normal: [0, 0, 1],
        shade: 0.8,
        corners: [[0, 1, 1], [0, 0, 1], [1, 0, 1], [1, 1, 1]],
        ao_tangents: [
            ([-1, 0, 0], [0, 1, 0]),
            ([-1, 0, 0], [0, -1, 0]),
            ([1, 0, 0], [0, -1, 0]),
            ([1, 0, 0], [0, 1, 0]),
        ],
    },
    // 4: -X (West)
    FaceSpec {
        normal: [-1, 0, 0],
        shade: 0.6,
        corners: [[0, 1, 0], [0, 0, 0], [0, 0, 1], [0, 1, 1]],
        ao_tangents: [
            ([0, 0, -1], [0, 1, 0]),
            ([0, 0, -1], [0, -1, 0]),
            ([0, 0, 1], [0, -1, 0]),
            ([0, 0, 1], [0, 1, 0]),
        ],
    },
    // 5: +X (East)
    FaceSpec {
        normal: [1, 0, 0],
        shade: 0.6,
        corners: [[1, 1, 1], [1, 0, 1], [1, 0, 0], [1, 1, 0]],
        ao_tangents: [
            ([0, 0, 1], [0, 1, 0]),
            ([0, 0, 1], [0, -1, 0]),
            ([0, 0, -1], [0, -1, 0]),
            ([0, 0, -1], [0, 1, 0]),
        ],
    },
];

/// Interleaved mesh buffers (`14 f32` per vertex: `[x, y, z, local_u, local_v, u0, v0, du, dv, r, g, b, a, flags]`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MeshBuffers {
    pub vertices: Vec<f32>,
    pub indices: Vec<u32>,
    /// Number of leading indices belonging to `Opaque` pass: `[0 .. opaque_index_count)`.
    pub opaque_index_count: u32,
    /// Number of indices belonging to `Cutout` pass: `[opaque_index_count .. opaque_index_count + cutout_index_count)`.
    pub cutout_index_count: u32,
    /// Tight world-space AABB `[min_x, min_y, min_z, max_x, max_y, max_z]`.
    pub bounds: [f32; 6],
}

impl MeshBuffers {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_quad_raw(
        &mut self,
        positions: [[f32; 3]; 4],
        local_uvs: [[f32; 2]; 4],
        tile_rect: [f32; 4],
        tints: [[f32; 3]; 4],
        tint_alpha: f32,
        flags: f32,
        flip_diag: bool,
    ) {
        let Ok(base) = u32::try_from(self.vertices.len() / FLOATS_PER_VERTEX) else {
            return;
        };
        self.expand_bounds(&positions);
        for ((p, luv), t) in positions.iter().zip(&local_uvs).zip(&tints) {
            self.push_vertex(*p, *luv, tile_rect, *t, tint_alpha, flags);
        }
        if flip_diag {
            self.indices.extend_from_slice(&[
                base + 1,
                base + 2,
                base + 3,
                base + 1,
                base + 3,
                base,
            ]);
        } else {
            self.indices
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    pub(crate) fn push_triangle_raw(
        &mut self,
        positions: [[f32; 3]; 3],
        atlas_uvs: [[f32; 2]; 3],
        tints: [[f32; 3]; 3],
        flags: f32,
    ) {
        let Ok(base) = u32::try_from(self.vertices.len() / FLOATS_PER_VERTEX) else {
            return;
        };
        self.expand_bounds(&positions);
        let tile_rect = [0.0, 0.0, 1.0, 1.0];
        for ((p, uv), t) in positions.iter().zip(&atlas_uvs).zip(&tints) {
            self.push_vertex(*p, *uv, tile_rect, *t, 1.0, flags);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
    }

    fn expand_bounds(&mut self, positions: &[[f32; 3]]) {
        if self.vertices.is_empty() {
            let p = positions[0];
            self.bounds = [p[0], p[1], p[2], p[0], p[1], p[2]];
        }
        for p in positions {
            self.bounds[0] = self.bounds[0].min(p[0]);
            self.bounds[1] = self.bounds[1].min(p[1]);
            self.bounds[2] = self.bounds[2].min(p[2]);
            self.bounds[3] = self.bounds[3].max(p[0]);
            self.bounds[4] = self.bounds[4].max(p[1]);
            self.bounds[5] = self.bounds[5].max(p[2]);
        }
    }

    fn push_vertex(
        &mut self,
        p: [f32; 3],
        luv: [f32; 2],
        tile_rect: [f32; 4],
        rgb: [f32; 3],
        alpha: f32,
        flags: f32,
    ) {
        self.vertices.extend_from_slice(&[
            p[0],
            p[1],
            p[2],
            luv[0],
            luv[1],
            tile_rect[0],
            tile_rect[1],
            tile_rect[2],
            tile_rect[3],
            rgb[0],
            rgb[1],
            rgb[2],
            alpha,
            flags,
        ]);
    }

    fn push_quad(
        &mut self,
        positions: [[f32; 3]; 4],
        face_uv: &FaceUv,
        uv_scale: [f32; 2],
        tints: [[f32; 3]; 4],
        flags: f32,
        flip_diag: bool,
    ) {
        let [w, h] = uv_scale;
        let local_uvs = [[0.0, 0.0], [0.0, h], [w, h], [w, 0.0]];
        let tile_rect = [
            face_uv.u0,
            face_uv.v0,
            face_uv.u1 - face_uv.u0,
            face_uv.v1 - face_uv.v0,
        ];
        self.push_quad_raw(
            positions, local_uvs, tile_rect, tints, 1.0, flags, flip_diag,
        );
    }

    fn append(&mut self, other: &MeshBuffers) {
        if other.indices.is_empty() {
            return;
        }
        let was_empty = self.indices.is_empty() && self.vertices.is_empty();
        let Ok(offset) = u32::try_from(self.vertices.len() / FLOATS_PER_VERTEX) else {
            return;
        };
        self.vertices.extend_from_slice(&other.vertices);
        self.indices
            .extend(other.indices.iter().map(|&i| i + offset));
        if was_empty {
            self.bounds = other.bounds;
        } else {
            for i in 0..3 {
                self.bounds[i] = self.bounds[i].min(other.bounds[i]);
                self.bounds[3 + i] = self.bounds[3 + i].max(other.bounds[3 + i]);
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct PassBuckets {
    pub(crate) opaque: MeshBuffers,
    pub(crate) cutout: MeshBuffers,
    pub(crate) translucent: MeshBuffers,
}

fn pass_flags(pass: RenderPass) -> f32 {
    match pass {
        RenderPass::Opaque => 0.0,
        RenderPass::Cutout => HM2_FLAG_CUTOUT,
        RenderPass::Translucent => HM2_FLAG_WATER,
    }
}

impl PassBuckets {
    pub(crate) fn for_pass_mut(&mut self, pass: RenderPass) -> &mut MeshBuffers {
        match pass {
            RenderPass::Opaque => &mut self.opaque,
            RenderPass::Cutout => &mut self.cutout,
            RenderPass::Translucent => &mut self.translucent,
        }
    }

    pub(crate) fn into_ordered(mut self) -> MeshBuffers {
        let opaque_index_count = u32::try_from(self.opaque.indices.len()).unwrap_or(u32::MAX);
        let cutout_index_count = u32::try_from(self.cutout.indices.len()).unwrap_or(u32::MAX);
        self.opaque.append(&self.cutout);
        self.opaque.append(&self.translucent);
        self.opaque.opaque_index_count = opaque_index_count;
        self.opaque.cutout_index_count = cutout_index_count;
        self.opaque
    }
}

struct ModelTable<'a> {
    models: &'a [BlockModelDef],
    by_id: Vec<u32>,
    water_uvs: Option<[FaceUv; 6]>,
}

impl<'a> ModelTable<'a> {
    fn new(models: &'a [BlockModelDef]) -> Self {
        let max_id = models
            .iter()
            .map(|m| m.id)
            .filter(|&id| id != HIDDEN_SOLID_MODEL_ID)
            .max()
            .unwrap_or(0) as usize;
        let mut by_id = vec![u32::MAX; max_id + 1];
        for (idx, m) in models.iter().enumerate() {
            if let Some(slot) = by_id.get_mut(usize::from(m.id)) {
                *slot = idx as u32;
            }
        }
        let water_uvs = models
            .iter()
            .filter(|m| m.pass == RenderPass::Translucent && m.tint == TintKind::Water)
            .find_map(|m| {
                let mut faces: [Option<FaceUv>; 6] = [None; 6];
                for c in &m.cuboids {
                    for (i, slot) in faces.iter_mut().enumerate() {
                        if slot.is_none() {
                            *slot = c.faces[i];
                        }
                    }
                }
                let fallback = faces[1].or_else(|| faces.iter().flatten().copied().next())?;
                Some(std::array::from_fn(|i| faces[i].unwrap_or(fallback)))
            });
        Self {
            models,
            by_id,
            water_uvs,
        }
    }

    #[inline]
    fn get(&self, id: u16) -> Option<&'a BlockModelDef> {
        if id == AIR_MODEL_ID || id == HIDDEN_SOLID_MODEL_ID {
            return None;
        }
        let idx = *self.by_id.get(usize::from(id))?;
        if idx == u32::MAX {
            None
        } else {
            self.models.get(idx as usize)
        }
    }

    #[inline]
    fn is_opaque_occluder(&self, id: u16) -> bool {
        if id == HIDDEN_SOLID_MODEL_ID {
            return true;
        }
        self.get(id).is_some_and(|m| m.opaque && m.is_full_cube)
    }
}

struct ChunkMeta<'a> {
    shell: &'a FilteredChunkShell,
    world_min_sec_y: i8,
    sec_min_y: i8,
    sec_map: Vec<u16>,
    has_skylight: bool,
}

impl<'a> ChunkMeta<'a> {
    fn new(shell: &'a FilteredChunkShell) -> Self {
        if shell.sections.is_empty() {
            return Self {
                shell,
                world_min_sec_y: shell.min_section,
                sec_min_y: 0,
                sec_map: Vec::new(),
                has_skylight: false,
            };
        }
        let sec_min_y = shell.sections.iter().map(|s| s.y).min().unwrap_or(0);
        let max_sec_y = shell.sections.iter().map(|s| s.y).max().unwrap_or(0);
        let span = (i16::from(max_sec_y) - i16::from(sec_min_y) + 1).max(0) as usize;
        let mut sec_map = vec![u16::MAX; span];
        for (idx, sec) in shell.sections.iter().enumerate() {
            let slot = (i16::from(sec.y) - i16::from(sec_min_y)) as usize;
            if let Some(entry) = sec_map.get_mut(slot) {
                *entry = idx as u16;
            }
        }
        let has_skylight = shell.sections.iter().any(|s| !s.skylight.is_empty());
        Self {
            shell,
            world_min_sec_y: sec_min_y.min(shell.min_section),
            sec_min_y,
            sec_map,
            has_skylight,
        }
    }

    fn section(&self, sy: i32) -> Option<&'a FilteredSection> {
        if self.sec_map.is_empty() {
            return None;
        }
        let offset = sy - i32::from(self.sec_min_y);
        if offset < 0 {
            return None;
        }
        let idx = *self.sec_map.get(offset as usize)?;
        if idx == u16::MAX {
            None
        } else {
            self.shell.sections.get(usize::from(idx))
        }
    }
}

struct ChunkIndex<'a> {
    metas: Vec<ChunkMeta<'a>>,
    by_coord: HashMap<(i32, i32), usize>,
}

impl<'a> ChunkIndex<'a> {
    fn new(chunks: &'a [FilteredChunkShell]) -> Self {
        let mut metas = Vec::with_capacity(chunks.len());
        let mut by_coord = HashMap::with_capacity(chunks.len());
        for (i, shell) in chunks.iter().enumerate() {
            metas.push(ChunkMeta::new(shell));
            by_coord.insert((shell.cx, shell.cz), i);
        }
        Self { metas, by_coord }
    }

    fn build_hood(&self, center_meta: &ChunkMeta<'a>, cy: i32) -> SectionHood<'a> {
        let cx = center_meta.shell.cx;
        let cz = center_meta.shell.cz;
        let mut sections = [None; 27];
        let mut has_skylight = [center_meta.has_skylight; 9];
        let mut min_sec_y = [center_meta.world_min_sec_y; 9];

        for dz in -1..=1 {
            for dx in -1..=1 {
                let col_idx = ((dz + 1) * 3 + (dx + 1)) as usize;
                let meta = self
                    .by_coord
                    .get(&(cx + dx, cz + dz))
                    .and_then(|&i| self.metas.get(i));
                if let Some(m) = meta {
                    has_skylight[col_idx] = m.has_skylight;
                    min_sec_y[col_idx] = m.world_min_sec_y;
                    for dy in -1..=1 {
                        let sec_idx = ((dy + 1) * 9 + col_idx as i32) as usize;
                        sections[sec_idx] = m.section(cy + dy);
                    }
                }
            }
        }

        SectionHood {
            cx,
            cy,
            cz,
            sections,
            has_skylight,
            min_sec_y,
        }
    }
}

struct SectionHood<'a> {
    cx: i32,
    cy: i32,
    cz: i32,
    sections: [Option<&'a FilteredSection>; 27],
    has_skylight: [bool; 9],
    min_sec_y: [i8; 9],
}

impl<'a> SectionHood<'a> {
    #[inline]
    fn locate(
        &self,
        wx: i32,
        wy: i32,
        wz: i32,
    ) -> (Option<&'a FilteredSection>, usize, bool, bool) {
        let ncx = wx >> 4;
        let ncy = wy >> 4;
        let ncz = wz >> 4;
        let dx = ncx - self.cx;
        let dy = ncy - self.cy;
        let dz = ncz - self.cz;
        if !(-1..=1).contains(&dx) || !(-1..=1).contains(&dy) || !(-1..=1).contains(&dz) {
            return (None, 0, false, false);
        }
        let col_idx = ((dz + 1) * 3 + (dx + 1)) as usize;
        let sec_idx = ((dy + 1) * 9 + col_idx as i32) as usize;
        let lx = (wx & 15) as usize;
        let ly = (wy & 15) as usize;
        let lz = (wz & 15) as usize;
        let voxel_idx = ly * 256 + lz * 16 + lx;
        let below_min = ncy < i32::from(self.min_sec_y[col_idx]);
        (
            self.sections[sec_idx],
            voxel_idx,
            self.has_skylight[col_idx],
            below_min,
        )
    }

    #[inline]
    fn model_id(&self, wx: i32, wy: i32, wz: i32) -> u16 {
        let (Some(sec), idx, _, _) = self.locate(wx, wy, wz) else {
            return AIR_MODEL_ID;
        };
        section_model_id(sec, idx)
    }

    #[inline]
    fn light_at(&self, wx: i32, wy: i32, wz: i32) -> (u8, u8) {
        let (sec_opt, idx, has_sky, below_min) = self.locate(wx, wy, wz);
        match sec_opt {
            Some(sec) => (
                read_nibble(&sec.skylight, idx),
                read_nibble(&sec.blocklight, idx),
            ),
            None => {
                if has_sky && !below_min {
                    (15, 0)
                } else {
                    (0, 0)
                }
            }
        }
    }
}

#[inline]
fn section_model_id(sec: &FilteredSection, idx: usize) -> u16 {
    if sec.block_indices.len() == 4096 {
        let pal_idx = usize::from(sec.block_indices[idx]);
        sec.palette.get(pal_idx).copied().unwrap_or(AIR_MODEL_ID)
    } else if sec.palette.len() == 1 {
        sec.palette[0]
    } else {
        AIR_MODEL_ID
    }
}

#[inline]
fn read_nibble(nibbles: &[u8], idx: usize) -> u8 {
    if nibbles.len() != 2048 {
        return 0;
    }
    let byte = nibbles[idx >> 1];
    if idx & 1 == 0 {
        byte & 0x0F
    } else {
        (byte >> 4) & 0x0F
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GreedyCell {
    model_id: u16,
    pass: RenderPass,
    ao: [u8; 4],
    sky: [u8; 4],
    block: [u8; 4],
    biome_rgb: [u8; 3],
    water_depth: u8,
}

/// Meshes one or more decoded `FilteredChunkShell` chunks into a single `Opaque -> Cutout -> Translucent` mesh.
#[must_use]
pub fn mesh_chunks(models: &AtlasModelsBin, chunks: &[FilteredChunkShell]) -> MeshBuffers {
    mesh_chunks_in_bounds(models, chunks, i32::MIN, i32::MAX, i32::MIN, i32::MAX)
}

/// Meshes only chunks inside `[min_cx, max_cx] × [min_cz, max_cz]` while indexing all
/// provided chunks (including halo neighbors) for cross-tile culling, AO, and lighting.
#[must_use]
pub fn mesh_chunks_in_bounds(
    models: &AtlasModelsBin,
    chunks: &[FilteredChunkShell],
    min_cx: i32,
    max_cx: i32,
    min_cz: i32,
    max_cz: i32,
) -> MeshBuffers {
    if chunks.is_empty() || min_cx > max_cx || min_cz > max_cz {
        return MeshBuffers::default();
    }
    let table = ModelTable::new(&models.models);
    let index = ChunkIndex::new(chunks);
    let mut buckets = PassBuckets::default();

    for meta in &index.metas {
        if !(min_cx..=max_cx).contains(&meta.shell.cx)
            || !(min_cz..=max_cz).contains(&meta.shell.cz)
        {
            continue;
        }
        let wx_sec = meta.shell.cx * 16;
        let wz_sec = meta.shell.cz * 16;
        for sec in &meta.shell.sections {
            if sec.palette.len() == 1
                && (sec.palette[0] == AIR_MODEL_ID || sec.palette[0] == HIDDEN_SOLID_MODEL_ID)
            {
                continue;
            }
            let cy = i32::from(sec.y);
            let wy_sec = cy * 16;
            let hood = index.build_hood(meta, cy);
            mesh_section_greedy(&table, &hood, sec, wx_sec, wy_sec, wz_sec, &mut buckets);
            mesh_section_custom(&table, &hood, sec, wx_sec, wy_sec, wz_sec, &mut buckets);
        }
    }

    buckets.into_ordered()
}

fn mesh_section_greedy(
    models: &ModelTable<'_>,
    hood: &SectionHood<'_>,
    sec: &FilteredSection,
    wx_sec: i32,
    wy_sec: i32,
    wz_sec: i32,
    buckets: &mut PassBuckets,
) {
    for (face_idx, spec) in FACE_SPECS.iter().enumerate() {
        for slice in 0..16usize {
            let mut mask: [Option<GreedyCell>; 256] = [None; 256];
            let mut any_cell = false;

            for iv in 0..16usize {
                for iu in 0..16usize {
                    let (lx, ly, lz) = slice_to_local(face_idx, slice, iu, iv);
                    let idx = ly * 256 + lz * 16 + lx;
                    let model_id = section_model_id(sec, idx);
                    let Some(model) = models.get(model_id) else {
                        continue;
                    };
                    if !model.is_full_cube {
                        continue;
                    }
                    let Some(cuboid) = find_unit_cube(model) else {
                        continue;
                    };
                    let Some(face_uv) = cuboid.faces[face_idx].as_ref() else {
                        continue;
                    };

                    let wx = wx_sec + lx as i32;
                    let wy = wy_sec + ly as i32;
                    let wz = wz_sec + lz as i32;
                    let nx = wx + spec.normal[0];
                    let ny = wy + spec.normal[1];
                    let nz = wz + spec.normal[2];
                    let neighbor_id = hood.model_id(nx, ny, nz);

                    if models.is_opaque_occluder(neighbor_id)
                        || is_translucent_culled(models, model, face_idx, neighbor_id)
                    {
                        continue;
                    }

                    let (ao, sky, block) = compute_face_ao_and_light(
                        models,
                        hood,
                        spec,
                        wx,
                        wy,
                        wz,
                        model.light_emission,
                    );
                    let (biome_rgb, water_depth) = resolve_face_rgb(
                        models,
                        hood,
                        sec,
                        model,
                        face_uv,
                        [wx, wy, wz],
                        [lx, ly, lz],
                    );

                    mask[iv * 16 + iu] = Some(GreedyCell {
                        model_id,
                        pass: model.pass,
                        ao,
                        sky,
                        block,
                        biome_rgb,
                        water_depth,
                    });
                    any_cell = true;
                }
            }

            if !any_cell {
                continue;
            }

            for iv in 0..16usize {
                let mut iu = 0usize;
                while iu < 16 {
                    let Some(cell) = mask[iv * 16 + iu] else {
                        iu += 1;
                        continue;
                    };
                    let mut w = 1usize;
                    while iu + w < 16 && mask[iv * 16 + iu + w] == Some(cell) {
                        w += 1;
                    }
                    let mut h = 1usize;
                    while iv + h < 16
                        && mask[(iv + h) * 16 + iu..][..w]
                            .iter()
                            .all(|&m| m == Some(cell))
                    {
                        h += 1;
                    }
                    for dy in 0..h {
                        mask[(iv + dy) * 16 + iu..][..w].fill(None);
                    }

                    let Some(model) = models.get(cell.model_id) else {
                        iu += w;
                        continue;
                    };
                    let Some(cuboid) = find_unit_cube(model) else {
                        iu += w;
                        continue;
                    };
                    let Some(face_uv) = cuboid.faces[face_idx].as_ref() else {
                        iu += w;
                        continue;
                    };

                    let (min_pt, max_pt) =
                        greedy_bounds(face_idx, slice, iu, iv, w, h, wx_sec, wy_sec, wz_sec);
                    let positions = box_face_positions(spec.corners, min_pt, max_pt);
                    let tints =
                        corner_tints(cell.biome_rgb, spec.shade, cell.ao, cell.sky, cell.block);
                    let flip = should_flip_diagonal(cell.ao);
                    buckets.for_pass_mut(cell.pass).push_quad(
                        positions,
                        face_uv,
                        [w as f32, h as f32],
                        tints,
                        pass_flags(cell.pass),
                        flip,
                    );

                    iu += w;
                }
            }
        }
    }
}

fn mesh_section_custom(
    models: &ModelTable<'_>,
    hood: &SectionHood<'_>,
    sec: &FilteredSection,
    wx_sec: i32,
    wy_sec: i32,
    wz_sec: i32,
    buckets: &mut PassBuckets,
) {
    for ly in 0..16usize {
        for lz in 0..16usize {
            for lx in 0..16usize {
                let idx = ly * 256 + lz * 16 + lx;
                let model_id = section_model_id(sec, idx);
                let Some(model) = models.get(model_id) else {
                    continue;
                };
                if model.is_full_cube && model.cuboids.len() <= 1 {
                    continue;
                }

                let wx = wx_sec + lx as i32;
                let wy = wy_sec + ly as i32;
                let wz = wz_sec + lz as i32;
                let primary_unit_idx = if model.is_full_cube {
                    find_unit_cube_index(model)
                } else {
                    None
                };

                for (cuboid_idx, cuboid) in model.cuboids.iter().enumerate() {
                    if primary_unit_idx == Some(cuboid_idx) {
                        continue;
                    }
                    let is_unit_overlay = model.is_full_cube && is_unit_cube(cuboid);
                    let cuboid_pass = if is_unit_overlay && model.pass == RenderPass::Opaque {
                        RenderPass::Cutout
                    } else {
                        model.pass
                    };
                    emit_custom_cuboid(
                        models,
                        hood,
                        sec,
                        model,
                        cuboid,
                        is_unit_overlay,
                        cuboid_pass,
                        [wx, wy, wz],
                        [lx, ly, lz],
                        buckets.for_pass_mut(cuboid_pass),
                    );
                }

                emit_triangles(
                    models,
                    hood,
                    sec,
                    model,
                    [wx, wy, wz],
                    [lx, ly, lz],
                    buckets,
                );

                if model.submerged
                    && !(model.pass == RenderPass::Translucent && model.tint == TintKind::Water)
                {
                    emit_submerged_water_surfaces(
                        models,
                        hood,
                        sec,
                        model,
                        [wx, wy, wz],
                        [lx, ly, lz],
                        &mut buckets.translucent,
                    );
                }
            }
        }
    }
}

fn emit_triangles(
    models: &ModelTable<'_>,
    hood: &SectionHood<'_>,
    sec: &FilteredSection,
    model: &BlockModelDef,
    world: [i32; 3],
    local: [usize; 3],
    buckets: &mut PassBuckets,
) {
    if model.triangles.is_empty() {
        return;
    }
    let [wx, wy, wz] = world;
    let [lx, ly, lz] = local;
    let triangle_normal = |t: &ModelTriangle| match (t.normal_axis, t.normal_positive) {
        (1, true) => [1.0, 0.0, 0.0],
        (1, false) => [-1.0, 0.0, 0.0],
        (2, true) => [0.0, 1.0, 0.0],
        (2, false) => [0.0, -1.0, 0.0],
        (3, true) => [0.0, 0.0, 1.0],
        (3, false) => [0.0, 0.0, -1.0],
        _ => [0.0, 1.0, 0.0],
    };
    for t in &model.triangles {
        let n = triangle_normal(t);
        // Step just past the face so a boundary point samples the cell outside it.
        let nx = wx + (t.pos[0][0] + n[0] * 1e-3).floor() as i32;
        let ny = wy + (t.pos[0][1] + n[1] * 1e-3).floor() as i32;
        let nz = wz + (t.pos[0][2] + n[2] * 1e-3).floor() as i32;
        if t.cull_face < 6 && models.is_opaque_occluder(hood.model_id(nx, ny, nz)) {
            continue;
        }
        let (s_self, b_self) = hood.light_at(wx, wy, wz);
        let (s_nbr, b_nbr) = hood.light_at(nx, ny, nz);
        let mut sky = s_self.max(s_nbr);
        let mut block = b_self.max(b_nbr);
        // A solid neighbour samples as (0,0); borrow the brightest open cardinal cell.
        if models.is_opaque_occluder(hood.model_id(nx, ny, nz)) {
            for [dx, dy, dz] in [
                [1, 0, 0],
                [-1, 0, 0],
                [0, 1, 0],
                [0, -1, 0],
                [0, 0, 1],
                [0, 0, -1],
            ] {
                if models.is_opaque_occluder(hood.model_id(wx + dx, wy + dy, wz + dz)) {
                    continue;
                }
                let (s, b) = hood.light_at(wx + dx, wy + dy, wz + dz);
                sky = sky.max(s);
                block = block.max(b);
            }
        }
        let block = block.max(model.light_emission);
        let base = resolve_biome_rgb(model.tint, sec, lx, ly, lz);
        let rgb = if t.tint {
            if model.tint == TintKind::Water {
                modulate_water_depth_rgb(base, water_column_depth(models, hood, wx, wy, wz))
            } else {
                base
            }
        } else {
            WHITE_RGB
        };
        // No AO: OBJ faces have no corner-neighbour table.
        let tints = corner_tints(rgb, normal_shade(n), [0; 4], [sky; 4], [block; 4]);
        let [ox, oy, oz] = [wx as f32, wy as f32, wz as f32];
        let positions = t.pos.map(|p| [p[0] + ox, p[1] + oy, p[2] + oz]);
        buckets.for_pass_mut(model.pass).push_triangle_raw(
            positions,
            t.uv,
            [tints[0], tints[1], tints[2]],
            pass_flags(model.pass),
        );
    }
}

fn emit_submerged_water_surfaces(
    models: &ModelTable<'_>,
    hood: &SectionHood<'_>,
    sec: &FilteredSection,
    model: &BlockModelDef,
    world: [i32; 3],
    local: [usize; 3],
    out: &mut MeshBuffers,
) {
    let Some(water_uvs) = models.water_uvs.as_ref() else {
        return;
    };
    let [wx, wy, wz] = world;
    let [lx, ly, lz] = local;

    let above_id = hood.model_id(wx, wy + 1, wz);
    let above_water = is_submerged_or_water(models, above_id);
    let above_opaque = models.is_opaque_occluder(above_id);
    let side_top_y = if above_water { 1.0 } else { 0.875 };

    let base_water = resolve_biome_rgb(TintKind::Water, sec, lx, ly, lz);
    let depth = water_column_depth(models, hood, wx, wy, wz);
    let water_rgb = modulate_water_depth_rgb(base_water, depth);
    let (s_self, b_self) = hood.light_at(wx, wy, wz);

    let mut emit_face = |face_idx: usize, top_y: f32| {
        let spec = &FACE_SPECS[face_idx];
        let (s_nbr, b_nbr) = hood.light_at(
            wx + spec.normal[0],
            wy + spec.normal[1],
            wz + spec.normal[2],
        );
        let sky = s_self.max(s_nbr);
        let block = b_self.max(b_nbr).max(model.light_emission);
        let min_pt = [wx as f32, wy as f32, wz as f32];
        let max_pt = [wx as f32 + 1.0, wy as f32 + top_y, wz as f32 + 1.0];
        let positions = box_face_positions(spec.corners, min_pt, max_pt);
        let tints = corner_tints(water_rgb, spec.shade, [0; 4], [sky; 4], [block; 4]);
        out.push_quad(
            positions,
            &water_uvs[face_idx],
            [1.0, 1.0],
            tints,
            HM2_FLAG_WATER,
            false,
        );
    };

    if !above_water && !above_opaque {
        emit_face(1, 0.875);
    }
    for (face_idx, spec) in FACE_SPECS.iter().enumerate().skip(2) {
        let n = spec.normal;
        let nbr_id = hood.model_id(wx + n[0], wy + n[1], wz + n[2]);
        if !is_submerged_or_water(models, nbr_id) && !models.is_opaque_occluder(nbr_id) {
            emit_face(face_idx, side_top_y);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_custom_cuboid(
    models: &ModelTable<'_>,
    hood: &SectionHood<'_>,
    sec: &FilteredSection,
    model: &BlockModelDef,
    cuboid: &ModelCuboid,
    is_unit_overlay: bool,
    pass: RenderPass,
    world: [i32; 3],
    local: [usize; 3],
    out: &mut MeshBuffers,
) {
    let [wx, wy, wz] = world;
    let [lx, ly, lz] = local;
    // Interior surfaces can reverse an axis. Sorting the endpoints moves the floor to the rim.
    let from = cuboid.from;
    let to = cuboid.to;
    let has_rot = cuboid.rot_axis != 0 && cuboid.rot_angle.abs() > 1e-5;
    let (sin_a, cos_a) = if has_rot {
        cuboid.rot_angle.to_radians().sin_cos()
    } else {
        (0.0, 1.0)
    };

    for (face_idx, spec) in FACE_SPECS.iter().enumerate() {
        let Some(face_uv) = cuboid.faces[face_idx].as_ref() else {
            continue;
        };
        if face_has_zero_area(face_idx, from, to) {
            continue;
        }
        if face_uv.cull_face < 6 {
            let cull_n = FACE_SPECS[usize::from(face_uv.cull_face)].normal;
            let nbr_id = hood.model_id(wx + cull_n[0], wy + cull_n[1], wz + cull_n[2]);
            if models.is_opaque_occluder(nbr_id) {
                continue;
            }
        }
        if is_unit_overlay || (!has_rot && model.pass == RenderPass::Translucent) {
            let nbr_id = hood.model_id(
                wx + spec.normal[0],
                wy + spec.normal[1],
                wz + spec.normal[2],
            );
            if (is_unit_overlay && models.is_opaque_occluder(nbr_id))
                || (!has_rot && is_translucent_culled(models, model, face_idx, nbr_id))
            {
                continue;
            }
        }

        let mut positions = box_face_positions(spec.corners, from, to);
        let flush_outer = !has_rot && is_flush_outer_face(face_idx, from, to);

        let mut ao = [0u8; 4];
        if flush_outer {
            let (base_ao, _, _) =
                compute_face_ao_and_light(models, hood, spec, wx, wy, wz, model.light_emission);
            for (k, corner_pos) in positions.iter().enumerate() {
                if is_unit_corner(*corner_pos) {
                    ao[k] = base_ao[k];
                }
            }
        }

        let shade = if has_rot {
            let n = [
                spec.normal[0] as f32,
                spec.normal[1] as f32,
                spec.normal[2] as f32,
            ];
            let rn = rotate_vec(n, cuboid.rot_axis, sin_a, cos_a);
            normal_shade(rn)
        } else {
            spec.shade
        };

        let (s_self, b_self) = hood.light_at(wx, wy, wz);
        let (s_nbr, b_nbr) = hood.light_at(
            wx + spec.normal[0],
            wy + spec.normal[1],
            wz + spec.normal[2],
        );
        let sky = s_self.max(s_nbr);
        let block = b_self.max(b_nbr).max(model.light_emission);
        let (biome_rgb, _) = resolve_face_rgb(
            models,
            hood,
            sec,
            model,
            face_uv,
            [wx, wy, wz],
            [lx, ly, lz],
        );

        let nudge = if is_unit_overlay { OVERLAY_NUDGE } else { 0.0 };
        for p in &mut positions {
            if has_rot {
                *p = rotate_point(*p, cuboid.rot_origin, cuboid.rot_axis, sin_a, cos_a);
            }
            p[0] += wx as f32 + spec.normal[0] as f32 * nudge;
            p[1] += wy as f32 + spec.normal[1] as f32 * nudge;
            p[2] += wz as f32 + spec.normal[2] as f32 * nudge;
        }

        let tints = corner_tints(biome_rgb, shade, ao, [sky; 4], [block; 4]);
        let flip = should_flip_diagonal(ao);
        out.push_quad(
            positions,
            face_uv,
            [1.0, 1.0],
            tints,
            pass_flags(pass),
            flip,
        );
    }
}

#[inline]
fn slice_to_local(face_idx: usize, slice: usize, iu: usize, iv: usize) -> (usize, usize, usize) {
    match face_idx {
        0 | 1 => (iu, slice, iv),
        2 | 3 => (iu, iv, slice),
        _ => (slice, iv, iu),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn greedy_bounds(
    face_idx: usize,
    slice: usize,
    iu: usize,
    iv: usize,
    w: usize,
    h: usize,
    wx_sec: i32,
    wy_sec: i32,
    wz_sec: i32,
) -> ([f32; 3], [f32; 3]) {
    match face_idx {
        0 | 1 => {
            let x0 = (wx_sec + iu as i32) as f32;
            let y0 = (wy_sec + slice as i32) as f32;
            let z0 = (wz_sec + iv as i32) as f32;
            ([x0, y0, z0], [x0 + w as f32, y0 + 1.0, z0 + h as f32])
        }
        2 | 3 => {
            let x0 = (wx_sec + iu as i32) as f32;
            let y0 = (wy_sec + iv as i32) as f32;
            let z0 = (wz_sec + slice as i32) as f32;
            ([x0, y0, z0], [x0 + w as f32, y0 + h as f32, z0 + 1.0])
        }
        _ => {
            let x0 = (wx_sec + slice as i32) as f32;
            let y0 = (wy_sec + iv as i32) as f32;
            let z0 = (wz_sec + iu as i32) as f32;
            ([x0, y0, z0], [x0 + 1.0, y0 + h as f32, z0 + w as f32])
        }
    }
}

#[inline]
pub(crate) fn box_face_positions(
    corners: [[u8; 3]; 4],
    min_pt: [f32; 3],
    max_pt: [f32; 3],
) -> [[f32; 3]; 4] {
    corners.map(|c| {
        [
            if c[0] == 0 { min_pt[0] } else { max_pt[0] },
            if c[1] == 0 { min_pt[1] } else { max_pt[1] },
            if c[2] == 0 { min_pt[2] } else { max_pt[2] },
        ]
    })
}

fn compute_face_ao_and_light(
    models: &ModelTable<'_>,
    hood: &SectionHood<'_>,
    spec: &FaceSpec,
    wx: i32,
    wy: i32,
    wz: i32,
    self_emission: u8,
) -> ([u8; 4], [u8; 4], [u8; 4]) {
    let bx = wx + spec.normal[0];
    let by = wy + spec.normal[1];
    let bz = wz + spec.normal[2];
    let (base_sky, base_blk) = hood.light_at(bx, by, bz);

    let mut ao = [0u8; 4];
    let mut sky = [0u8; 4];
    let mut blk = [0u8; 4];

    for (k, &(t1, t2)) in spec.ao_tangents.iter().enumerate() {
        let s1x = bx + t1[0];
        let s1y = by + t1[1];
        let s1z = bz + t1[2];
        let s2x = bx + t2[0];
        let s2y = by + t2[1];
        let s2z = bz + t2[2];
        let cx = bx + t1[0] + t2[0];
        let cy = by + t1[1] + t2[1];
        let cz = bz + t1[2] + t2[2];

        let occ1 = models.is_opaque_occluder(hood.model_id(s1x, s1y, s1z));
        let occ2 = models.is_opaque_occluder(hood.model_id(s2x, s2y, s2z));
        let occ_c = models.is_opaque_occluder(hood.model_id(cx, cy, cz));

        ao[k] = if occ1 && occ2 {
            3
        } else {
            u8::from(occ1) + u8::from(occ2) + u8::from(occ_c)
        };

        let mut sky_sum = u16::from(base_sky);
        let mut blk_sum = u16::from(base_blk);
        let mut count = 1u16;

        if !occ1 {
            let (s, b) = hood.light_at(s1x, s1y, s1z);
            sky_sum += u16::from(s);
            blk_sum += u16::from(b);
            count += 1;
        }
        if !occ2 {
            let (s, b) = hood.light_at(s2x, s2y, s2z);
            sky_sum += u16::from(s);
            blk_sum += u16::from(b);
            count += 1;
        }
        if (!occ1 || !occ2) && !occ_c {
            let (s, b) = hood.light_at(cx, cy, cz);
            sky_sum += u16::from(s);
            blk_sum += u16::from(b);
            count += 1;
        }

        sky[k] = ((sky_sum + count / 2) / count).min(15) as u8;
        blk[k] = (((blk_sum + count / 2) / count).min(15) as u8).max(self_emission);
    }

    (ao, sky, blk)
}

#[inline]
fn should_flip_diagonal(ao: [u8; 4]) -> bool {
    let f0 = AO_CURVE[usize::from(ao[0])];
    let f1 = AO_CURVE[usize::from(ao[1])];
    let f2 = AO_CURVE[usize::from(ao[2])];
    let f3 = AO_CURVE[usize::from(ao[3])];
    f0 + f2 < f1 + f3
}

#[inline]
pub(crate) fn light_level_curve(level: u8) -> f32 {
    let l = f32::from(level.min(15)) / 15.0;
    0.16 + 0.84 * (l / (2.2 - 1.2 * l))
}

#[inline]
pub(crate) fn light_rgb(sky: u8, block: u8) -> [f32; 3] {
    let sky_v = light_level_curve(sky);
    let blk_v = light_level_curve(block);
    let total = sky_v.max(blk_v);
    let warm_mix = if block > 0 {
        ((blk_v - sky_v * 0.5).max(0.0) / total.max(0.001)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let r = total;
    let g = total * (1.0 - 0.14 * warm_mix);
    let b = total * (1.0 - 0.34 * warm_mix);
    [r, g, b]
}

#[inline]
fn corner_tints(
    biome_rgb: [u8; 3],
    shade: f32,
    ao: [u8; 4],
    sky: [u8; 4],
    block: [u8; 4],
) -> [[f32; 3]; 4] {
    let br = f32::from(biome_rgb[0]) / 255.0;
    let bg = f32::from(biome_rgb[1]) / 255.0;
    let bb = f32::from(biome_rgb[2]) / 255.0;
    let mut out = [[0.0f32; 3]; 4];
    for k in 0..4 {
        let ao_f = AO_CURVE[usize::from(ao[k])];
        let l = light_rgb(sky[k], block[k]);
        let factor = shade * ao_f;
        out[k] = [br * factor * l[0], bg * factor * l[1], bb * factor * l[2]];
    }
    out
}

fn resolve_biome_rgb(
    tint: TintKind,
    sec: &FilteredSection,
    lx: usize,
    ly: usize,
    lz: usize,
) -> [u8; 3] {
    let sample_cell = || -> Option<[u8; 3]> {
        if sec.biome_tints.len() != 64 {
            return None;
        }
        let cell = ((ly >> 2) << 4) | ((lz >> 2) << 2) | (lx >> 2);
        let rgb = sec.biome_tints[cell];
        Some([
            ((rgb >> 16) & 0xFF) as u8,
            ((rgb >> 8) & 0xFF) as u8,
            (rgb & 0xFF) as u8,
        ])
    };

    match tint {
        TintKind::None => WHITE_RGB,
        TintKind::Constant(rgb) => [
            ((rgb >> 16) & 0xFF) as u8,
            ((rgb >> 8) & 0xFF) as u8,
            (rgb & 0xFF) as u8,
        ],
        TintKind::Grass => sample_cell().unwrap_or(DEFAULT_GRASS_RGB),
        TintKind::Foliage => sample_cell().map_or(DEFAULT_FOLIAGE_RGB, |[r, g, b]| {
            [
                ((u16::from(r) * 85) / 100) as u8,
                ((u16::from(g) * 92) / 100) as u8,
                ((u16::from(b) * 65) / 100) as u8,
            ]
        }),
        TintKind::DryFoliage => DEFAULT_DRY_FOLIAGE_RGB,
        TintKind::Water => sample_cell().map_or(DEFAULT_WATER_RGB, |[r, g, b]| {
            if r > 180 {
                [0x43, 0xA8, 0xD5]
            } else if g > 195 || b > 160 {
                [0x2D, 0x9C, 0xE0]
            } else if r < 120 {
                [0x39, 0x5B, 0xC8]
            } else {
                [
                    ((u16::from(DEFAULT_WATER_RGB[0]) * 7 + u16::from(r) / 3) / 8) as u8,
                    ((u16::from(DEFAULT_WATER_RGB[1]) * 7 + u16::from(g) * 2 / 3) / 8) as u8,
                    ((u16::from(DEFAULT_WATER_RGB[2]) * 7 + 200 + u16::from(b) / 8) / 8).min(255)
                        as u8,
                ]
            }
        }),
    }
}

#[inline]
fn is_submerged_or_water(models: &ModelTable<'_>, id: u16) -> bool {
    models
        .get(id)
        .is_some_and(|m| m.submerged || m.tint == TintKind::Water)
}

#[inline]
fn is_translucent_culled(
    models: &ModelTable<'_>,
    model: &BlockModelDef,
    face_idx: usize,
    neighbor_id: u16,
) -> bool {
    if model.pass != RenderPass::Translucent {
        return false;
    }
    if neighbor_id == model.id {
        return true;
    }
    let Some(nbr) = models.get(neighbor_id) else {
        return false;
    };
    if model.tint == TintKind::Water {
        return nbr.submerged
            || (nbr.pass == RenderPass::Translucent
                && (nbr.tint == TintKind::Water || nbr.is_full_cube));
    }
    if model.is_full_cube && face_idx != 1 {
        return nbr.pass == RenderPass::Translucent && nbr.tint == TintKind::Water;
    }
    false
}

fn water_column_depth(
    models: &ModelTable<'_>,
    hood: &SectionHood<'_>,
    wx: i32,
    wy: i32,
    wz: i32,
) -> u8 {
    let mut depth = 1u8;
    for dy in 1..i32::from(MAX_WATER_DEPTH) {
        if is_submerged_or_water(models, hood.model_id(wx, wy - dy, wz)) {
            depth += 1;
        } else {
            break;
        }
    }
    depth
}

#[inline]
fn modulate_water_depth_rgb(base: [u8; 3], depth: u8) -> [u8; 3] {
    let t = f32::from(depth.clamp(1, MAX_WATER_DEPTH) - 1) / f32::from(MAX_WATER_DEPTH - 1);
    let r = f32::from(base[0]);
    let g = f32::from(base[1]);
    let b = f32::from(base[2]);
    let shallow = [
        (r * 1.10).min(255.0),
        (g * 1.32 + 18.0).min(255.0),
        (b * 1.08 + 12.0).min(255.0),
    ];
    let deep = [r * 0.42, g * 0.48, b * 0.62];
    [
        (shallow[0] + (deep[0] - shallow[0]) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        (shallow[1] + (deep[1] - shallow[1]) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        (shallow[2] + (deep[2] - shallow[2]) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn resolve_face_rgb(
    models: &ModelTable<'_>,
    hood: &SectionHood<'_>,
    sec: &FilteredSection,
    model: &BlockModelDef,
    face_uv: &FaceUv,
    world: [i32; 3],
    local: [usize; 3],
) -> ([u8; 3], u8) {
    if !face_uv.tint {
        return (WHITE_RGB, 0);
    }
    let base = resolve_biome_rgb(model.tint, sec, local[0], local[1], local[2]);
    if model.tint == TintKind::Water {
        let depth = water_column_depth(models, hood, world[0], world[1], world[2]);
        (modulate_water_depth_rgb(base, depth), depth)
    } else {
        (base, 0)
    }
}

#[inline]
fn find_unit_cube_index(model: &BlockModelDef) -> Option<usize> {
    model
        .cuboids
        .iter()
        .position(|c| is_unit_cube(c) && c.faces.iter().all(Option::is_some))
        .or_else(|| model.cuboids.iter().position(is_unit_cube))
}

#[inline]
fn find_unit_cube(model: &BlockModelDef) -> Option<&ModelCuboid> {
    find_unit_cube_index(model).and_then(|idx| model.cuboids.get(idx))
}

#[inline]
fn is_unit_cube(c: &ModelCuboid) -> bool {
    c.rot_axis == 0 && approx_eq3(c.from, [0.0, 0.0, 0.0]) && approx_eq3(c.to, [1.0, 1.0, 1.0])
}

#[inline]
fn approx_eq3(a: [f32; 3], b: [f32; 3]) -> bool {
    (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4 && (a[2] - b[2]).abs() < 1e-4
}

#[inline]
fn face_has_zero_area(face_idx: usize, min_pt: [f32; 3], max_pt: [f32; 3]) -> bool {
    let dx = (max_pt[0] - min_pt[0]).abs();
    let dy = (max_pt[1] - min_pt[1]).abs();
    let dz = (max_pt[2] - min_pt[2]).abs();
    match face_idx {
        0 | 1 => dx < 1e-6 || dz < 1e-6,
        2 | 3 => dx < 1e-6 || dy < 1e-6,
        _ => dz < 1e-6 || dy < 1e-6,
    }
}

#[inline]
fn is_flush_outer_face(face_idx: usize, min_pt: [f32; 3], max_pt: [f32; 3]) -> bool {
    match face_idx {
        0 => min_pt[1].abs() < 1e-4,
        1 => (max_pt[1] - 1.0).abs() < 1e-4,
        2 => min_pt[2].abs() < 1e-4,
        3 => (max_pt[2] - 1.0).abs() < 1e-4,
        4 => min_pt[0].abs() < 1e-4,
        _ => (max_pt[0] - 1.0).abs() < 1e-4,
    }
}

#[inline]
fn is_unit_corner(p: [f32; 3]) -> bool {
    p.iter().all(|&v| v.abs() < 1e-4 || (v - 1.0).abs() < 1e-4)
}

#[inline]
fn rotate_vec(v: [f32; 3], axis: u8, sin_a: f32, cos_a: f32) -> [f32; 3] {
    match axis {
        1 => [
            v[0],
            v[1] * cos_a - v[2] * sin_a,
            v[1] * sin_a + v[2] * cos_a,
        ],
        2 => [
            v[0] * cos_a + v[2] * sin_a,
            v[1],
            -v[0] * sin_a + v[2] * cos_a,
        ],
        3 => [
            v[0] * cos_a - v[1] * sin_a,
            v[0] * sin_a + v[1] * cos_a,
            v[2],
        ],
        _ => v,
    }
}

#[inline]
fn rotate_point(p: [f32; 3], origin: [f32; 3], axis: u8, sin_a: f32, cos_a: f32) -> [f32; 3] {
    let rel = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
    let rot = rotate_vec(rel, axis, sin_a, cos_a);
    [origin[0] + rot[0], origin[1] + rot[1], origin[2] + rot[2]]
}

#[inline]
fn normal_shade(n: [f32; 3]) -> f32 {
    let up = n[1].max(0.0);
    let down = (-n[1]).max(0.0);
    n[0] * n[0] * 0.6 + n[2] * n[2] * 0.8 + up * up + down * down * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_cube_model(id: u16, pass: RenderPass, opaque: bool, tint: TintKind) -> BlockModelDef {
        let face = |idx: usize| {
            Some(FaceUv {
                u0: 0.0,
                v0: 0.0,
                u1: 0.25,
                v1: 0.25,
                tint: tint != TintKind::None && idx == 1,
                cull_face: idx as u8,
            })
        };
        BlockModelDef {
            id,
            pass,
            is_full_cube: true,
            opaque,
            submerged: false,
            light_emission: 0,
            tint,
            cuboids: vec![ModelCuboid {
                from: [0.0, 0.0, 0.0],
                to: [1.0, 1.0, 1.0],
                faces: std::array::from_fn(face),
                rot_axis: 0,
                rot_angle: 0.0,
                rot_origin: [0.5, 0.5, 0.5],
            }],
            textures: Vec::new(),
            triangles: Vec::new(),
        }
    }

    fn empty_section(y: i8) -> FilteredSection {
        FilteredSection {
            y,
            palette: vec![AIR_MODEL_ID],
            block_indices: vec![0; 4096],
            skylight: vec![0xFF; 2048],
            blocklight: Vec::new(),
            biome_tints: Vec::new(),
        }
    }

    fn set_block(sec: &mut FilteredSection, lx: usize, ly: usize, lz: usize, model_id: u16) {
        let pal_idx = if let Some(pos) = sec.palette.iter().position(|&id| id == model_id) {
            pos as u16
        } else {
            sec.palette.push(model_id);
            (sec.palette.len() - 1) as u16
        };
        sec.block_indices[ly * 256 + lz * 16 + lx] = pal_idx;
    }

    #[test]
    fn greedy_merges_2x2_flat_stone_and_culls_hidden_solid() {
        let stone_id = 2u16;
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![unit_cube_model(
                stone_id,
                RenderPass::Opaque,
                true,
                TintKind::None,
            )],
        };

        // Case 1: 2x2 stone surrounded below and on all 4 sides by HIDDEN_SOLID_MODEL_ID
        // -> only the top 2x2 face is exposed, merging into 1 quad (4 verts, 6 indices).
        let mut sec = empty_section(0);
        for z in 1..=4 {
            for x in 1..=4 {
                set_block(&mut sec, x, 0, z, HIDDEN_SOLID_MODEL_ID);
                if (2..=3).contains(&x) && (2..=3).contains(&z) {
                    set_block(&mut sec, x, 1, z, stone_id);
                } else {
                    set_block(&mut sec, x, 1, z, HIDDEN_SOLID_MODEL_ID);
                }
            }
        }
        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };
        let mesh = mesh_chunks(&models, &[chunk]);
        assert_eq!(mesh.vertices.len(), 4 * FLOATS_PER_VERTEX);
        assert_eq!(mesh.indices.len(), 6);
        assert_eq!(mesh.opaque_index_count, 6);
        assert_eq!(mesh.cutout_index_count, 0);
        assert_eq!(&mesh.vertices[12..14], &[1.0, 0.0]);

        // Case 2: Pure HIDDEN_SOLID_MODEL_ID chunk emits 0 faces.
        let mut hidden_sec = empty_section(0);
        hidden_sec.palette = vec![HIDDEN_SOLID_MODEL_ID];
        let hidden_chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![hidden_sec],
        };
        let hidden_mesh = mesh_chunks(&models, &[hidden_chunk]);
        assert!(hidden_mesh.vertices.is_empty());
        assert!(hidden_mesh.indices.is_empty());
        assert_eq!(hidden_mesh.opaque_index_count, 0);
        assert_eq!(hidden_mesh.cutout_index_count, 0);
    }

    #[test]
    fn cross_chunk_culling_removes_seam_faces() {
        let stone_id = 2u16;
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![unit_cube_model(
                stone_id,
                RenderPass::Opaque,
                true,
                TintKind::None,
            )],
        };
        let mut sec0 = empty_section(0);
        let mut sec1 = empty_section(0);
        set_block(&mut sec0, 15, 0, 5, stone_id);
        set_block(&mut sec1, 0, 0, 5, stone_id);
        let c0 = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec0],
        };
        let c1 = FilteredChunkShell {
            cx: 1,
            cz: 0,
            min_section: 0,
            sections: vec![sec1],
        };
        let mesh = mesh_chunks(&models, &[c0, c1]);
        // Two touching cubes form a 2x1x1 prism -> 6 merged outer quads (24 verts, 36 indices),
        // or 10 faces without cross-chunk merge (top/bottom/sides split across chunk seam = 10 quads = 40 verts).
        // Crucial check: ZERO vertices lie inside the shared x = 16.0 seam with outward +/-X normal!
        let mut seam_x_faces = 0usize;
        for tri in mesh.indices.chunks_exact(3) {
            let p0 = &mesh.vertices[tri[0] as usize * FLOATS_PER_VERTEX..][..3];
            let p1 = &mesh.vertices[tri[1] as usize * FLOATS_PER_VERTEX..][..3];
            let p2 = &mesh.vertices[tri[2] as usize * FLOATS_PER_VERTEX..][..3];
            if (p0[0] - 16.0).abs() < 1e-4
                && (p1[0] - 16.0).abs() < 1e-4
                && (p2[0] - 16.0).abs() < 1e-4
            {
                seam_x_faces += 1;
            }
        }
        assert_eq!(seam_x_faces, 0);
        assert_eq!(mesh.vertices.len(), 10 * 4 * FLOATS_PER_VERTEX);
    }

    #[test]
    fn reversed_y_keeps_the_floor_below_the_rim_and_the_walls_facing_inward() {
        let mut model = unit_cube_model(3, RenderPass::Cutout, false, TintKind::None);
        model.is_full_cube = false;
        let inner = &mut model.cuboids[0];
        inner.from = [0.125, 1.0, 0.125];
        inner.to = [0.875, 0.125, 0.875];
        inner.faces[0] = None;
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![model],
        };
        let mut sec = empty_section(0);
        set_block(&mut sec, 4, 2, 7, 3);
        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };
        let mesh = mesh_chunks(&models, &[chunk]);
        assert_eq!(mesh.cutout_index_count, 30);
        let vertex = |i: usize| &mesh.vertices[i * FLOATS_PER_VERTEX..][..3];
        for i in 0..4 {
            assert_eq!(vertex(i)[1], 2.125);
        }
        // North wall: its first edge rises, so the indexed face points south.
        assert_eq!(vertex(4), &[4.875, 2.125, 7.125]);
        assert_eq!(vertex(5), &[4.875, 3.0, 7.125]);
        assert_eq!(vertex(6), &[4.125, 3.0, 7.125]);
    }

    #[test]
    fn custom_rotated_cuboid_polydecorations_bench() {
        let bench_id = 10u16;
        // Rotated backrest element from `polydecorations:block/base_bench` (22.5 deg around X at origin [0,0,0])
        let bench_model = BlockModelDef {
            id: bench_id,
            pass: RenderPass::Opaque,
            is_full_cube: false,
            opaque: false,
            submerged: false,
            light_emission: 0,
            tint: TintKind::None,
            cuboids: vec![ModelCuboid {
                from: [0.75, 0.6875, 0.5],
                to: [0.875, 1.1875, 0.625],
                faces: [
                    None,
                    Some(FaceUv {
                        u0: 0.0,
                        v0: 0.0,
                        u1: 0.125,
                        v1: 0.125,
                        tint: false,
                        cull_face: 255,
                    }),
                    None,
                    None,
                    None,
                    None,
                ],
                rot_axis: 1,
                rot_angle: 22.5,
                rot_origin: [0.0, 0.0, 0.0],
            }],
            textures: Vec::new(),
            triangles: Vec::new(),
        };
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![bench_model],
        };
        let mut sec = empty_section(0);
        set_block(&mut sec, 4, 2, 7, bench_id);
        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };

        let mesh = mesh_chunks(&models, &[chunk]);
        assert_eq!(mesh.vertices.len(), 4 * FLOATS_PER_VERTEX);
        assert_eq!(mesh.indices.len(), 6);

        let (sin_a, cos_a) = 22.5f32.to_radians().sin_cos();
        // Corner v0 of +Y face is [0.75, 1.1875, 0.5] before rotation
        let expected_x = 4.0 + 0.75;
        let expected_y = 2.0 + (1.1875 * cos_a - 0.5 * sin_a);
        let expected_z = 7.0 + (1.1875 * sin_a + 0.5 * cos_a);
        assert!((mesh.vertices[0] - expected_x).abs() < 1e-4);
        assert!((mesh.vertices[1] - expected_y).abs() < 1e-4);
        assert!((mesh.vertices[2] - expected_z).abs() < 1e-4);
        // Custom face uses 0..1 local_uv and tile_rect (u0, v0, du, dv)
        let expected_local = [[0.0f32, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
        for (k, exp) in expected_local.iter().enumerate() {
            let v = &mesh.vertices[k * FLOATS_PER_VERTEX..(k + 1) * FLOATS_PER_VERTEX];
            assert_eq!(&v[3..5], exp);
            assert_eq!(&v[5..9], &[0.0, 0.0, 0.125, 0.125]);
        }
    }

    #[test]
    fn concave_ao_darkens_corner_vertex_and_flips_diagonal() {
        let stone_id = 2u16;
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![unit_cube_model(
                stone_id,
                RenderPass::Opaque,
                true,
                TintKind::None,
            )],
        };

        let mut sec = empty_section(0);
        // Floor block under test at (4, 0, 4)
        set_block(&mut sec, 4, 0, 4, stone_id);
        // Two walls at y=1 adjacent to the NW (-X, -Z) corner (4.0, 1.0, 4.0) -> occ = 3 (ao = 0.42)
        set_block(&mut sec, 3, 1, 4, stone_id);
        set_block(&mut sec, 4, 1, 3, stone_id);

        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };
        let mesh = mesh_chunks(&models, &[chunk]);

        // Locate the +Y top quad of block (4, 0, 4): y == 1.0 and x in 4..=5, z in 4..=5
        let quad_stride = 4 * FLOATS_PER_VERTEX;
        let mut corner_tint = None;
        let mut open_tint = None;
        let mut top_quad_verts = None;
        for q in 0..(mesh.vertices.len() / quad_stride) {
            let base = q * quad_stride;
            let v0 = &mesh.vertices[base..base + FLOATS_PER_VERTEX];
            let v2 = &mesh.vertices[base + 2 * FLOATS_PER_VERTEX..base + 3 * FLOATS_PER_VERTEX];
            if (v0[1] - 1.0).abs() < 1e-4
                && (v2[1] - 1.0).abs() < 1e-4
                && (v0[0] - 4.0).abs() < 1e-4
                && (v0[2] - 4.0).abs() < 1e-4
                && (v2[0] - 5.0).abs() < 1e-4
                && (v2[2] - 5.0).abs() < 1e-4
            {
                corner_tint = Some(v0[9]);
                open_tint = Some(v2[9]);
                top_quad_verts = Some(q as u32 * 4);
                break;
            }
        }

        let c_t = corner_tint.expect("top face of (4,0,4) missing");
        let o_t = open_tint.unwrap();
        assert!(
            c_t < o_t * 0.5,
            "expected concave corner tint ({c_t}) to be much darker than open vertex ({o_t})"
        );
        // Verify diagonal flip occurred (ao0=3 -> 0.42, ao2=0 -> 1.0, ao1=1 -> 0.78, ao3=1 -> 0.78)
        let v_base = top_quad_verts.unwrap();
        let quad_idx = mesh
            .indices
            .chunks_exact(6)
            .find(|w| w.iter().all(|&i| i >= v_base && i < v_base + 4))
            .expect("top quad indices missing");
        assert_eq!(
            quad_idx,
            &[
                v_base + 1,
                v_base + 2,
                v_base + 3,
                v_base + 1,
                v_base + 3,
                v_base
            ]
        );
    }

    #[test]
    fn emits_geometry_in_opaque_cutout_translucent_order() {
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![
                unit_cube_model(2, RenderPass::Opaque, true, TintKind::None),
                unit_cube_model(3, RenderPass::Cutout, false, TintKind::Foliage),
                unit_cube_model(4, RenderPass::Translucent, false, TintKind::Water),
            ],
        };
        let mut sec = empty_section(0);
        // Place in reverse pass order in the grid to prove pass sorting
        set_block(&mut sec, 1, 0, 1, 4);
        set_block(&mut sec, 5, 0, 5, 3);
        set_block(&mut sec, 9, 0, 9, 2);
        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };

        let mesh = mesh_chunks(&models, &[chunk]);
        // Each isolated cube has 6 faces -> 24 verts, 36 indices per block
        assert_eq!(mesh.vertices.len(), 3 * 24 * FLOATS_PER_VERTEX);
        assert_eq!(mesh.indices.len(), 3 * 36);
        assert_eq!(mesh.opaque_index_count, 36);
        assert_eq!(mesh.cutout_index_count, 36);
        let opaque_end = mesh.opaque_index_count as usize;
        let cutout_end = opaque_end + mesh.cutout_index_count as usize;
        // First 24 vertices belong to Opaque block at x in 9..=10
        assert!((9.0..=10.0).contains(&mesh.vertices[0]));
        // Next 24 vertices belong to Cutout block at x in 5..=6
        assert!((5.0..=6.0).contains(&mesh.vertices[24 * FLOATS_PER_VERTEX]));
        // Last 24 vertices belong to Translucent block at x in 1..=2
        assert!((1.0..=2.0).contains(&mesh.vertices[48 * FLOATS_PER_VERTEX]));
        for &idx in &mesh.indices[..opaque_end] {
            let x = mesh.vertices[idx as usize * FLOATS_PER_VERTEX];
            assert!((9.0..=10.0).contains(&x));
        }
        for &idx in &mesh.indices[opaque_end..cutout_end] {
            let x = mesh.vertices[idx as usize * FLOATS_PER_VERTEX];
            assert!((5.0..=6.0).contains(&x));
        }
        for &idx in &mesh.indices[cutout_end..] {
            let x = mesh.vertices[idx as usize * FLOATS_PER_VERTEX];
            assert!((1.0..=2.0).contains(&x));
        }
        for (block, expected_flags) in [(0usize, 0.0), (24, HM2_FLAG_CUTOUT), (48, HM2_FLAG_WATER)]
        {
            let base = block * FLOATS_PER_VERTEX;
            assert_eq!(mesh.vertices[base + 12], 1.0);
            assert_eq!(mesh.vertices[base + 13], expected_flags);
        }
    }

    #[test]
    fn water_tint_varies_by_biome_tints() {
        let mut sec = empty_section(0);
        assert_eq!(
            resolve_biome_rgb(TintKind::Water, &sec, 4, 0, 4),
            DEFAULT_WATER_RGB
        );

        sec.biome_tints = vec![0x59C93C; 64]; // lush jungle
        let lush = resolve_biome_rgb(TintKind::Water, &sec, 4, 0, 4);
        assert_eq!(lush, [0x2D, 0x9C, 0xE0]);

        sec.biome_tints = vec![0xBFB755; 64]; // warm dry desert
        let warm = resolve_biome_rgb(TintKind::Water, &sec, 4, 0, 4);
        assert_eq!(warm, [0x43, 0xA8, 0xD5]);

        sec.biome_tints = vec![0x6A7039; 64]; // cold/low-R swamp
        let cold = resolve_biome_rgb(TintKind::Water, &sec, 4, 0, 4);
        assert_eq!(cold, [0x39, 0x5B, 0xC8]);

        sec.biome_tints = vec![0x91BD59; 64]; // temperate plains
        let plains = resolve_biome_rgb(TintKind::Water, &sec, 4, 0, 4);
        assert_ne!(plains, lush);
        assert_ne!(plains, warm);
        assert_ne!(plains, cold);

        // Translucent-only water mesh has opaque_index_count == 0, cutout_index_count == 0, and carries biome water tint
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![unit_cube_model(
                4,
                RenderPass::Translucent,
                false,
                TintKind::Water,
            )],
        };
        sec.biome_tints = vec![0x59C93C; 64];
        set_block(&mut sec, 4, 0, 4, 4);
        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };
        let mesh = mesh_chunks(&models, &[chunk]);
        assert_eq!(mesh.opaque_index_count, 0);
        assert_eq!(mesh.cutout_index_count, 0);
        assert_eq!(mesh.indices.len(), 36);
        let top_v = (0..mesh.vertices.len() / FLOATS_PER_VERTEX)
            .map(|i| &mesh.vertices[i * FLOATS_PER_VERTEX..(i + 1) * FLOATS_PER_VERTEX])
            .find(|v| (v[1] - 1.0).abs() < 1e-4)
            .expect("water top vertex missing");
        assert!(top_v[11] > top_v[10] && top_v[10] > top_v[9]);
    }

    #[test]
    fn cross_chunk_ao_warm_blocklight_and_biome_tint() {
        let stone_id = 2u16;
        let grass_id = 5u16;
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![
                unit_cube_model(stone_id, RenderPass::Opaque, true, TintKind::None),
                unit_cube_model(grass_id, RenderPass::Opaque, true, TintKind::Grass),
            ],
        };

        let mut left_sec = empty_section(0);
        left_sec.skylight.clear();
        left_sec.blocklight = vec![0xFF; 2048];
        set_block(&mut left_sec, 15, 1, 4, stone_id);

        let mut right_sec = empty_section(0);
        right_sec.skylight.clear();
        right_sec.blocklight = vec![0xFF; 2048];
        right_sec.biome_tints = vec![0x64C832; 64]; // R=100, G=200, B=50
        set_block(&mut right_sec, 0, 0, 4, stone_id);
        set_block(&mut right_sec, 2, 0, 2, grass_id);

        let c_left = FilteredChunkShell {
            cx: -1,
            cz: 0,
            min_section: 0,
            sections: vec![left_sec],
        };
        let c_right = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![right_sec],
        };
        let mesh = mesh_chunks(&models, &[c_left, c_right]);

        let quad_stride = 4 * FLOATS_PER_VERTEX;
        let mut saw_stone_top = false;
        let mut saw_grass_top = false;
        for q in 0..(mesh.vertices.len() / quad_stride) {
            let base = q * quad_stride;
            let v0 = &mesh.vertices[base..base + FLOATS_PER_VERTEX];
            let v2 = &mesh.vertices[base + 2 * FLOATS_PER_VERTEX..base + 3 * FLOATS_PER_VERTEX];
            if (v0[1] - 1.0).abs() < 1e-4 && (v2[1] - 1.0).abs() < 1e-4 {
                if v0[0].abs() < 1e-4 && (v0[2] - 4.0).abs() < 1e-4 {
                    // Cross-chunk AO from x=-1 darkens v0 relative to open v2
                    assert!(v0[9] < v2[9]);
                    // Warm blocklight glow: R > G > B on neutral stone
                    assert!(v2[9] > v2[10] && v2[10] > v2[11]);
                    saw_stone_top = true;
                } else if (v0[0] - 2.0).abs() < 1e-4 && (v0[2] - 2.0).abs() < 1e-4 {
                    // Biome tint [100, 200, 50] => G > R > B
                    assert!(v2[10] > v2[9] && v2[9] > v2[11]);
                    saw_grass_top = true;
                }
            }
        }
        assert!(saw_stone_top && saw_grass_top);
    }

    #[test]
    fn greedy_quad_tiles_local_uv_over_w_by_h_with_single_tile_rect() {
        let tile_id = 2u16;
        let mut model = unit_cube_model(tile_id, RenderPass::Opaque, true, TintKind::None);
        for face in model.cuboids[0].faces.iter_mut().flatten() {
            face.u0 = 0.25;
            face.v0 = 0.5;
            face.u1 = 0.375;
            face.v1 = 0.625;
        }
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![model],
        };

        // Exposed 3x2 top patch encased below and on all 4 sides by HIDDEN_SOLID_MODEL_ID.
        let mut sec = empty_section(0);
        for z in 1..=4 {
            for x in 1..=5 {
                set_block(&mut sec, x, 0, z, HIDDEN_SOLID_MODEL_ID);
                if (2..=4).contains(&x) && (2..=3).contains(&z) {
                    set_block(&mut sec, x, 1, z, tile_id);
                } else {
                    set_block(&mut sec, x, 1, z, HIDDEN_SOLID_MODEL_ID);
                }
            }
        }
        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };
        let mesh = mesh_chunks(&models, &[chunk]);
        assert_eq!(mesh.vertices.len(), 4 * FLOATS_PER_VERTEX);
        assert_eq!(mesh.indices.len(), 6);

        let expected_local = [[0.0f32, 0.0], [0.0, 2.0], [3.0, 2.0], [3.0, 0.0]];
        for (k, exp) in expected_local.iter().enumerate() {
            let v = &mesh.vertices[k * FLOATS_PER_VERTEX..(k + 1) * FLOATS_PER_VERTEX];
            assert_eq!(&v[3..5], exp);
            assert_eq!(&v[5..9], &[0.25, 0.5, 0.125, 0.125]);
        }
    }

    #[test]
    fn cutout_index_count_separates_opaque_cutout_translucent() {
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![
                unit_cube_model(2, RenderPass::Opaque, true, TintKind::None),
                unit_cube_model(3, RenderPass::Cutout, false, TintKind::Foliage),
                unit_cube_model(4, RenderPass::Translucent, false, TintKind::Water),
            ],
        };
        let mut sec = empty_section(0);
        // 2 isolated opaque blocks (72 indices), 1 cutout block (36 indices), 3 translucent blocks (108 indices)
        set_block(&mut sec, 1, 0, 1, 2);
        set_block(&mut sec, 4, 0, 1, 2);
        set_block(&mut sec, 7, 0, 7, 3);
        set_block(&mut sec, 10, 0, 10, 4);
        set_block(&mut sec, 12, 0, 10, 4);
        set_block(&mut sec, 14, 0, 10, 4);

        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };
        let mesh = mesh_chunks(&models, &[chunk]);
        assert_eq!(mesh.opaque_index_count, 72);
        assert_eq!(mesh.cutout_index_count, 36);
        assert_eq!(mesh.indices.len(), 72 + 36 + 108);

        let op_end = mesh.opaque_index_count as usize;
        let cut_end = op_end + mesh.cutout_index_count as usize;
        for &idx in &mesh.indices[..op_end] {
            let x = mesh.vertices[idx as usize * FLOATS_PER_VERTEX];
            assert!((1.0..=5.0).contains(&x));
        }
        for &idx in &mesh.indices[op_end..cut_end] {
            let x = mesh.vertices[idx as usize * FLOATS_PER_VERTEX];
            assert!((7.0..=8.0).contains(&x));
        }
        for &idx in &mesh.indices[cut_end..] {
            let x = mesh.vertices[idx as usize * FLOATS_PER_VERTEX];
            assert!((10.0..=15.0).contains(&x));
        }
        assert_eq!(mesh.vertices[13], 0.0);
        assert_eq!(
            mesh.vertices[mesh.indices[op_end] as usize * FLOATS_PER_VERTEX + 13],
            HM2_FLAG_CUTOUT
        );
        assert_eq!(
            mesh.vertices[mesh.indices[cut_end] as usize * FLOATS_PER_VERTEX + 13],
            HM2_FLAG_WATER
        );
    }

    #[test]
    fn water_depth_shades_shallow_brighter_than_deep_and_preserves_biome_tint() {
        let water_id = 4u16;
        let custom_water_id = 5u16;
        let mut custom_water = unit_cube_model(
            custom_water_id,
            RenderPass::Translucent,
            false,
            TintKind::Water,
        );
        custom_water.is_full_cube = false;
        custom_water.cuboids[0].to = [1.0, 0.875, 1.0];
        for face in custom_water.cuboids[0].faces.iter_mut().flatten() {
            face.tint = true;
            face.cull_face = 255;
        }

        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![
                unit_cube_model(water_id, RenderPass::Translucent, false, TintKind::Water),
                custom_water,
            ],
        };

        let mut sec = empty_section(0);
        sec.biome_tints = vec![0x91BD59; 64];
        // Adjacent shallow (depth 1) at x=4, z=2 and deep (depth 8) at x=5, z=2 -> must not greedy-merge.
        set_block(&mut sec, 4, 12, 2, water_id);
        for y in 5..=12 {
            set_block(&mut sec, 5, y, 2, water_id);
        }
        // Very deep (depth 12) at x=8, z=2.
        for y in 1..=12 {
            set_block(&mut sec, 8, y, 2, water_id);
        }
        // Custom 0.875-height water: shallow (depth 1) vs deep (depth 8).
        set_block(&mut sec, 4, 12, 8, custom_water_id);
        for y in 5..=12 {
            set_block(&mut sec, 5, y, 8, custom_water_id);
        }

        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };
        let mesh = mesh_chunks(&models, &[chunk]);

        let quad_stride = 4 * FLOATS_PER_VERTEX;
        let find_top_tint = |x0: f32, x1: f32, y_top: f32, z0: f32| -> [f32; 3] {
            for q in 0..(mesh.vertices.len() / quad_stride) {
                let base = q * quad_stride;
                let v0 = &mesh.vertices[base..base + FLOATS_PER_VERTEX];
                let v2 = &mesh.vertices[base + 2 * FLOATS_PER_VERTEX..base + 3 * FLOATS_PER_VERTEX];
                if (v0[1] - y_top).abs() < 1e-4
                    && (v2[1] - y_top).abs() < 1e-4
                    && (v0[0] - x0).abs() < 1e-4
                    && (v2[0] - x1).abs() < 1e-4
                    && (v0[2] - z0).abs() < 1e-4
                {
                    return [v0[9], v0[10], v0[11]];
                }
            }
            panic!("missing water top quad at x={x0}..{x1}, y={y_top}, z={z0}");
        };

        let shallow_rgb = find_top_tint(4.0, 5.0, 13.0, 2.0);
        let deep8_rgb = find_top_tint(5.0, 6.0, 13.0, 2.0);
        let deep12_rgb = find_top_tint(8.0, 9.0, 13.0, 2.0);
        assert!(shallow_rgb[2] > shallow_rgb[1] && shallow_rgb[1] > shallow_rgb[0]);
        assert!(deep8_rgb[2] > deep8_rgb[1] && deep8_rgb[1] > deep8_rgb[0]);
        assert!(
            shallow_rgb[0] > deep8_rgb[0]
                && shallow_rgb[1] > deep8_rgb[1]
                && shallow_rgb[2] > deep8_rgb[2]
        );
        assert!(deep8_rgb[1] > deep12_rgb[1] && deep8_rgb[2] > deep12_rgb[2]);

        let custom_shallow = find_top_tint(4.0, 5.0, 12.875, 8.0);
        let custom_deep8 = find_top_tint(5.0, 6.0, 12.875, 8.0);
        assert!(custom_shallow[1] > custom_deep8[1] && custom_shallow[2] > custom_deep8[2]);

        // Biome tint remains distinct under depth modulation (warm vs cold water).
        let warm = modulate_water_depth_rgb([0x43, 0xA8, 0xD5], 6);
        let cold = modulate_water_depth_rgb([0x39, 0x5B, 0xC8], 6);
        assert_ne!(warm, cold);
        assert!(warm[1] > cold[1]);
    }

    #[test]
    fn tint_kind_none_returns_white_rgb_even_with_biome_tints() {
        let mut sec = empty_section(0);
        sec.biome_tints = vec![0x33AA44; 64];
        assert_eq!(resolve_biome_rgb(TintKind::None, &sec, 4, 0, 4), WHITE_RGB);

        let mut model = unit_cube_model(2, RenderPass::Opaque, true, TintKind::None);
        for face in model.cuboids[0].faces.iter_mut().flatten() {
            face.tint = true;
        }
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![model],
        };
        set_block(&mut sec, 4, 0, 4, 2);
        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };
        let mesh = mesh_chunks(&models, &[chunk]);
        assert_eq!(mesh.indices.len(), 36);
        let top_v = (0..mesh.vertices.len() / FLOATS_PER_VERTEX)
            .map(|i| &mesh.vertices[i * FLOATS_PER_VERTEX..(i + 1) * FLOATS_PER_VERTEX])
            .find(|v| (v[1] - 1.0).abs() < 1e-4)
            .expect("top vertex missing");
        assert!((top_v[9] - top_v[10]).abs() < 1e-5 && (top_v[10] - top_v[11]).abs() < 1e-5);
        assert!((top_v[9] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn secondary_unit_overlay_cuboid_emits_to_cutout_nudged_and_culls_opaque() {
        let grass_id = 3u16;
        let base_cuboid = ModelCuboid {
            from: [0.0, 0.0, 0.0],
            to: [1.0, 1.0, 1.0],
            faces: std::array::from_fn(|idx| {
                Some(FaceUv {
                    u0: 0.0,
                    v0: 0.0,
                    u1: 0.25,
                    v1: 0.25,
                    tint: idx == 1,
                    cull_face: idx as u8,
                })
            }),
            rot_axis: 0,
            rot_angle: 0.0,
            rot_origin: [0.5, 0.5, 0.5],
        };
        let overlay_cuboid = ModelCuboid {
            from: [0.0, 0.0, 0.0],
            to: [1.0, 1.0, 1.0],
            faces: std::array::from_fn(|idx| {
                (idx >= 2).then_some(FaceUv {
                    u0: 0.25,
                    v0: 0.0,
                    u1: 0.5,
                    v1: 0.25,
                    tint: true,
                    cull_face: 255,
                })
            }),
            rot_axis: 0,
            rot_angle: 0.0,
            rot_origin: [0.5, 0.5, 0.5],
        };
        // Put overlay before base to verify find_unit_cube_index selects the 6-face primary cube.
        let grass_model = BlockModelDef {
            id: grass_id,
            pass: RenderPass::Opaque,
            is_full_cube: true,
            opaque: true,
            submerged: false,
            light_emission: 0,
            tint: TintKind::Grass,
            cuboids: vec![overlay_cuboid, base_cuboid],
            textures: Vec::new(),
            triangles: Vec::new(),
        };
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![grass_model],
        };

        let mut sec = empty_section(0);
        sec.biome_tints = vec![0x64C832; 64]; // R=100, G=200, B=50
        set_block(&mut sec, 4, 0, 4, grass_id);
        set_block(&mut sec, 5, 0, 4, HIDDEN_SOLID_MODEL_ID);

        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };
        let mesh = mesh_chunks(&models, &[chunk]);
        assert_eq!(mesh.opaque_index_count, 30);
        assert_eq!(mesh.cutout_index_count, 18);
        assert_eq!(mesh.indices.len(), 48);

        let quad_stride = 4 * FLOATS_PER_VERTEX;
        let mut saw_neg_z = false;
        let mut saw_pos_z = false;
        let mut saw_neg_x = false;
        for q in 5..(mesh.vertices.len() / quad_stride) {
            let base = q * quad_stride;
            let v0 = &mesh.vertices[base..base + FLOATS_PER_VERTEX];
            assert!(v0[10] > v0[9] && v0[9] > v0[11]);
            if (v0[2] - (4.0 - OVERLAY_NUDGE)).abs() < 1e-5 {
                saw_neg_z = true;
            } else if (v0[2] - (5.0 + OVERLAY_NUDGE)).abs() < 1e-5 {
                saw_pos_z = true;
            } else if (v0[0] - (4.0 - OVERLAY_NUDGE)).abs() < 1e-5 {
                saw_neg_x = true;
            }
        }
        assert!(saw_neg_z && saw_pos_z && saw_neg_x);
    }

    #[test]
    fn translucent_culling_omits_ice_water_interior_and_bottom_faces() {
        let ice_id = 2u16;
        let water_id = 3u16;
        let flowing_water_id = 4u16;

        let mut water_model =
            unit_cube_model(water_id, RenderPass::Translucent, false, TintKind::Water);
        water_model.is_full_cube = false;
        water_model.cuboids[0].to = [1.0, 0.875, 1.0];
        for face in water_model.cuboids[0].faces.iter_mut().flatten() {
            face.tint = true;
            face.cull_face = 255;
        }
        let mut flowing_model = water_model.clone();
        flowing_model.id = flowing_water_id;

        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![
                unit_cube_model(ice_id, RenderPass::Translucent, false, TintKind::None),
                water_model,
                flowing_model,
            ],
        };

        let mut sec = empty_section(0);
        // 1) Ice (y=5) over water (y=4) across x=4..=5, z=4.
        set_block(&mut sec, 4, 4, 4, water_id);
        set_block(&mut sec, 5, 4, 4, water_id);
        set_block(&mut sec, 4, 5, 4, ice_id);
        set_block(&mut sec, 5, 5, 4, ice_id);

        // 2) Ice beside water horizontally at z=8.
        set_block(&mut sec, 8, 4, 8, ice_id);
        set_block(&mut sec, 9, 4, 8, water_id);

        // 3) Underwater ice beneath water at (12,4,12).
        set_block(&mut sec, 12, 4, 12, ice_id);
        set_block(&mut sec, 12, 5, 12, water_id);

        // 4) Distinct water models side-by-side at z=12.
        set_block(&mut sec, 2, 8, 12, water_id);
        set_block(&mut sec, 3, 8, 12, flowing_water_id);

        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };
        let mesh = mesh_chunks(&models, &[chunk]);

        let quad_stride = 4 * FLOATS_PER_VERTEX;
        let quads: Vec<[[f32; 3]; 4]> = (0..mesh.vertices.len() / quad_stride)
            .map(|q| {
                std::array::from_fn(|k| {
                    let v = &mesh.vertices[(q * 4 + k) * FLOATS_PER_VERTEX..];
                    [v[0], v[1], v[2]]
                })
            })
            .collect();
        let count_quads = |pred: fn(&[[f32; 3]; 4]) -> bool| -> usize {
            quads.iter().filter(|q| pred(q)).count()
        };

        // (1) Ice over water: 0 water top faces (y=4.875), 0 ice bottom faces (y=5.0),
        //     0 interior seam faces (x=5.0), and 1 merged ice top quad (y=6.0).
        assert_eq!(
            count_quads(|q| {
                q.iter().all(|p| {
                    (p[1] - 4.875).abs() < 1e-4
                        && (3.9..=6.1).contains(&p[0])
                        && (3.9..=5.1).contains(&p[2])
                })
            }),
            0
        );
        assert_eq!(
            count_quads(|q| {
                q.iter().all(|p| {
                    (p[1] - 5.0).abs() < 1e-4
                        && (3.9..=6.1).contains(&p[0])
                        && (3.9..=5.1).contains(&p[2])
                })
            }),
            0
        );
        assert_eq!(
            count_quads(|q| {
                q.iter()
                    .all(|p| (p[0] - 5.0).abs() < 1e-4 && (3.9..=5.1).contains(&p[2]))
            }),
            0
        );
        assert_eq!(
            count_quads(|q| {
                q.iter().all(|p| {
                    (p[1] - 6.0).abs() < 1e-4
                        && (3.9..=6.1).contains(&p[0])
                        && (3.9..=5.1).contains(&p[2])
                })
            }),
            1
        );

        // (2) Ice beside water: 0 faces at shared x=9.0 boundary.
        assert_eq!(
            count_quads(|q| {
                q.iter()
                    .all(|p| (p[0] - 9.0).abs() < 1e-4 && (7.9..=9.1).contains(&p[2]))
            }),
            0
        );

        // (3) Underwater ice: water -Y culled, ice +Y (y=5.0) emitted once.
        assert_eq!(
            count_quads(|q| {
                q.iter().all(|p| {
                    (p[1] - 5.0).abs() < 1e-4
                        && (11.9..=13.1).contains(&p[0])
                        && (11.9..=13.1).contains(&p[2])
                })
            }),
            1
        );

        // (4) Water vs flowing_water: 0 faces at shared x=3.0 boundary.
        assert_eq!(
            count_quads(|q| {
                q.iter()
                    .all(|p| (p[0] - 3.0).abs() < 1e-4 && (11.9..=13.1).contains(&p[2]))
            }),
            0
        );
    }

    #[test]
    fn kelp_seagrass_and_waterlogged_blocks_eliminate_air_walls_and_emit_top_water() {
        let water_id = 2u16;
        let kelp_id = 3u16;
        let seagrass_id = 4u16;
        let slab_id = 5u16;
        let stone_id = 6u16;

        let mut water_model =
            unit_cube_model(water_id, RenderPass::Translucent, false, TintKind::Water);
        water_model.is_full_cube = false;
        water_model.cuboids[0].to = [1.0, 0.875, 1.0];
        for face in water_model.cuboids[0].faces.iter_mut().flatten() {
            face.u0 = 0.5;
            face.v0 = 0.5;
            face.u1 = 0.75;
            face.v1 = 0.75;
            face.tint = true;
            face.cull_face = 255;
        }

        let plant_model = |id: u16, tint: TintKind, top_y: f32| BlockModelDef {
            id,
            pass: RenderPass::Cutout,
            is_full_cube: false,
            opaque: false,
            submerged: true,
            light_emission: 0,
            tint,
            cuboids: vec![ModelCuboid {
                from: [0.2, 0.0, 0.49],
                to: [0.8, top_y, 0.51],
                faces: [
                    None,
                    None,
                    Some(FaceUv {
                        u0: 0.0,
                        v0: 0.0,
                        u1: 0.25,
                        v1: 0.25,
                        tint: false,
                        cull_face: 255,
                    }),
                    None,
                    None,
                    None,
                ],
                rot_axis: 0,
                rot_angle: 0.0,
                rot_origin: [0.5, 0.5, 0.5],
            }],
            textures: Vec::new(),
            triangles: Vec::new(),
        };

        let slab_model = BlockModelDef {
            id: slab_id,
            pass: RenderPass::Opaque,
            is_full_cube: false,
            opaque: false,
            submerged: true,
            light_emission: 0,
            tint: TintKind::None,
            cuboids: vec![ModelCuboid {
                from: [0.0, 0.0, 0.0],
                to: [1.0, 0.5, 1.0],
                faces: std::array::from_fn(|idx| {
                    Some(FaceUv {
                        u0: 0.0,
                        v0: 0.25,
                        u1: 0.25,
                        v1: 0.5,
                        tint: false,
                        cull_face: idx as u8,
                    })
                }),
                rot_axis: 0,
                rot_angle: 0.0,
                rot_origin: [0.5, 0.5, 0.5],
            }],
            textures: Vec::new(),
            triangles: Vec::new(),
        };

        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![
                water_model,
                plant_model(kelp_id, TintKind::Water, 1.0),
                plant_model(seagrass_id, TintKind::None, 0.8),
                slab_model,
                unit_cube_model(stone_id, RenderPass::Opaque, true, TintKind::None),
            ],
        };

        // Case A: Kelp surrounded horizontally & above by water (no exposed air around kelp).
        let mut sec_underwater = empty_section(0);
        for z in 3..=5 {
            for x in 3..=5 {
                set_block(&mut sec_underwater, x, 0, z, stone_id);
                set_block(&mut sec_underwater, x, 1, z, water_id);
                set_block(&mut sec_underwater, x, 2, z, water_id);
            }
        }
        set_block(&mut sec_underwater, 4, 1, 4, kelp_id);

        let mesh_a = mesh_chunks(
            &models,
            &[FilteredChunkShell {
                cx: 0,
                cz: 0,
                min_section: 0,
                sections: vec![sec_underwater],
            }],
        );
        assert_eq!(mesh_a.cutout_index_count, 6);
        let trans_start_a = (mesh_a.opaque_index_count + mesh_a.cutout_index_count) as usize;
        let trans_quads_a: Vec<[[f32; 3]; 4]> = mesh_a.indices[trans_start_a..]
            .chunks_exact(6)
            .map(|tri| {
                [0, 1, 2, 5].map(|k| {
                    let v = &mesh_a.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                    [v[0], v[1], v[2]]
                })
            })
            .collect();
        // Zero interior air-box walls or horizontal seam quads at kelp cell (4, 1, 4).
        let interior_kelp_walls = trans_quads_a.iter().filter(|q| {
            let on_x4 = q
                .iter()
                .all(|p| (p[0] - 4.0).abs() < 1e-4 && (4.0..=5.0).contains(&p[2]));
            let on_x5 = q
                .iter()
                .all(|p| (p[0] - 5.0).abs() < 1e-4 && (4.0..=5.0).contains(&p[2]));
            let on_z4 = q
                .iter()
                .all(|p| (p[2] - 4.0).abs() < 1e-4 && (4.0..=5.0).contains(&p[0]));
            let on_z5 = q
                .iter()
                .all(|p| (p[2] - 5.0).abs() < 1e-4 && (4.0..=5.0).contains(&p[0]));
            let on_y1875 = q.iter().all(|p| {
                (p[1] - 1.875).abs() < 1e-4
                    && (4.0..=5.0).contains(&p[0])
                    && (4.0..=5.0).contains(&p[2])
            });
            let on_y2 = q.iter().all(|p| {
                (p[1] - 2.0).abs() < 1e-4
                    && (4.0..=5.0).contains(&p[0])
                    && (4.0..=5.0).contains(&p[2])
            });
            let in_y1_2 = q.iter().all(|p| (0.99..=2.01).contains(&p[1]));
            ((on_x4 || on_x5 || on_z4 || on_z5) && in_y1_2) || on_y1875 || on_y2
        });
        assert_eq!(interior_kelp_walls.count(), 0);

        // Case B: Kelp, seagrass, and waterlogged slab exposed to air on top, flanked by water.
        let mut sec_surface = empty_section(0);
        sec_surface.biome_tints = vec![0x59C93C; 64];
        for z in 1..=3 {
            for x in 1..=5 {
                set_block(&mut sec_surface, x, 0, z, stone_id);
                set_block(&mut sec_surface, x, 1, z, water_id);
            }
        }
        set_block(&mut sec_surface, 2, 1, 2, kelp_id);
        set_block(&mut sec_surface, 3, 1, 2, seagrass_id);
        set_block(&mut sec_surface, 4, 1, 2, slab_id);

        // Isolated submerged seagrass (air on sides, air above) vs submerged kelp with water above & air on sides.
        set_block(&mut sec_surface, 10, 0, 10, stone_id);
        set_block(&mut sec_surface, 10, 1, 10, seagrass_id);
        set_block(&mut sec_surface, 12, 0, 10, stone_id);
        set_block(&mut sec_surface, 12, 1, 10, kelp_id);
        set_block(&mut sec_surface, 12, 2, 10, water_id);

        let mesh_b = mesh_chunks(
            &models,
            &[FilteredChunkShell {
                cx: 0,
                cz: 0,
                min_section: 0,
                sections: vec![sec_surface],
            }],
        );
        let trans_start_b = (mesh_b.opaque_index_count + mesh_b.cutout_index_count) as usize;
        let trans_quads_b: Vec<[[f32; FLOATS_PER_VERTEX]; 4]> = mesh_b.indices[trans_start_b..]
            .chunks_exact(6)
            .map(|tri| {
                [0, 1, 2, 5].map(|k| {
                    mesh_b.vertices[tri[k] as usize * FLOATS_PER_VERTEX
                        ..(tri[k] as usize + 1) * FLOATS_PER_VERTEX]
                        .try_into()
                        .unwrap()
                })
            })
            .collect();

        // Each of kelp (x=2), seagrass (x=3), slab (x=4) emits 1 top water quad at y=1.875 with water UV & biome water tint.
        for x0 in [2.0f32, 3.0, 4.0] {
            let tops: Vec<_> = trans_quads_b
                .iter()
                .filter(|q| {
                    q.iter().all(|v| (v[1] - 1.875).abs() < 1e-4)
                        && (q[0][0] - x0).abs() < 1e-4
                        && (q[2][0] - (x0 + 1.0)).abs() < 1e-4
                        && (q[0][2] - 2.0).abs() < 1e-4
                })
                .collect();
            assert_eq!(tops.len(), 1);
            assert_eq!(&tops[0][0][5..9], &[0.5, 0.5, 0.25, 0.25]);
            assert_eq!(tops[0][0][12], 1.0);
            assert_eq!(tops[0][0][13], HM2_FLAG_WATER);
            // Biome water tint: blue > green > red.
            assert!(tops[0][0][11] > tops[0][0][10] && tops[0][0][10] > tops[0][0][9]);
        }
        // No side water wall between kelp/seagrass/slab and adjacent water (x=2..=5, z=2..=3).
        for x_wall in [2.0f32, 3.0, 4.0, 5.0] {
            assert_eq!(
                trans_quads_b
                    .iter()
                    .filter(|q| q
                        .iter()
                        .all(|v| { (v[0] - x_wall).abs() < 1e-4 && (2.0..=3.0).contains(&v[2]) }))
                    .count(),
                0
            );
        }

        // Isolated seagrass at (10,1,10) has 1 top (y=1.875) + 4 side quads reaching y=1.875.
        let iso_sides: Vec<_> = trans_quads_b
            .iter()
            .filter(|q| {
                q.iter()
                    .all(|v| (9.99..=11.01).contains(&v[0]) && (9.99..=11.01).contains(&v[2]))
            })
            .collect();
        assert_eq!(iso_sides.len(), 5);
        assert!(iso_sides.iter().all(|q| q.iter().all(|v| v[1] <= 1.8751)));

        // Kelp at (12,1,10) with water at (12,2,10) emits 0 top at y=1.875 and 4 side quads reaching y=2.0.
        let col_lower_sides: Vec<_> = trans_quads_b
            .iter()
            .filter(|q| {
                q.iter().all(|v| {
                    (11.99..=13.01).contains(&v[0])
                        && (9.99..=11.01).contains(&v[2])
                        && v[1] <= 2.0001
                })
            })
            .collect();
        assert_eq!(col_lower_sides.len(), 4);
        assert!(
            col_lower_sides
                .iter()
                .all(|q| q.iter().any(|v| (v[1] - 2.0).abs() < 1e-4))
        );
    }

    #[test]
    fn mesh_chunks_in_bounds_culls_core_boundary_using_halo_without_emitting_halo() {
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![unit_cube_model(2, RenderPass::Opaque, true, TintKind::None)],
        };
        let mut core_sec = empty_section(0);
        set_block(&mut core_sec, 15, 0, 0, 2);
        let core = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![core_sec],
        };

        let mut halo_sec = empty_section(0);
        set_block(&mut halo_sec, 0, 0, 0, 2);
        set_block(&mut halo_sec, 5, 0, 0, 2);
        let halo = FilteredChunkShell {
            cx: 1,
            cz: 0,
            min_section: 0,
            sections: vec![halo_sec],
        };

        let mesh = mesh_chunks_in_bounds(&models, &[core.clone(), halo.clone()], 0, 0, 0, 0);
        // Core block has 5 exposed faces (the +X seam face at x=16 is culled by halo chunk).
        assert_eq!(mesh.vertices.len(), 20 * FLOATS_PER_VERTEX);
        assert_eq!(mesh.indices.len(), 30);
        assert_eq!(mesh.opaque_index_count, 30);
        for v in mesh.vertices.chunks_exact(FLOATS_PER_VERTEX) {
            assert!((14.99..=16.01).contains(&v[0]));
        }
        let seam_faces = mesh
            .indices
            .chunks_exact(6)
            .filter(|tri| {
                [0, 1, 2, 5].iter().all(|&k| {
                    let v = &mesh.vertices[tri[k] as usize * FLOATS_PER_VERTEX..];
                    (v[0] - 16.0).abs() < 1e-4
                })
            })
            .count();
        assert_eq!(seam_faces, 0);

        let empty = mesh_chunks_in_bounds(&models, &[core, halo], 1, 0, 0, 0);
        assert!(empty.vertices.is_empty());
        assert!(empty.indices.is_empty());
    }

    #[test]
    fn mirrored_uv_crop_preserves_negative_du_and_cutout_mesh_bounds_stay_tight() {
        let carrots_id = 3u16;
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![BlockModelDef {
                id: carrots_id,
                pass: RenderPass::Cutout,
                is_full_cube: false,
                opaque: false,
                submerged: false,
                light_emission: 0,
                tint: TintKind::None,
                cuboids: vec![ModelCuboid {
                    from: [0.0, 0.0, 0.25],
                    to: [1.0, 1.0, 0.25],
                    faces: [
                        None,
                        None,
                        Some(FaceUv {
                            u0: 0.25,
                            v0: 0.0,
                            u1: 0.0, // mirrored UVs (du < 0) like crop.json
                            v1: 0.25,
                            tint: false,
                            cull_face: 255,
                        }),
                        None,
                        None,
                        None,
                    ],
                    rot_axis: 0,
                    rot_angle: 0.0,
                    rot_origin: [0.5, 0.5, 0.5],
                }],
                textures: Vec::new(),
                triangles: Vec::new(),
            }],
        };

        let mut sec = empty_section(4);
        set_block(&mut sec, 5, 2, 7, carrots_id);
        let mesh = mesh_chunks(
            &models,
            &[FilteredChunkShell {
                cx: 3,
                cz: -2,
                min_section: 4,
                sections: vec![sec],
            }],
        );
        assert_eq!(mesh.opaque_index_count, 0);
        assert_eq!(mesh.cutout_index_count, 6);
        assert_eq!(&mesh.vertices[5..9], &[0.25, 0.0, -0.25, 0.25]);
        // Cutout-only chunk far from origin (x=53, y=66, z=-25) must NOT include [0,0,0] in bounds.
        assert!((mesh.bounds[0] - 53.0).abs() < 1e-4);
        assert!((mesh.bounds[1] - 66.0).abs() < 1e-4);
        assert!((mesh.bounds[2] - (-24.75)).abs() < 1e-4);
        assert!((mesh.bounds[3] - 54.0).abs() < 1e-4);
        assert!((mesh.bounds[4] - 67.0).abs() < 1e-4);
        assert!((mesh.bounds[5] - (-24.75)).abs() < 1e-4);
    }

    #[test]
    fn triangle_model_emits_three_vertices_with_absolute_uv() {
        let gear_id = 4u16;
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![BlockModelDef {
                id: gear_id,
                pass: RenderPass::Opaque,
                is_full_cube: false,
                opaque: false,
                submerged: false,
                light_emission: 0,
                tint: TintKind::None,
                cuboids: Vec::new(),
                textures: vec!["demo:block/gear".into()],
                triangles: vec![ModelTriangle {
                    pos: [[0.25, 0.25, 0.5], [0.75, 0.25, 0.5], [0.5, 0.75, 0.5]],
                    uv: [[0.1, 0.2], [0.3, 0.2], [0.2, 0.4]],
                    tex_id: 0,
                    tint: false,
                    cull_face: 255,
                    normal_axis: 3,
                    normal_positive: true,
                }],
            }],
        };

        let mut sec = empty_section(0);
        set_block(&mut sec, 4, 2, 7, gear_id);
        let mesh = mesh_chunks(
            &models,
            &[FilteredChunkShell {
                cx: 0,
                cz: 0,
                min_section: 0,
                sections: vec![sec],
            }],
        );
        assert_eq!(mesh.vertices.len(), 3 * FLOATS_PER_VERTEX);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        assert_eq!(mesh.opaque_index_count, 3);
        let v0 = &mesh.vertices[..FLOATS_PER_VERTEX];
        assert!((v0[0] - 4.25).abs() < 1e-4);
        assert!((v0[3] - 0.1).abs() < 1e-4);
        assert!((v0[4] - 0.2).abs() < 1e-4);
        assert_eq!(&v0[5..9], &[0.0, 0.0, 1.0, 1.0]);
        for c in &v0[9..12] {
            assert!((c - 0.8).abs() < 1e-4);
        }
    }

    #[test]
    fn triangle_against_opaque_neighbour_borrows_open_cardinal_light() {
        let gear_id = 4u16;
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![BlockModelDef {
                id: gear_id,
                pass: RenderPass::Opaque,
                is_full_cube: false,
                opaque: false,
                submerged: false,
                light_emission: 0,
                tint: TintKind::None,
                cuboids: Vec::new(),
                textures: vec!["demo:block/gear".into()],
                triangles: vec![ModelTriangle {
                    pos: [[0.25, 0.25, 1.0], [0.75, 0.25, 1.0], [0.5, 0.75, 1.0]],
                    uv: [[0.1, 0.2], [0.3, 0.2], [0.2, 0.4]],
                    tex_id: 0,
                    tint: false,
                    cull_face: 255,
                    normal_axis: 3,
                    normal_positive: true,
                }],
            }],
        };

        let mut sec = empty_section(0);
        sec.skylight = vec![0; 2048];
        // Open +X neighbour (5, 2, 7) is fully lit: idx = 2*256 + 7*16 + 5 = 629.
        sec.skylight[629 >> 1] = 0xF0;
        set_block(&mut sec, 4, 2, 7, gear_id);
        set_block(&mut sec, 4, 2, 8, HIDDEN_SOLID_MODEL_ID);
        let mesh = mesh_chunks(
            &models,
            &[FilteredChunkShell {
                cx: 0,
                cz: 0,
                min_section: 0,
                sections: vec![sec],
            }],
        );
        assert_eq!(mesh.vertices.len(), 3 * FLOATS_PER_VERTEX);
        let shade = normal_shade([0.0, 0.0, 1.0]);
        let v0 = &mesh.vertices[..FLOATS_PER_VERTEX];
        for c in &v0[9..12] {
            assert!((c - shade).abs() < 1e-4);
        }
    }

    #[test]
    fn flush_triangle_face_is_culled_by_opaque_neighbour() {
        let gear_id = 4u16;
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![BlockModelDef {
                id: gear_id,
                pass: RenderPass::Opaque,
                is_full_cube: false,
                opaque: false,
                submerged: false,
                light_emission: 0,
                tint: TintKind::None,
                cuboids: Vec::new(),
                textures: vec!["demo:block/gear".into()],
                triangles: vec![ModelTriangle {
                    pos: [[0.25, 1.0, 0.5], [0.75, 1.0, 0.5], [0.5, 1.0, 0.25]],
                    uv: [[0.1, 0.2], [0.3, 0.2], [0.2, 0.4]],
                    tex_id: 0,
                    tint: false,
                    cull_face: 1,
                    normal_axis: 2,
                    normal_positive: true,
                }],
            }],
        };

        let mut sec = empty_section(0);
        set_block(&mut sec, 4, 2, 7, gear_id);
        set_block(&mut sec, 4, 3, 7, HIDDEN_SOLID_MODEL_ID);
        let mesh = mesh_chunks(
            &models,
            &[FilteredChunkShell {
                cx: 0,
                cz: 0,
                min_section: 0,
                sections: vec![sec],
            }],
        );
        assert_eq!(mesh.vertices.len(), 0);

        let mut sec = empty_section(0);
        set_block(&mut sec, 4, 2, 7, gear_id);
        set_block(&mut sec, 4, 4, 7, HIDDEN_SOLID_MODEL_ID);
        let mesh = mesh_chunks(
            &models,
            &[FilteredChunkShell {
                cx: 0,
                cz: 0,
                min_section: 0,
                sections: vec![sec],
            }],
        );
        assert_eq!(mesh.vertices.len(), 3 * FLOATS_PER_VERTEX);
    }

    #[test]
    fn triangle_outside_cell_culls_against_the_correct_neighbour() {
        let gear_id = 4u16;
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![BlockModelDef {
                id: gear_id,
                pass: RenderPass::Opaque,
                is_full_cube: false,
                opaque: false,
                submerged: false,
                light_emission: 0,
                tint: TintKind::None,
                cuboids: Vec::new(),
                textures: vec!["demo:block/gear".into()],
                triangles: vec![ModelTriangle {
                    pos: [[2.0, 0.25, 0.5], [2.0, 0.75, 0.5], [2.0, 0.5, 0.75]],
                    uv: [[0.1, 0.2], [0.3, 0.2], [0.2, 0.4]],
                    tex_id: 0,
                    tint: false,
                    cull_face: 5,
                    normal_axis: 1,
                    normal_positive: true,
                }],
            }],
        };

        let mut sec = empty_section(0);
        set_block(&mut sec, 4, 2, 7, gear_id);
        set_block(&mut sec, 6, 2, 7, HIDDEN_SOLID_MODEL_ID);
        let mesh = mesh_chunks(
            &models,
            &[FilteredChunkShell {
                cx: 0,
                cz: 0,
                min_section: 0,
                sections: vec![sec],
            }],
        );
        assert_eq!(mesh.vertices.len(), 0);
    }
}
