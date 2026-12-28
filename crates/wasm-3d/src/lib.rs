pub mod decode;
pub mod lod_mesher;
pub mod mesher;
mod timing;

use decode::{Wasm3dError, decode_chunk_payload, decode_lod_payload, decompress_zstd};
use hoshisora_protocol::{AtlasModelsBin, LodSection};
use lod_mesher::{LodNeighbors, mesh_lod_section, mesh_lod_section_with_neighbors};
use mesher::{MeshBuffers, mesh_chunks_in_bounds};
use std::collections::{HashMap, VecDeque};
use timing::Profiler;
use wasm_bindgen::prelude::*;

const LOD_CACHE_CAP: usize = 384;

#[wasm_bindgen]
pub struct ChunkMesh {
    buffers: MeshBuffers,
}

#[wasm_bindgen]
impl ChunkMesh {
    #[wasm_bindgen(getter)]
    pub fn vertices(&self) -> js_sys::Float32Array {
        js_sys::Float32Array::from(self.buffers.vertices.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn indices(&self) -> js_sys::Uint32Array {
        js_sys::Uint32Array::from(self.buffers.indices.as_slice())
    }

    #[wasm_bindgen(getter)]
    pub fn opaque_index_count(&self) -> u32 {
        self.buffers.opaque_index_count
    }

    #[wasm_bindgen(getter)]
    pub fn cutout_index_count(&self) -> u32 {
        self.buffers.cutout_index_count
    }

    #[wasm_bindgen(getter)]
    pub fn bounds(&self) -> js_sys::Float32Array {
        js_sys::Float32Array::from(self.buffers.bounds.as_slice())
    }
}

#[wasm_bindgen]
pub struct MeshEngine {
    models: AtlasModelsBin,
    lod_cache: HashMap<(u8, i32, i32), LodSection>,
    lod_lru: VecDeque<(u8, i32, i32)>,
    profiler: Profiler,
}

impl MeshEngine {
    #[cfg(all(test, not(target_arch = "wasm32")))]
    fn from_models_bin_with_clock(
        models_bin: &[u8],
        clock: fn() -> f64,
    ) -> Result<Self, Wasm3dError> {
        let mut engine = Self::from_models_bin(models_bin)?;
        engine.profiler = Profiler::with_clock(clock);
        Ok(engine)
    }
    /// Decodes `models.bin` in pure Rust without touching JS error types.
    pub fn from_models_bin(models_bin: &[u8]) -> Result<Self, Wasm3dError> {
        let models = AtlasModelsBin::decode(models_bin)?;
        Ok(Self {
            models,
            lod_cache: HashMap::new(),
            lod_lru: VecDeque::new(),
            profiler: Profiler::new(),
        })
    }

    /// Decompresses a zstd `H3D1`/`H3DB` chunk payload and returns interleaved mesh buffers.
    pub fn mesh_chunk_zst_buffers(&self, zst_bytes: &[u8]) -> Result<MeshBuffers, Wasm3dError> {
        self.mesh_chunk_tile_zst_buffers(zst_bytes, i32::MIN, i32::MAX, i32::MIN, i32::MAX)
    }

    /// Decompresses a zstd `H3D1`/`H3DB` payload and meshes only chunks inside `[min_cx, max_cx] × [min_cz, max_cz]`.
    pub fn mesh_chunk_tile_zst_buffers(
        &self,
        zst_bytes: &[u8],
        min_cx: i32,
        max_cx: i32,
        min_cz: i32,
        max_cz: i32,
    ) -> Result<MeshBuffers, Wasm3dError> {
        self.profiler.begin();
        let decompress_start = self.profiler.start(0);
        let raw = decompress_zstd(zst_bytes)?;
        self.profiler.finish(0, decompress_start);
        let decode_start = self.profiler.start(1);
        let chunks = decode_chunk_payload(&raw)?;
        self.profiler.finish(1, decode_start);
        let mesh_start = self.profiler.start(2);
        let mesh = mesh_chunks_in_bounds(&self.models, &chunks, min_cx, max_cx, min_cz, max_cz);
        self.profiler.finish(2, mesh_start);
        Ok(mesh)
    }

    /// Decompresses a zstd `HLOD` section payload and returns interleaved LOD mesh buffers.
    pub fn mesh_lod_zst_buffers(&self, zst_bytes: &[u8]) -> Result<MeshBuffers, Wasm3dError> {
        self.profiler.begin();
        let decompress_start = self.profiler.start(0);
        let raw = decompress_zstd(zst_bytes)?;
        self.profiler.finish(0, decompress_start);
        let decode_start = self.profiler.start(1);
        let section = decode_lod_payload(&raw)?;
        self.profiler.finish(1, decode_start);
        let mesh_start = self.profiler.start(2);
        let mesh = mesh_lod_section(&section);
        self.profiler.finish(2, mesh_start);
        Ok(mesh)
    }

    fn promote_lod(&mut self, key: (u8, i32, i32)) {
        if let Some(pos) = self.lod_lru.iter().position(|&k| k == key) {
            self.lod_lru.remove(pos);
        }
        self.lod_lru.push_back(key);
    }

    /// Decompresses and inserts an `HLOD` section into the bounded LRU cache (`384` entries max).
    pub fn put_lod_zst_bytes(&mut self, zst_bytes: &[u8]) -> Result<(), Wasm3dError> {
        self.profiler.begin();
        let decompress_start = self.profiler.start(0);
        let raw = decompress_zstd(zst_bytes)?;
        self.profiler.finish(0, decompress_start);
        let decode_start = self.profiler.start(1);
        let section = decode_lod_payload(&raw)?;
        self.profiler.finish(1, decode_start);
        let key = (section.level, section.sx, section.sz);
        if self.lod_cache.contains_key(&key) {
            self.promote_lod(key);
        } else {
            while self.lod_cache.len() >= LOD_CACHE_CAP {
                let Some(oldest) = self.lod_lru.pop_front() else {
                    break;
                };
                self.lod_cache.remove(&oldest);
            }
            self.promote_lod(key);
        }
        self.lod_cache.insert(key, section);
        Ok(())
    }

    /// Meshes a cached `HLOD` section using its cached cardinal neighbors.
    pub fn mesh_cached_lod_buffers(
        &mut self,
        level: u8,
        sx: i32,
        sz: i32,
    ) -> Result<MeshBuffers, Wasm3dError> {
        self.mesh_cached_lod_buffers_masked(level, sx, sz, 0x0F)
    }

    fn mesh_cached_lod_buffers_masked(
        &mut self,
        level: u8,
        sx: i32,
        sz: i32,
        neighbor_mask: u8,
    ) -> Result<MeshBuffers, Wasm3dError> {
        self.profiler.begin();
        let Some(section) = self.lod_cache.get(&(level, sx, sz)) else {
            return Err(Wasm3dError::LodNotCached { level, sx, sz });
        };
        let neighbor = |dx: i32, dz: i32, bit: u8| {
            if neighbor_mask & bit == 0 {
                return None;
            }
            let x = sx.checked_add(dx)?;
            let z = sz.checked_add(dz)?;
            self.lod_cache.get(&(level, x, z))
        };
        let neighbors = LodNeighbors {
            neg_x: neighbor(-1, 0, 1),
            pos_x: neighbor(1, 0, 2),
            neg_z: neighbor(0, -1, 4),
            pos_z: neighbor(0, 1, 8),
        };
        let mesh_start = self.profiler.start(2);
        let mesh = mesh_lod_section_with_neighbors(section, neighbors);
        self.profiler.finish(2, mesh_start);
        self.promote_lod((level, sx, sz));
        Ok(mesh)
    }
}

#[wasm_bindgen]
impl MeshEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(models_bin: &[u8]) -> Result<MeshEngine, JsValue> {
        Self::from_models_bin(models_bin).map_err(|err| JsValue::from_str(&err.to_string()))
    }

    pub fn mesh_chunk_zst(&self, zst_bytes: &[u8]) -> Result<ChunkMesh, JsValue> {
        let buffers = self
            .mesh_chunk_zst_buffers(zst_bytes)
            .map_err(|err| JsValue::from_str(&err.to_string()))?;
        Ok(ChunkMesh { buffers })
    }

    pub fn mesh_chunk_tile_zst(
        &self,
        zst_bytes: &[u8],
        min_cx: i32,
        max_cx: i32,
        min_cz: i32,
        max_cz: i32,
    ) -> Result<ChunkMesh, JsValue> {
        let buffers = self
            .mesh_chunk_tile_zst_buffers(zst_bytes, min_cx, max_cx, min_cz, max_cz)
            .map_err(|err| JsValue::from_str(&err.to_string()))?;
        Ok(ChunkMesh { buffers })
    }

    pub fn mesh_lod_zst(&self, zst_bytes: &[u8]) -> Result<ChunkMesh, JsValue> {
        let buffers = self
            .mesh_lod_zst_buffers(zst_bytes)
            .map_err(|err| JsValue::from_str(&err.to_string()))?;
        Ok(ChunkMesh { buffers })
    }

    pub fn has_lod(&self, level: u8, sx: i32, sz: i32) -> bool {
        self.lod_cache.contains_key(&(level, sx, sz))
    }

    pub fn lod_cache_len(&self) -> usize {
        self.lod_cache.len()
    }

    pub fn clear_lod_cache(&mut self) {
        self.lod_cache.clear();
        self.lod_lru.clear();
    }

    pub fn set_profiling(&self, enabled: bool) {
        self.profiler.set_enabled(enabled);
    }

    pub fn last_timings_ms(&self) -> Vec<f64> {
        self.profiler.take()
    }

    pub fn put_lod_zst(&mut self, zst_bytes: &[u8]) -> Result<(), JsValue> {
        self.put_lod_zst_bytes(zst_bytes)
            .map_err(|err| JsValue::from_str(&err.to_string()))
    }

    pub fn mesh_cached_lod(&mut self, level: u8, sx: i32, sz: i32) -> Result<ChunkMesh, JsValue> {
        self.mesh_cached_lod_masked(level, sx, sz, 0x0F)
    }

    /// Meshes a cached section; mask bits select `-X`, `+X`, `-Z`, `+Z` neighbors in bits 0..=3.
    pub fn mesh_cached_lod_masked(
        &mut self,
        level: u8,
        sx: i32,
        sz: i32,
        neighbor_mask: u8,
    ) -> Result<ChunkMesh, JsValue> {
        let buffers = self
            .mesh_cached_lod_buffers_masked(level, sx, sz, neighbor_mask)
            .map_err(|err| JsValue::from_str(&err.to_string()))?;
        Ok(ChunkMesh { buffers })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::tests::{encode_h3db, wrap_zstd_raw_frame};
    use hoshisora_protocol::{
        AIR_MODEL_ID, BlockModelDef, FaceUv, FilteredChunkShell, FilteredSection, LOD_AIR_IDX,
        LOD_FLAG_OPAQUE, LOD_SECTION_XZ, LOD_SLICE_Y, LodMaterial, LodSection, LodSlice,
        ModelCuboid, RenderPass, TintKind,
    };

    fn fixed_clock() -> f64 {
        100.0
    }

    #[test]
    fn mesh_engine_end_to_end_h3db_zst() {
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![BlockModelDef {
                id: 2,
                pass: RenderPass::Opaque,
                is_full_cube: true,
                opaque: true,
                submerged: false,
                light_emission: 0,
                tint: TintKind::None,
                cuboids: vec![ModelCuboid {
                    from: [0.0, 0.0, 0.0],
                    to: [1.0, 1.0, 1.0],
                    faces: std::array::from_fn(|i| {
                        Some(FaceUv {
                            u0: 0.0,
                            v0: 0.0,
                            u1: 0.25,
                            v1: 0.25,
                            tint: false,
                            cull_face: i as u8,
                        })
                    }),
                    rot_axis: 0,
                    rot_angle: 0.0,
                    rot_origin: [0.5, 0.5, 0.5],
                }],
                textures: Vec::new(),
                triangles: Vec::new(),
            }],
        };

        let mut sec = FilteredSection {
            y: 0,
            palette: vec![AIR_MODEL_ID, 2],
            block_indices: vec![0; 4096],
            skylight: vec![0xFF; 2048],
            blocklight: Vec::new(),
            biome_tints: Vec::new(),
        };
        sec.block_indices[0] = 1; // (0, 0, 0)
        sec.block_indices[1] = 1; // (1, 0, 0)

        let chunk = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![sec],
        };

        let models_bytes = models.encode().unwrap();
        let engine = MeshEngine::from_models_bin(&models_bytes).unwrap();
        let zst = wrap_zstd_raw_frame(&encode_h3db(&[chunk]));
        let mesh = engine.mesh_chunk_zst_buffers(&zst).unwrap();
        // 2x1x1 stone prism merges into 6 quads (24 verts, 36 indices)
        assert_eq!(mesh.vertices.len(), 24 * mesher::FLOATS_PER_VERTEX);
        assert_eq!(mesh.indices.len(), 36);
        assert_eq!(mesh.opaque_index_count, 36);
        assert_eq!(mesh.cutout_index_count, 0);
    }

    #[test]
    fn mesh_engine_end_to_end_hlod_zst() {
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: Vec::new(),
        };
        let engine = MeshEngine::from_models_bin(&models.encode().unwrap()).unwrap();

        let mut slice = LodSlice {
            slice_y: 0,
            voxel_indices: vec![LOD_AIR_IDX; LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y],
            light: Vec::new(),
            top_heights: Vec::new(),
        };
        slice.voxel_indices[0] = 2; // (0,0,0) -> world [0..2)
        slice.voxel_indices[1] = 2; // (1,0,0) -> world [2..4)
        let section = LodSection {
            level: 1,
            sx: 0,
            sz: 0,
            materials: vec![LodMaterial {
                top_rgb: [120, 180, 90],
                side_rgb: [100, 100, 100],
                alpha: 255,
                flags: LOD_FLAG_OPAQUE,
            }],
            slices: vec![slice],
        };
        let zst = wrap_zstd_raw_frame(&section.encode().unwrap());
        let mesh = engine.mesh_lod_zst_buffers(&zst).unwrap();
        assert_eq!(mesh.vertices.len(), 24 * mesher::FLOATS_PER_VERTEX);
        assert_eq!(mesh.indices.len(), 36);
        assert_eq!(mesh.opaque_index_count, 36);
        assert_eq!(mesh.cutout_index_count, 0);
        assert_eq!(&mesh.vertices[5..9], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(mesh.vertices[12], 1.0);
        assert_eq!(mesh.vertices[13], hoshisora_protocol::HM2_FLAG_LOD_QUAD);
    }

    #[test]
    fn mesh_engine_bounded_tile_and_lod_cache_lru() {
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: vec![BlockModelDef {
                id: 2,
                pass: RenderPass::Opaque,
                is_full_cube: true,
                opaque: true,
                submerged: false,
                light_emission: 0,
                tint: TintKind::None,
                cuboids: vec![ModelCuboid {
                    from: [0.0, 0.0, 0.0],
                    to: [1.0, 1.0, 1.0],
                    faces: std::array::from_fn(|i| {
                        Some(FaceUv {
                            u0: 0.0,
                            v0: 0.0,
                            u1: 0.25,
                            v1: 0.25,
                            tint: false,
                            cull_face: i as u8,
                        })
                    }),
                    rot_axis: 0,
                    rot_angle: 0.0,
                    rot_origin: [0.5, 0.5, 0.5],
                }],
                textures: Vec::new(),
                triangles: Vec::new(),
            }],
        };

        let mut core_sec = FilteredSection {
            y: 0,
            palette: vec![AIR_MODEL_ID, 2],
            block_indices: vec![0; 4096],
            skylight: vec![0xFF; 2048],
            blocklight: Vec::new(),
            biome_tints: Vec::new(),
        };
        core_sec.block_indices[15] = 1; // (15, 0, 0)
        let core = FilteredChunkShell {
            cx: 0,
            cz: 0,
            min_section: 0,
            sections: vec![core_sec],
        };

        let mut halo_sec = FilteredSection {
            y: 0,
            palette: vec![AIR_MODEL_ID, 2],
            block_indices: vec![0; 4096],
            skylight: vec![0xFF; 2048],
            blocklight: Vec::new(),
            biome_tints: Vec::new(),
        };
        halo_sec.block_indices[0] = 1; // (0, 0, 0) at x=16
        let halo = FilteredChunkShell {
            cx: 1,
            cz: 0,
            min_section: 0,
            sections: vec![halo_sec],
        };

        let mut engine =
            MeshEngine::from_models_bin_with_clock(&models.encode().unwrap(), fixed_clock).unwrap();
        let tile_zst = wrap_zstd_raw_frame(&encode_h3db(&[core, halo]));
        let tile_mesh = engine
            .mesh_chunk_tile_zst_buffers(&tile_zst, 0, 0, 0, 0)
            .unwrap();
        assert_eq!(tile_mesh.indices.len(), 30);

        // Cache miss before put.
        assert!(!engine.has_lod(0, 0, 0));
        assert_eq!(engine.lod_cache_len(), 0);
        assert!(matches!(
            engine.mesh_cached_lod_buffers(0, 0, 0),
            Err(Wasm3dError::LodNotCached {
                level: 0,
                sx: 0,
                sz: 0
            })
        ));

        let stone_mat = LodMaterial {
            top_rgb: [120, 120, 120],
            side_rgb: [100, 100, 100],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
        };
        let mut s0 = LodSlice {
            slice_y: 0,
            voxel_indices: vec![LOD_AIR_IDX; LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y],
            light: Vec::new(),
            top_heights: Vec::new(),
        };
        s0.voxel_indices[31] = 2; // (31, 0, 0)
        let sec0 = LodSection {
            level: 0,
            sx: 0,
            sz: 0,
            materials: vec![stone_mat.clone()],
            slices: vec![s0],
        };
        let mut s1 = LodSlice {
            slice_y: 0,
            voxel_indices: vec![LOD_AIR_IDX; LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y],
            light: Vec::new(),
            top_heights: Vec::new(),
        };
        s1.voxel_indices[0] = 2; // (0, 0, 0) in sx=1
        let sec1 = LodSection {
            level: 0,
            sx: 1,
            sz: 0,
            materials: vec![stone_mat],
            slices: vec![s1],
        };

        engine
            .put_lod_zst_bytes(&wrap_zstd_raw_frame(&sec0.encode().unwrap()))
            .unwrap();
        engine
            .put_lod_zst_bytes(&wrap_zstd_raw_frame(&sec1.encode().unwrap()))
            .unwrap();

        assert!(engine.has_lod(0, 0, 0));
        assert!(engine.has_lod(0, 1, 0));
        assert!(!engine.has_lod(1, 0, 0));
        assert_eq!(engine.lod_cache_len(), 2);

        // A successful cached mesh hit refreshes (0, 0, 0) before the cache fills.
        let cached_mesh = engine.mesh_cached_lod_buffers(0, 0, 0).unwrap();
        assert_eq!(cached_mesh.indices.len(), 30);

        // Fill remaining capacity, then insert next -> the second entry (0, 1, 0) is evicted.
        for sx in 2..LOD_CACHE_CAP as i32 {
            let dummy = LodSection {
                level: 0,
                sx,
                sz: 0,
                materials: Vec::new(),
                slices: Vec::new(),
            };
            engine
                .put_lod_zst_bytes(&wrap_zstd_raw_frame(&dummy.encode().unwrap()))
                .unwrap();
        }
        let extra = LodSection {
            level: 0,
            sx: LOD_CACHE_CAP as i32,
            sz: 0,
            materials: Vec::new(),
            slices: Vec::new(),
        };
        engine
            .put_lod_zst_bytes(&wrap_zstd_raw_frame(&extra.encode().unwrap()))
            .unwrap();

        assert!(engine.mesh_cached_lod_buffers(0, 0, 0).is_ok());
        assert!(engine.has_lod(0, 0, 0));
        assert!(!engine.has_lod(0, 1, 0));
        assert!(matches!(
            engine.mesh_cached_lod_buffers(0, 1, 0),
            Err(Wasm3dError::LodNotCached {
                level: 0,
                sx: 1,
                sz: 0
            })
        ));
        assert!(
            engine
                .mesh_cached_lod_buffers(0, LOD_CACHE_CAP as i32, 0)
                .is_ok()
        );
        assert_eq!(engine.lod_cache_len(), LOD_CACHE_CAP);

        engine.clear_lod_cache();
        assert_eq!(engine.lod_cache_len(), 0);
        assert!(!engine.has_lod(0, 0, 0));
        assert!(matches!(
            engine.mesh_cached_lod_buffers(0, 0, 0),
            Err(Wasm3dError::LodNotCached {
                level: 0,
                sx: 0,
                sz: 0
            })
        ));
    }

    #[test]
    fn masked_cached_lod_selects_each_cardinal_neighbor_without_eviction() {
        fn section(
            sx: i32,
            sz: i32,
            cells: &[(usize, usize)],
            material: LodMaterial,
        ) -> LodSection {
            let mut slice = LodSlice {
                slice_y: 0,
                voxel_indices: vec![LOD_AIR_IDX; LOD_SECTION_XZ * LOD_SECTION_XZ * LOD_SLICE_Y],
                light: Vec::new(),
                top_heights: Vec::new(),
            };
            for &(x, z) in cells {
                slice.voxel_indices[z * LOD_SECTION_XZ + x] = 2;
            }
            LodSection {
                level: 0,
                sx,
                sz,
                materials: vec![material],
                slices: vec![slice],
            }
        }

        let target_material = LodMaterial {
            top_rgb: [1, 2, 3],
            side_rgb: [101, 102, 103],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
        };
        let neighbor_material = LodMaterial {
            top_rgb: [201, 202, 203],
            side_rgb: [204, 205, 206],
            alpha: 255,
            flags: LOD_FLAG_OPAQUE,
        };
        let target = section(0, 0, &[(0, 4), (31, 8), (12, 0), (20, 31)], target_material);
        let neighbors = [
            section(-1, 0, &[(31, 4)], neighbor_material.clone()),
            section(1, 0, &[(0, 8)], neighbor_material.clone()),
            section(0, -1, &[(12, 31)], neighbor_material.clone()),
            section(0, 1, &[(20, 0)], neighbor_material),
        ];
        let bytes = |s: &LodSection| wrap_zstd_raw_frame(&s.encode().unwrap());
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: Vec::new(),
        };

        let mut engine = MeshEngine::from_models_bin(&models.encode().unwrap()).unwrap();
        engine.put_lod_zst_bytes(&bytes(&target)).unwrap();
        let missing = engine.mesh_cached_lod_buffers(0, 0, 0).unwrap();
        assert_eq!(missing.indices.len(), 144);
        for neighbor in &neighbors {
            engine.put_lod_zst_bytes(&bytes(neighbor)).unwrap();
        }

        let count_plane = |mesh: &MeshBuffers, axis: usize, value: f32| {
            mesh.indices
                .chunks_exact(6)
                .filter(|tri| {
                    [0, 1, 2, 5].iter().all(|&k| {
                        (mesh.vertices[tri[k] as usize * mesher::FLOATS_PER_VERTEX + axis] - value)
                            .abs()
                            < 1e-6
                    })
                })
                .count()
        };
        let mask_zero = engine.mesh_cached_lod_buffers_masked(0, 0, 0, 0).unwrap();
        assert_eq!(mask_zero, missing);
        assert_eq!(engine.lod_lru.back(), Some(&(0, 0, 0)));
        assert_eq!(count_plane(&mask_zero, 0, 0.0), 1);
        assert!(
            mask_zero
                .vertices
                .chunks_exact(mesher::FLOATS_PER_VERTEX)
                .any(|v| {
                    v[0].abs() < 1e-6
                        && v[2] >= 4.0
                        && v[2] <= 5.0
                        && v[9..12]
                            .iter()
                            .zip([
                                101.0 / 255.0 * 0.6,
                                102.0 / 255.0 * 0.6,
                                103.0 / 255.0 * 0.6,
                            ])
                            .all(|(&actual, expected)| (actual - expected).abs() < 1e-6)
                })
        );

        for (mask, axis, value) in [(1, 0, 0.0), (2, 0, 32.0), (4, 2, 0.0), (8, 2, 32.0)] {
            let mesh = engine
                .mesh_cached_lod_buffers_masked(0, 0, 0, mask)
                .unwrap();
            assert_eq!(mesh.indices.len(), 138);
            assert_eq!(count_plane(&mesh, axis, value), 0);
        }

        let legacy = engine.mesh_cached_lod_buffers(0, 0, 0).unwrap();
        let all = engine
            .mesh_cached_lod_buffers_masked(0, 0, 0, 0x0F)
            .unwrap();
        assert_eq!(all, legacy);
        assert_eq!(all.indices.len(), 120);
        let legacy_api = engine.mesh_cached_lod(0, 0, 0).unwrap();
        let all_api = engine.mesh_cached_lod_masked(0, 0, 0, 0x0F).unwrap();
        assert_eq!(legacy_api.buffers, all_api.buffers);
        assert!(
            neighbors
                .iter()
                .all(|neighbor| engine.has_lod(0, neighbor.sx, neighbor.sz))
        );
    }

    #[test]
    fn profiling_is_opt_in_and_cached_mesh_is_separate() {
        let models = AtlasModelsBin {
            atlas_width: 64,
            atlas_height: 64,
            models: Vec::new(),
        };
        let mut engine =
            MeshEngine::from_models_bin_with_clock(&models.encode().unwrap(), fixed_clock).unwrap();
        let section = LodSection {
            level: 0,
            sx: 0,
            sz: 0,
            materials: Vec::new(),
            slices: Vec::new(),
        };
        let zst = wrap_zstd_raw_frame(&section.encode().unwrap());

        assert_eq!(engine.last_timings_ms(), vec![-1.0; 3]);
        engine.set_profiling(true);
        engine.put_lod_zst_bytes(&zst).unwrap();
        assert_eq!(engine.last_timings_ms(), vec![0.0, 0.0, -1.0]);
        engine.mesh_cached_lod_buffers(0, 0, 0).unwrap();
        assert_eq!(engine.last_timings_ms(), vec![-1.0, -1.0, 0.0]);
        assert_eq!(engine.last_timings_ms(), vec![-1.0; 3]);

        engine.set_profiling(false);
        engine.mesh_cached_lod_buffers(0, 0, 0).unwrap();
        assert_eq!(engine.last_timings_ms(), vec![-1.0; 3]);
    }
}
