pub mod decode;
pub mod lod_mesher;
pub mod mesher;

use decode::{Wasm3dError, decode_chunk_payload, decode_lod_payload, decompress_zstd};
use hoshisora_protocol::{AtlasModelsBin, LodSection};
use lod_mesher::{LodNeighbors, mesh_lod_section, mesh_lod_section_with_neighbors};
use mesher::{MeshBuffers, mesh_chunks_in_bounds};
use std::collections::{HashMap, VecDeque};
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
}

impl MeshEngine {
    /// Decodes `models.bin` in pure Rust without touching JS error types.
    pub fn from_models_bin(models_bin: &[u8]) -> Result<Self, Wasm3dError> {
        let models = AtlasModelsBin::decode(models_bin)?;
        Ok(Self {
            models,
            lod_cache: HashMap::new(),
            lod_lru: VecDeque::new(),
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
        let raw = decompress_zstd(zst_bytes)?;
        let chunks = decode_chunk_payload(&raw)?;
        Ok(mesh_chunks_in_bounds(
            &self.models,
            &chunks,
            min_cx,
            max_cx,
            min_cz,
            max_cz,
        ))
    }

    /// Decompresses a zstd `HLOD` section payload and returns interleaved LOD mesh buffers.
    pub fn mesh_lod_zst_buffers(&self, zst_bytes: &[u8]) -> Result<MeshBuffers, Wasm3dError> {
        let raw = decompress_zstd(zst_bytes)?;
        let section = decode_lod_payload(&raw)?;
        Ok(mesh_lod_section(&section))
    }

    /// Decompresses and inserts an `HLOD` section into the bounded LRU cache (`384` entries max).
    pub fn put_lod_zst_bytes(&mut self, zst_bytes: &[u8]) -> Result<(), Wasm3dError> {
        let raw = decompress_zstd(zst_bytes)?;
        let section = decode_lod_payload(&raw)?;
        let key = (section.level, section.sx, section.sz);
        if self.lod_cache.contains_key(&key) {
            if let Some(pos) = self.lod_lru.iter().position(|&k| k == key) {
                self.lod_lru.remove(pos);
            }
        } else {
            while self.lod_cache.len() >= LOD_CACHE_CAP {
                let Some(oldest) = self.lod_lru.pop_front() else {
                    break;
                };
                self.lod_cache.remove(&oldest);
            }
        }
        self.lod_lru.push_back(key);
        self.lod_cache.insert(key, section);
        Ok(())
    }

    /// Meshes a cached `HLOD` section using its cached cardinal neighbors.
    pub fn mesh_cached_lod_buffers(
        &self,
        level: u8,
        sx: i32,
        sz: i32,
    ) -> Result<MeshBuffers, Wasm3dError> {
        let Some(section) = self.lod_cache.get(&(level, sx, sz)) else {
            return Err(Wasm3dError::LodNotCached { level, sx, sz });
        };
        let neighbors = LodNeighbors {
            neg_x: sx
                .checked_sub(1)
                .and_then(|x| self.lod_cache.get(&(level, x, sz))),
            pos_x: sx
                .checked_add(1)
                .and_then(|x| self.lod_cache.get(&(level, x, sz))),
            neg_z: sz
                .checked_sub(1)
                .and_then(|z| self.lod_cache.get(&(level, sx, z))),
            pos_z: sz
                .checked_add(1)
                .and_then(|z| self.lod_cache.get(&(level, sx, z))),
        };
        Ok(mesh_lod_section_with_neighbors(section, neighbors))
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

    pub fn put_lod_zst(&mut self, zst_bytes: &[u8]) -> Result<(), JsValue> {
        self.put_lod_zst_bytes(zst_bytes)
            .map_err(|err| JsValue::from_str(&err.to_string()))
    }

    pub fn mesh_cached_lod(
        &self,
        level: u8,
        sx: i32,
        sz: i32,
    ) -> Result<ChunkMesh, JsValue> {
        let buffers = self
            .mesh_cached_lod_buffers(level, sx, sz)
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

        let mut engine = MeshEngine::from_models_bin(&models.encode().unwrap()).unwrap();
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

        // Cross-section neighbor culling leaves 5 faces (30 indices) on sec0.
        let cached_mesh = engine.mesh_cached_lod_buffers(0, 0, 0).unwrap();
        assert_eq!(cached_mesh.indices.len(), 30);

        // Fill remaining capacity up to LOD_CACHE_CAP entries, refresh (0, 0, 0), then insert next -> (0, 1, 0) evicted.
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
        engine
            .put_lod_zst_bytes(&wrap_zstd_raw_frame(&sec0.encode().unwrap()))
            .unwrap();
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
        assert!(engine
            .mesh_cached_lod_buffers(0, LOD_CACHE_CAP as i32, 0)
            .is_ok());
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
}
