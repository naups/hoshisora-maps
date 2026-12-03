pub mod decode;
pub mod lod_mesher;
pub mod mesher;
pub mod shaders;

use decode::{Wasm3dError, decode_chunk_payload, decode_lod_payload, decompress_zstd};
use hoshisora_protocol::AtlasModelsBin;
use lod_mesher::mesh_lod_section;
use mesher::{MeshBuffers, mesh_chunks};
use wasm_bindgen::prelude::*;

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
}

#[wasm_bindgen]
pub struct MeshEngine {
    models: AtlasModelsBin,
}

impl MeshEngine {
    /// Decodes `models.bin` in pure Rust without touching JS error types.
    pub fn from_models_bin(models_bin: &[u8]) -> Result<Self, Wasm3dError> {
        let models = AtlasModelsBin::decode(models_bin)?;
        Ok(Self { models })
    }

    /// Decompresses a zstd `H3D1`/`H3DB` chunk payload and returns interleaved mesh buffers.
    pub fn mesh_chunk_zst_buffers(&self, zst_bytes: &[u8]) -> Result<MeshBuffers, Wasm3dError> {
        let raw = decompress_zstd(zst_bytes)?;
        let chunks = decode_chunk_payload(&raw)?;
        Ok(mesh_chunks(&self.models, &chunks))
    }

    /// Decompresses a zstd `HLOD` section payload and returns interleaved LOD mesh buffers.
    pub fn mesh_lod_zst_buffers(
        &self,
        zst_bytes: &[u8],
        clip_min_x: i32,
        clip_max_x: i32,
        clip_min_z: i32,
        clip_max_z: i32,
    ) -> Result<MeshBuffers, Wasm3dError> {
        let raw = decompress_zstd(zst_bytes)?;
        let section = decode_lod_payload(&raw)?;
        Ok(mesh_lod_section(
            &section, clip_min_x, clip_max_x, clip_min_z, clip_max_z,
        ))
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

    pub fn mesh_lod_zst(
        &self,
        zst_bytes: &[u8],
        clip_min_x: i32,
        clip_max_x: i32,
        clip_min_z: i32,
        clip_max_z: i32,
    ) -> Result<ChunkMesh, JsValue> {
        let buffers = self
            .mesh_lod_zst_buffers(zst_bytes, clip_min_x, clip_max_x, clip_min_z, clip_max_z)
            .map_err(|err| JsValue::from_str(&err.to_string()))?;
        Ok(ChunkMesh { buffers })
    }
}

#[wasm_bindgen]
pub fn wgsl_shader() -> String {
    shaders::WGSL_SHADER.to_owned()
}

#[wasm_bindgen]
pub fn glsl_vertex_shader() -> String {
    shaders::GLSL_VERTEX_SHADER.to_owned()
}

#[wasm_bindgen]
pub fn glsl_fragment_shader() -> String {
    shaders::GLSL_FRAGMENT_SHADER.to_owned()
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
    fn shader_strings_match_bridge3d_contract() {
        let wgsl = wgsl_shader();
        assert!(wgsl.contains("struct Uniforms"));
        assert!(wgsl.contains("viewProj: mat4x4<f32>"));
        assert!(wgsl.contains("sun: vec4<f32>"));
        assert!(wgsl.contains("fogColor: vec4<f32>"));
        assert!(wgsl.contains("camPos: vec4<f32>"));
        assert!(wgsl.contains("@group(0) @binding(0)"));
        assert!(wgsl.contains("@binding(1)"));
        assert!(wgsl.contains("sampler"));
        assert!(wgsl.contains("@binding(2)"));
        assert!(wgsl.contains("texture_2d<f32>"));
        assert!(wgsl.contains("fn vs_main"));
        assert!(wgsl.contains("fn fs_main"));
        assert!(wgsl.contains("fn fs_translucent"));
        assert!(wgsl.contains("@location(0)"));
        assert!(wgsl.contains("@location(1)"));
        assert!(wgsl.contains("@location(2)"));
        assert!(wgsl.contains("@location(3)"));
        assert!(wgsl.contains("world_pos: vec3<f32>"));
        assert!(wgsl.contains("vec3<f32>"));
        assert!(wgsl.contains("vec2<f32>"));
        assert!(wgsl.contains("vec4<f32>"));
        assert!(wgsl.contains("fract("));
        assert!(wgsl.contains("textureDimensions("));
        assert!(wgsl.contains("u.sun.z"));
        assert!(wgsl.contains("tile_rect.z <= 0.0"));
        assert!(wgsl.contains("0.015"));
        assert!(wgsl.contains("14.0"));

        let vert = glsl_vertex_shader();
        assert!(vert.contains("#version 300 es"));
        assert!(vert.contains("location=0"));
        assert!(vert.contains("a_pos"));
        assert!(vert.contains("location=1"));
        assert!(vert.contains("a_local_uv"));
        assert!(vert.contains("location=2"));
        assert!(vert.contains("a_tile_rect"));
        assert!(vert.contains("location=3"));
        assert!(vert.contains("a_tint"));
        assert!(vert.contains("uniform mat4 u_viewProj"));
        assert!(vert.contains("v_world_pos"));

        let frag = glsl_fragment_shader();
        assert!(frag.contains("#version 300 es"));
        assert!(frag.contains("uniform sampler2D u_atlas"));
        assert!(frag.contains("uniform vec4 u_sun"));
        assert!(frag.contains("uniform vec4 u_fogColor"));
        assert!(frag.contains("uniform vec4 u_camPos"));
        assert!(frag.contains("uniform float u_translucent"));
        assert!(frag.contains("out vec4 fragColor"));
        assert!(frag.contains("in vec3 v_world_pos"));
        assert!(frag.contains("fract("));
        assert!(frag.contains("textureSize("));
        assert!(frag.contains("u_sun.z"));
        assert!(frag.contains("v_tile_rect.z <= 0.0"));
        assert!(frag.contains("0.015"));
        assert!(frag.contains("14.0"));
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
        let mesh = engine.mesh_lod_zst_buffers(&zst, 0, 0, 0, 0).unwrap();
        assert_eq!(mesh.vertices.len(), 24 * mesher::FLOATS_PER_VERTEX);
        assert_eq!(mesh.indices.len(), 36);
        assert_eq!(mesh.opaque_index_count, 36);
        assert_eq!(mesh.cutout_index_count, 0);
        assert_eq!(&mesh.vertices[5..9], &[0.0, 0.0, 0.0, 0.0]);
    }
}
