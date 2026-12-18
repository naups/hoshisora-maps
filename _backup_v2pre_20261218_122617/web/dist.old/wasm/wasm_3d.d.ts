/* tslint:disable */
/* eslint-disable */

export class ChunkMesh {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    readonly bounds: Float32Array;
    readonly cutout_index_count: number;
    readonly indices: Uint32Array;
    readonly opaque_index_count: number;
    readonly vertices: Float32Array;
}

export class MeshEngine {
    free(): void;
    [Symbol.dispose](): void;
    clear_lod_cache(): void;
    mesh_cached_lod(level: number, sx: number, sz: number, clip_min_x: number, clip_max_x: number, clip_min_z: number, clip_max_z: number, quad_mask: number): ChunkMesh;
    mesh_chunk_tile_zst(zst_bytes: Uint8Array | number[], min_cx: number, max_cx: number, min_cz: number, max_cz: number): ChunkMesh;
    mesh_chunk_zst(zst_bytes: Uint8Array | number[]): ChunkMesh;
    mesh_lod_zst(zst_bytes: Uint8Array | number[], clip_min_x: number, clip_max_x: number, clip_min_z: number, clip_max_z: number): ChunkMesh;
    constructor(models_bin: Uint8Array | number[]);
    put_lod_zst(zst_bytes: Uint8Array | number[]): void;
}

export function glsl_fragment_shader(): string;

export function glsl_vertex_shader(): string;

export function wgsl_shader(): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_chunkmesh_free: (a: number, b: number) => void;
    readonly __wbg_meshengine_free: (a: number, b: number) => void;
    readonly chunkmesh_bounds: (a: number) => any;
    readonly chunkmesh_cutout_index_count: (a: number) => number;
    readonly chunkmesh_indices: (a: number) => any;
    readonly chunkmesh_opaque_index_count: (a: number) => number;
    readonly chunkmesh_vertices: (a: number) => any;
    readonly glsl_fragment_shader: (a: number) => void;
    readonly glsl_vertex_shader: (a: number) => void;
    readonly meshengine_clear_lod_cache: (a: number) => void;
    readonly meshengine_mesh_cached_lod: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => void;
    readonly meshengine_mesh_chunk_tile_zst: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => void;
    readonly meshengine_mesh_chunk_zst: (a: number, b: number, c: number, d: number) => void;
    readonly meshengine_mesh_lod_zst: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => void;
    readonly meshengine_new: (a: number, b: number, c: number) => void;
    readonly meshengine_put_lod_zst: (a: number, b: number, c: number, d: number) => void;
    readonly wgsl_shader: (a: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_add_to_stack_pointer: (a: number) => number;
    readonly __wbindgen_export: (a: number, b: number, c: number) => void;
    readonly __wbindgen_export2: (a: number) => void;
    readonly __wbindgen_export3: (a: number, b: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
