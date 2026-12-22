export const HM2_FLOATS_PER_VERTEX = 14;
export const HM2_UV_SCALE = 16;
export const HM2_ATTRIBUTE_OFFSETS = {
  position: 0,
  uv: 3,
  rect: 5,
  tint: 9,
  flags: 13,
} as const;

export interface MeshPayload {
  positions: Float32Array;
  uvs: Uint16Array;
  rects: Uint16Array;
  tints: Uint8Array;
  flags: Float32Array;
  indices: Uint32Array;
  bounds: Float32Array;
  opaqueIndexCount: number;
  cutoutIndexCount: number;
}

export interface ChunkMeshResult {
  readonly vertices: ArrayLike<number>;
  readonly indices: ArrayLike<number>;
  readonly opaque_index_count?: number;
  readonly cutout_index_count?: number;
  readonly bounds: ArrayLike<number>;
  free?: () => void;
}

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);
// Reflect before interpolation: per-period reflection leaves integer endpoints increasing.
const reflectRepeat = (v: number): number => HM2_UV_SCALE - v;

export function extractMeshBuffers(mesh: ChunkMeshResult): MeshPayload {
  try {
    const source = mesh.vertices;
    const indices = Uint32Array.from(mesh.indices);
    const bounds = Float32Array.from(mesh.bounds);
    const opaqueIndexCount = mesh.opaque_index_count ?? indices.length;
    const cutoutIndexCount = mesh.cutout_index_count ?? 0;
    const vertexCount = Math.floor(source.length / HM2_FLOATS_PER_VERTEX);
    const positions = new Float32Array(vertexCount * 3);
    const uvs = new Uint16Array(vertexCount * 2);
    const rects = new Uint16Array(vertexCount * 4);
    const tints = new Uint8Array(vertexCount * 4);
    const flags = new Float32Array(vertexCount);

    for (let v = 0; v < vertexCount; v++) {
      const s = v * HM2_FLOATS_PER_VERTEX;
      const p = v * 3;
      positions[p] = source[s]!;
      positions[p + 1] = source[s + 1]!;
      positions[p + 2] = source[s + 2]!;
      const rawDu = source[s + 7]!;
      const rawDv = source[s + 8]!;
      const u = v * 2;
      // Normalize mirrored crops while preserving repeat-period orientation in local UVs.
      uvs[u] = Math.round(clamp01((rawDu < 0 ? reflectRepeat(source[s + 3]!) : source[s + 3]!) / HM2_UV_SCALE) * 65535);
      uvs[u + 1] = Math.round(clamp01((rawDv < 0 ? reflectRepeat(source[s + 4]!) : source[s + 4]!) / HM2_UV_SCALE) * 65535);
      const r = v * 4;
      rects[r] = Math.round(clamp01(source[s + 5]! + Math.min(0, rawDu)) * 65535);
      rects[r + 1] = Math.round(clamp01(source[s + 6]! + Math.min(0, rawDv)) * 65535);
      rects[r + 2] = Math.round(clamp01(Math.abs(rawDu)) * 65535);
      rects[r + 3] = Math.round(clamp01(Math.abs(rawDv)) * 65535);
      tints[r] = Math.round(clamp01(source[s + 9]!) * 255);
      tints[r + 1] = Math.round(clamp01(source[s + 10]!) * 255);
      tints[r + 2] = Math.round(clamp01(source[s + 11]!) * 255);
      tints[r + 3] = Math.round(clamp01(source[s + 12]!) * 255);
      flags[v] = source[s + 13]!;
    }

    return { positions, uvs, rects, tints, flags, indices, bounds, opaqueIndexCount, cutoutIndexCount };
  } finally {
    mesh.free?.();
  }
}

export function meshTransferList(mesh: MeshPayload): ArrayBuffer[] {
  return [...new Set([
    mesh.positions.buffer,
    mesh.uvs.buffer,
    mesh.rects.buffer,
    mesh.tints.buffer,
    mesh.flags.buffer,
    mesh.indices.buffer,
    mesh.bounds.buffer,
  ])] as ArrayBuffer[];
}
