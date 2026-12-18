import * as THREE from 'three/webgpu';
import type { MeshPayload } from '../lod/stream';

// HM2 vertex layout: pos3 (0), local_uv2 (3), atlas_rect4 (5), tint4 (9), flags1 (13).
// Stored on the GPU with compact attribute types:
//   position f32x3 (12B), uv unorm16x2 (4B, /16 scale), rect unorm16x4 (8B),
//   tint unorm8x4 (4B), flags f32 (4B) = 32B/vertex (vs 56B raw f32 HM2).
export const HM2_FLOATS_PER_VERTEX = 14;
export const HM2_UV_SCALE = 16;
export const HM2_ATTRIBUTE_OFFSETS = {
  position: 0,
  uv: 3,
  rect: 5,
  tint: 9,
  flags: 13,
} as const;

const clamp01 = (v: number): number => (v < 0 ? 0 : v > 1 ? 1 : v);

export function createMeshGeometry(mesh: MeshPayload): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  const src = mesh.vertices;
  const stride = HM2_FLOATS_PER_VERTEX;
  const vcount = Math.floor(src.length / stride);
  const positions = new Float32Array(vcount * 3);
  const uvs = new Uint16Array(vcount * 2);
  const rects = new Uint16Array(vcount * 4);
  const tints = new Uint8Array(vcount * 4);
  const flags = new Float32Array(vcount);
  for (let v = 0; v < vcount; v++) {
    const s = v * stride;
    const p = v * 3;
    positions[p] = src[s]!;
    positions[p + 1] = src[s + 1]!;
    positions[p + 2] = src[s + 2]!;
    const u = v * 2;
    uvs[u] = Math.round(clamp01(src[s + 3]! / HM2_UV_SCALE) * 65535);
    uvs[u + 1] = Math.round(clamp01(src[s + 4]! / HM2_UV_SCALE) * 65535);
    const r = v * 4;
    rects[r] = Math.round(clamp01(src[s + 5]!) * 65535);
    rects[r + 1] = Math.round(clamp01(src[s + 6]!) * 65535);
    rects[r + 2] = Math.round(clamp01(src[s + 7]!) * 65535);
    rects[r + 3] = Math.round(clamp01(src[s + 8]!) * 65535);
    tints[r] = Math.round(clamp01(src[s + 9]!) * 255);
    tints[r + 1] = Math.round(clamp01(src[s + 10]!) * 255);
    tints[r + 2] = Math.round(clamp01(src[s + 11]!) * 255);
    tints[r + 3] = Math.round(clamp01(src[s + 12]!) * 255);
    flags[v] = src[s + 13]!;
  }
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2, true));
  geo.setAttribute('rect', new THREE.BufferAttribute(rects, 4, true));
  geo.setAttribute('tint', new THREE.BufferAttribute(tints, 4, true));
  geo.setAttribute('flags', new THREE.BufferAttribute(flags, 1));
  geo.setIndex(new THREE.BufferAttribute(mesh.indices, 1));

  const total = mesh.indices.length;
  let opaque = Number.isFinite(mesh.opaqueIndexCount) ? Math.trunc(mesh.opaqueIndexCount) : total;
  opaque = Math.min(total, Math.max(0, opaque));
  let cutout = Number.isFinite(mesh.cutoutIndexCount) ? Math.trunc(mesh.cutoutIndexCount) : 0;
  cutout = Math.min(total - opaque, Math.max(0, cutout));
  const translucent = total - opaque - cutout;

  let start = 0;
  const groups: Array<[number, number]> = [
    [opaque, 0],
    [cutout, 1],
    [translucent, 2],
  ];
  for (const [count, materialIndex] of groups) {
    if (count > 0) geo.addGroup(start, count, materialIndex);
    start += count;
  }

  if (mesh.bounds.length >= 6) {
    const minX = mesh.bounds[0]!;
    const minY = mesh.bounds[1]!;
    const minZ = mesh.bounds[2]!;
    const maxX = mesh.bounds[3]!;
    const maxY = mesh.bounds[4]!;
    const maxZ = mesh.bounds[5]!;
    if (Number.isFinite(minX) && maxX >= minX && maxY >= minY && maxZ >= minZ) {
      const box = new THREE.Box3(
        new THREE.Vector3(minX, minY, minZ),
        new THREE.Vector3(maxX, maxY, maxZ),
      );
      geo.boundingBox = box;
      const sphere = new THREE.Sphere();
      box.getBoundingSphere(sphere);
      geo.boundingSphere = sphere;
    }
  }

  return geo;
}

/** Drops CPU-side copies of vertex attributes after the first GPU render (index stays for draw ranges). */
export function releaseGeometryCpu(geo: THREE.BufferGeometry): void {
  for (const name of ['position', 'uv', 'rect', 'tint', 'flags']) {
    const attr = geo.getAttribute(name) as THREE.BufferAttribute | undefined;
    if (!attr || attr.array.length === 0) continue;
    const Ctor = attr.array.constructor as new (len: number) => ArrayLike<number>;
    attr.array = new Ctor(0) as THREE.BufferAttribute['array'];
  }
}
