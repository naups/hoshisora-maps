import * as THREE from 'three/webgpu';
import type { MeshPayload } from '../lod/stream';

// HM2 vertex layout: pos3 (0), local_uv2 (3), atlas_rect4 (5), tint4 (9), flags1 (13).
// Attributes are split into separate BufferAttributes: WebGPU/WebGL both handle this
// deterministically and disposal of CPU/GPU buffers is straightforward.
export const HM2_FLOATS_PER_VERTEX = 14;
export const HM2_ATTRIBUTE_OFFSETS = {
  position: 0,
  uv: 3,
  rect: 5,
  tint: 9,
  flags: 13,
} as const;

export function createMeshGeometry(mesh: MeshPayload): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  const src = mesh.vertices;
  const stride = HM2_FLOATS_PER_VERTEX;
  const vcount = Math.floor(src.length / stride);
  const positions = new Float32Array(vcount * 3);
  const uvs = new Float32Array(vcount * 2);
  const rects = new Float32Array(vcount * 4);
  const tints = new Float32Array(vcount * 4);
  const flags = new Float32Array(vcount);
  for (let v = 0; v < vcount; v++) {
    const s = v * stride;
    const p = v * 3;
    positions[p] = src[s]!;
    positions[p + 1] = src[s + 1]!;
    positions[p + 2] = src[s + 2]!;
    const u = v * 2;
    uvs[u] = src[s + 3]!;
    uvs[u + 1] = src[s + 4]!;
    const r = v * 4;
    rects[r] = src[s + 5]!;
    rects[r + 1] = src[s + 6]!;
    rects[r + 2] = src[s + 7]!;
    rects[r + 3] = src[s + 8]!;
    tints[r] = src[s + 9]!;
    tints[r + 1] = src[s + 10]!;
    tints[r + 2] = src[s + 11]!;
    tints[r + 3] = src[s + 12]!;
    flags[v] = src[s + 13]!;
  }
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setAttribute('rect', new THREE.BufferAttribute(rects, 4));
  geo.setAttribute('tint', new THREE.BufferAttribute(tints, 4));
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
