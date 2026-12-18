import * as THREE from 'three/webgpu';
import type { MeshPayload } from '../lod/stream';

// HM2 vertex layout: pos3 (0), local_uv2 (3), atlas_rect4 (5), tint4 (9), flags1 (13).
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
  const buffer = new THREE.InterleavedBuffer(mesh.vertices, HM2_FLOATS_PER_VERTEX);
  buffer.setUsage(THREE.StaticDrawUsage);
  geo.setAttribute(
    'position',
    new THREE.InterleavedBufferAttribute(buffer, 3, HM2_ATTRIBUTE_OFFSETS.position),
  );
  geo.setAttribute('uv', new THREE.InterleavedBufferAttribute(buffer, 2, HM2_ATTRIBUTE_OFFSETS.uv));
  geo.setAttribute(
    'rect',
    new THREE.InterleavedBufferAttribute(buffer, 4, HM2_ATTRIBUTE_OFFSETS.rect),
  );
  geo.setAttribute(
    'tint',
    new THREE.InterleavedBufferAttribute(buffer, 4, HM2_ATTRIBUTE_OFFSETS.tint),
  );
  geo.setAttribute(
    'flags',
    new THREE.InterleavedBufferAttribute(buffer, 1, HM2_ATTRIBUTE_OFFSETS.flags),
  );

  const indexBuf = new THREE.BufferAttribute(mesh.indices, 1);
  geo.setIndex(indexBuf);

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
