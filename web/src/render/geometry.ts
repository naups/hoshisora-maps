import * as THREE from 'three/webgpu';
import type { MeshPayload } from './packing';

export { HM2_ATTRIBUTE_OFFSETS, HM2_FLOATS_PER_VERTEX, HM2_UV_SCALE } from './packing';

export function createMeshGeometry(mesh: MeshPayload): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(mesh.uvs, 2, true));
  geo.setAttribute('rect', new THREE.BufferAttribute(mesh.rects, 4, true));
  geo.setAttribute('tint', new THREE.BufferAttribute(mesh.tints, 4, true));
  geo.setAttribute('flags', new THREE.BufferAttribute(mesh.flags, 1));
  geo.setIndex(new THREE.BufferAttribute(mesh.indices, 1));

  const total = mesh.indices.length;
  let opaque = Number.isFinite(mesh.opaqueIndexCount) ? Math.trunc(mesh.opaqueIndexCount) : total;
  opaque = Math.min(total, Math.max(0, opaque));
  let cutout = Number.isFinite(mesh.cutoutIndexCount) ? Math.trunc(mesh.cutoutIndexCount) : 0;
  cutout = Math.min(total - opaque, Math.max(0, cutout));
  let start = 0;
  for (const [count, materialIndex] of [[opaque, 0], [cutout, 1], [total - opaque - cutout, 2]] as const) {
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
      const box = new THREE.Box3(new THREE.Vector3(minX, minY, minZ), new THREE.Vector3(maxX, maxY, maxZ));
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
