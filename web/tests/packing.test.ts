import { describe, expect, test } from 'bun:test';
import { createMeshGeometry } from '../src/render/geometry';
import { extractMeshBuffers, meshTransferList } from '../src/render/packing';

test('packs every attribute once and transfers every packed buffer', () => {
  const raw = new Float32Array([
    1, 2, 3, 8, 4, 0.25, 0.5, 0.75, 1, 1, 0.5, 0, 0.25, 7,
    -1, -2, -3, 0, 16, 0, 1, 0.5, 0.25, 0, 1, 0.5, 1, -2,
  ]);
  const mesh = extractMeshBuffers({
    vertices: raw,
    indices: new Uint32Array([0, 1, 0]),
    bounds: new Float32Array([-1, -2, -3, 1, 2, 3]),
    opaque_index_count: 1,
    cutout_index_count: 1,
  });

  expect([...mesh.positions]).toEqual([1, 2, 3, -1, -2, -3]);
  expect([...mesh.uvs]).toEqual([32768, 16384, 0, 65535]);
  expect([...mesh.rects]).toEqual([16384, 32768, 49151, 65535, 0, 65535, 32768, 16384]);
  expect([...mesh.tints]).toEqual([255, 128, 0, 64, 0, 255, 128, 255]);
  expect([...mesh.flags]).toEqual([7, -2]);
  expect([...mesh.indices]).toEqual([0, 1, 0]);
  expect([...mesh.bounds]).toEqual([-1, -2, -3, 1, 2, 3]);
  const transfer = meshTransferList(mesh);
  expect(transfer).toHaveLength(7);
  structuredClone(mesh, { transfer });
  expect(transfer.every((buffer) => buffer.byteLength === 0)).toBe(true);
});

test('geometry binds packed arrays directly and preserves mixed material groups', () => {
  const mesh = {
    positions: new Float32Array(6),
    uvs: new Uint16Array(4),
    rects: new Uint16Array(8),
    tints: new Uint8Array(8),
    flags: new Float32Array(2),
    indices: new Uint32Array([0, 1, 0, 0, 1, 0, 0, 1, 0]),
    bounds: new Float32Array([0, 0, 0, 1, 1, 1]),
    opaqueIndexCount: 3,
    cutoutIndexCount: 3,
  };
  const geometry = createMeshGeometry(mesh);
  expect(geometry.getAttribute('position').array).toBe(mesh.positions);
  expect(geometry.getAttribute('uv').array).toBe(mesh.uvs);
  expect(geometry.groups).toEqual([
    { start: 0, count: 3, materialIndex: 0 },
    { start: 3, count: 3, materialIndex: 1 },
    { start: 6, count: 3, materialIndex: 2 },
  ]);
  geometry.dispose();
});

test('frees wasm mesh even when an owned getter throws', () => {
  let freed = 0;
  expect(() => extractMeshBuffers({
    get vertices(): Float32Array { throw new Error('getter failed'); },
    indices: new Uint32Array(),
    bounds: new Float32Array(),
    free: () => freed++,
  })).toThrow('getter failed');
  expect(freed).toBe(1);
});

describe('empty payloads', () => {
  test('can be represented without dropping typed attributes', () => {
    const mesh = extractMeshBuffers({
      vertices: new Float32Array(),
      indices: new Uint32Array(),
      bounds: new Float32Array(),
    });
    expect(meshTransferList(mesh).length).toBeGreaterThan(0);
    expect(mesh.positions.length + mesh.uvs.length + mesh.rects.length + mesh.tints.length + mesh.flags.length).toBe(0);
  });
});
