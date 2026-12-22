import { expect, test } from 'bun:test';
import { extractMeshBuffers } from '../src/render/packing';

const vertex = (localU: number, localV: number, u0: number, v0: number, du: number, dv: number, flags = 0) =>
  [0, 0, 0, localU, localV, u0, v0, du, dv, 1, 1, 1, 1, flags];

const sample = (packed: ReturnType<typeof extractMeshBuffers>, vertexIndex: number) => {
  const uv = packed.uvs.subarray(vertexIndex * 2, vertexIndex * 2 + 2);
  const rect = packed.rects.subarray(vertexIndex * 4, vertexIndex * 4 + 4);
  const localU = (uv[0]! / 65535) * 16;
  const localV = (uv[1]! / 65535) * 16;
  return [
    rect[0]! / 65535 + (localU - Math.floor(localU)) * (rect[2]! / 65535),
    rect[1]! / 65535 + (localV - Math.floor(localV)) * (rect[3]! / 65535),
  ];
};

test('mirrored axes reverse after interpolation across integer UV endpoints', () => {
  for (const span of [1, 4, 16]) {
    const mesh = extractMeshBuffers({
      vertices: new Float32Array([0, span].flatMap(t => vertex(t, t, 0.5, 0.5, -0.125, -0.25))),
      indices: new Uint32Array([0, 1]),
      bounds: new Float32Array(6),
    });
    for (const x of [0.25, span - 0.25]) {
      for (const axis of [0, 1]) {
        const t = x / span;
        const uv = ((1 - t) * mesh.uvs[axis]! + t * mesh.uvs[axis + 2]!) * 16 / 65535;
        const sampled = (mesh.rects[axis]! + (uv % 1) * mesh.rects[axis + 2]!) / 65535;
        expect(sampled).toBeCloseTo(0.5 - (x % 1) * (axis ? 0.25 : 0.125), 4);
      }
    }
  }
});

test('mirrored fractional crop packs min+extent and samples the reflected atlas direction', () => {
  const mesh = extractMeshBuffers({
    vertices: new Float32Array(vertex(0.25, 0.75, 0.5, 0.25, -0.125, 0.0625)),
    indices: new Uint32Array([0]),
    bounds: new Float32Array(6),
  });
  expect([...mesh.rects]).toEqual([24576, 16384, 8192, 4096]);
  const mirroredSample = sample(mesh, 0);
  expect(mirroredSample[0]).toBeCloseTo(0.5 - 0.25 * 0.125, 4);
  expect(mirroredSample[1]).toBeCloseTo(0.25 + 0.75 * 0.0625, 4);
});

test('positive crops, zero-LOD rectangles, and gutter-space coordinates remain unchanged', () => {
  const mesh = extractMeshBuffers({
    vertices: new Float32Array([
      ...vertex(0.5, 0.25, 0.125, 0.25, 0.25, 0.125),
      ...vertex(0, 0, 0, 0, 0, 0, 1),
    ]),
    indices: new Uint32Array([0, 1]),
    bounds: new Float32Array(6),
  });
  expect([...mesh.rects]).toEqual([8192, 16384, 16384, 8192, 0, 0, 0, 0]);
  const positiveSample = sample(mesh, 0);
  expect(positiveSample[0]).toBeCloseTo(0.125 + 0.5 * 0.25, 4);
  expect(positiveSample[1]).toBeCloseTo(0.25 + 0.25 * 0.125, 4);
  expect(sample(mesh, 1)).toEqual([0, 0]);
});
