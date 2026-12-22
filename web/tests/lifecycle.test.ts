import { describe, expect, test } from 'bun:test';
import * as THREE from 'three/webgpu';
import { SceneRenderer, type SceneOptions } from '../src/render/scene';
import type { MeshPayload } from '../src/lod/stream';
import { createMetrics, type Metrics } from '../src/render/metrics';
import type { Materials } from '../src/render/materials';

const payload = (x = 0): MeshPayload => ({
  positions: new Float32Array([x, 0, 0, x + 1, 0, 0, x, 1, 0]),
  uvs: new Uint16Array(6),
  rects: new Uint16Array(12),
  tints: new Uint8Array(12),
  flags: new Float32Array(3),
  indices: new Uint32Array([0, 1, 2]),
  bounds: new Float32Array([x, 0, 0, x + 1, 1, 0]),
  opaqueIndexCount: 3,
  cutoutIndexCount: 0,
});

function scene(
  metrics?: Metrics,
  canvas: HTMLCanvasElement = { removeEventListener() {} } as unknown as HTMLCanvasElement,
  replaceCanvas: () => HTMLCanvasElement = () => ({}) as HTMLCanvasElement,
  onRestored?: () => void,
): SceneRenderer {
  const renderer = new SceneRenderer({
    canvas,
    atlas: { close() {} } as ImageBitmap,
    atlasMeta: { atlas_width: 1, atlas_height: 1, cell_size: 1, gutter: 0, tile_size: 1, grid_cols: 1, grid_rows: 1 } as unknown as SceneOptions['atlasMeta'],
    quality: 'low',
    replaceCanvas,
    onRestored,
    metrics,
  });
  (renderer as unknown as { materials: Materials | null }).materials = {
    list: [new THREE.MeshBasicNodeMaterial()],
    update() {},
    dispose() {},
  };
  return renderer;
}

const mesh = (renderer: SceneRenderer, index = 0): THREE.Mesh => renderer.scene.children[index] as THREE.Mesh;

// No GPU is needed: r187 invokes onAfterRender only after a successful draw.
describe('scene geometry lifetime', () => {
  test('culled geometry keeps CPU attributes, drawn geometry releases only attributes and keeps bounds/index', () => {
    const metrics = createMetrics(true)!;
    const renderer = scene(metrics);
    renderer.uploadMesh('culled', payload());
    const culled = mesh(renderer);
    expect((culled.geometry.getAttribute('position') as THREE.BufferAttribute).array.length).toBe(9);

    renderer.uploadMesh('drawn', payload(2));
    const drawn = mesh(renderer, 1);
    const beforeBounds = drawn.geometry.boundingBox;
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(264);
    const afterRender = drawn.onAfterRender as unknown as (r: unknown, s: unknown, c: unknown, g: THREE.BufferGeometry) => void;
    afterRender(null, null, null, drawn.geometry);
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(168);
    afterRender(null, null, null, drawn.geometry);
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(168);

    expect((drawn.geometry.getAttribute('position') as THREE.BufferAttribute).array.length).toBe(0);
    expect(drawn.geometry.index?.array.length).toBe(3);
    expect(drawn.geometry.boundingBox).toBe(beforeBounds);
    expect((culled.geometry.getAttribute('position') as THREE.BufferAttribute).array.length).toBe(9);
    renderer.removeMesh('culled');
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(36);
    renderer.removeMesh('drawn');
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(0);
  });

  test('replacement and removal dispose object/geometry but never shared material', () => {
    const metrics = createMetrics(true)!;
    const renderer = scene(metrics);
    const material = ((renderer as any).materials.list[0]) as THREE.Material;
    let materialDisposed = 0;
    material.addEventListener('dispose', () => materialDisposed++);
    renderer.uploadMesh('same', payload());
    const old = mesh(renderer);
    let objectDisposed = 0;
    let geometryDisposed = 0;
    old.addEventListener('dispose', () => objectDisposed++);
    old.geometry.addEventListener('dispose', () => geometryDisposed++);
    const afterRender = old.onAfterRender as unknown as (r: unknown, s: unknown, c: unknown, g: THREE.BufferGeometry) => void;
    afterRender(null, null, null, old.geometry);
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(36);
    afterRender(null, null, null, old.geometry);
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(36);

    renderer.uploadMesh('same', payload(4));
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(132);
    expect(objectDisposed).toBe(1);
    expect(geometryDisposed).toBe(1);
    expect(materialDisposed).toBe(0);
    renderer.removeMesh('same');
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(0);
    expect(renderer.scene.children).toHaveLength(0);
  });

  test('context loss recreates renderer after clearing installed meshes', async () => {
    const metrics = createMetrics(true)!;
    const listeners = new Map<HTMLCanvasElement, (event: Event) => void>();
    const makeCanvas = (): HTMLCanvasElement => {
      const canvas = {
        addEventListener: (_type: string, listener: EventListenerOrEventListenerObject): void => {
          listeners.set(canvas as unknown as HTMLCanvasElement, listener as (event: Event) => void);
        },
        removeEventListener: (): void => {
          listeners.delete(canvas as unknown as HTMLCanvasElement);
        },
        clientWidth: 1,
        clientHeight: 1,
      };
      return canvas as unknown as HTMLCanvasElement;
    };
    const originalCanvas = makeCanvas();
    const { promise: restored, resolve: finishRestore } = Promise.withResolvers<void>();
    const renderer = scene(metrics, originalCanvas, makeCanvas, finishRestore);
    const testRenderer = renderer as unknown as {
      canvas: HTMLCanvasElement;
      contextLost: (event: Event) => void;
      initRenderer: (forceWebGL: boolean) => Promise<void>;
    };
    testRenderer.initRenderer = async () => {
      listeners.set(testRenderer.canvas, testRenderer.contextLost);
    };
    await testRenderer.initRenderer(false);

    renderer.uploadMesh('lost', payload());
    const old = mesh(renderer);
    (old.onAfterRender as unknown as (r: unknown, s: unknown, c: unknown, g: THREE.BufferGeometry) => void)(null, null, null, old.geometry);
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(36);

    let prevented = false;
    listeners.get(originalCanvas)!({ preventDefault() { prevented = true; } } as Event);
    await restored;

    expect(prevented).toBe(true);
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(0);
    expect(renderer.scene.children).toHaveLength(0);
  });

  test('clearing after a simulated loss does not reuse zeroed buffers', () => {
    const metrics = createMetrics(true)!;
    const renderer = scene(metrics);
    renderer.uploadMesh('lost', payload());
    const old = mesh(renderer);
    (old.onAfterRender as unknown as (r: unknown, s: unknown, c: unknown, g: THREE.BufferGeometry) => void)(null, null, null, old.geometry);
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(36);
    renderer.clearMeshes();
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(0);
    renderer.clearMeshes();
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(0);
    renderer.uploadMesh('restored', payload(8));
    const restored = mesh(renderer);
    expect((restored.geometry.getAttribute('position') as THREE.BufferAttribute).array.length).toBe(9);
    expect(restored.geometry.boundingBox?.min.x).toBe(8);
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(132);
    renderer.dispose();
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(0);
    renderer.dispose();
    expect(metrics.snapshot()['cpu.bytes']?.last).toBe(0);
  });
});
