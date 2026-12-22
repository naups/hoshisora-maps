import * as THREE from 'three/webgpu';
import type { AtlasMeta, ControlMode, QualityPreset } from '../types';
import { computeCameraPose, intersectRayAabb, qualityDprCap } from '../lod/plan';
import type { LightingResult } from '../lod/plan';
import type { MeshPayload } from '../lod/stream';
import { createMeshGeometry, releaseGeometryCpu } from './geometry';
import { createMaterials, type Materials } from './materials';
import type { Metrics } from './metrics';

export interface CameraSnapshot {
  x: number;
  y: number;
  z: number;
  yaw: number;
  pitch: number;
  dist: number;
  controlMode: ControlMode;
}

export interface SceneOptions {
  canvas: HTMLCanvasElement;
  atlas: ImageBitmap;
  atlasMeta: AtlasMeta;
  quality: QualityPreset;
  replaceCanvas: () => HTMLCanvasElement;
  onRendererKind?: (kind: string) => void;
  onRestored?: () => void;
  onError?: (msg: string) => void;
  metrics?: Metrics;
}

const FAR_BASE = 2400;
const geometryBytes = (geo: THREE.BufferGeometry): number =>
  Object.values(geo.attributes).reduce((bytes, attr) => bytes + attr.array.byteLength, geo.index?.array.byteLength ?? 0);

export class SceneRenderer {
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGPURenderer | null = null;
  private materials: Materials | null = null;
  private canvas: HTMLCanvasElement;
  private meshes = new Map<
    string,
    { object: THREE.Mesh; bounds: Float32Array; vertices: number; indices: number; bytes: number }
  >();
  private pendingCpuRelease = new Set<THREE.BufferGeometry>();
  private quality: QualityPreset;
  private width = 0;
  private height = 0;
  private cssWidth = 0;
  private cssHeight = 0;
  private dpr = 0;
  private forceWebGL = false;
  get zeroToOne(): boolean {
    return this.renderer?.coordinateSystem === THREE.WebGPUCoordinateSystem;
  }

  private retireMesh(object: THREE.Mesh, geometry: THREE.BufferGeometry): void {
    this.pendingCpuRelease.delete(geometry);
    this.scene.remove(object);
    object.onAfterRender = () => {};
    object.dispose();
    geometry.dispose();
  }

  private disposed = false;
  private recreating = false;
  private pendingUploadBytes = 0;
  private pendingUploadMeshes = 0;
  private vertexCount = 0;
  private indexCount = 0;
  private cpuBytes = 0;
  private timestampPending: Promise<void> | null = null;
  private vpTmp = new THREE.Matrix4();

  private readonly raycaster = new THREE.Raycaster();
  private readonly contextLost = (ev: Event) => {
    ev.preventDefault();
    if (!this.disposed) void this.recreateRenderer(this.forceWebGL);
  };

  constructor(private opts: SceneOptions) {
    this.canvas = opts.canvas;
    this.quality = opts.quality;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0.38, 0.62, 0.92);
    this.camera = new THREE.PerspectiveCamera(70, 1, 0.1, FAR_BASE);
  }

  async init(): Promise<void> {
    await this.initRenderer(false);
    if (this.disposed) return;
    const renderer = this.renderer;
    if (!renderer) throw new Error('Renderer initialization failed');
    this.materials = createMaterials(this.opts.atlas, this.opts.atlasMeta, renderer.getMaxAnisotropy());
  }

  private async initRenderer(forceWebGL: boolean): Promise<void> {
    const prevCanvas = this.canvas;
    prevCanvas.removeEventListener('webglcontextlost', this.contextLost);
    const renderer = new THREE.WebGPURenderer({
      canvas: this.canvas,
      antialias: this.quality !== 'low',
      forceWebGL,
      trackTimestamp: Boolean(this.opts.metrics),
    });
    renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    renderer.onDeviceLost = () => {
      if (!this.disposed && this.renderer === renderer) void this.recreateRenderer(true);
    };
    await renderer.init();
    if (this.disposed) {
      void renderer.dispose();
      return;
    }
    this.renderer = renderer;
    this.canvas.addEventListener('webglcontextlost', this.contextLost);
    const backend = renderer.backend as { isWebGPUBackend?: boolean };
    this.opts.onRendererKind?.(backend.isWebGPUBackend ? 'webgpu' : 'webgl2');
    this.resize();
  }

  private async recreateRenderer(forceWebGL: boolean): Promise<void> {
    if (this.disposed || this.recreating) return;
    this.recreating = true;
    try {
      this.canvas.removeEventListener('webglcontextlost', this.contextLost);
      this.clearMeshes();
      this.width = 0;
      this.height = 0;
      this.cssWidth = 0;
      this.cssHeight = 0;
      this.dpr = 0;
      const prev = this.renderer;
      this.renderer = null;
      if (prev) {
        try {
          await prev.dispose();
        } catch {
          // Old context may already be lost.
        }
      }
      this.canvas = this.opts.replaceCanvas();
      this.forceWebGL = forceWebGL;
      await this.initRenderer(forceWebGL);
      this.opts.onRestored?.();
    } catch (err) {
      this.opts.onError?.(err instanceof Error ? err.message : 'Renderer recreate failed');
    } finally {
      this.recreating = false;
    }
  }

  resize(): boolean {
    if (!this.renderer) return false;
    const cssW = Math.max(1, this.canvas.clientWidth);
    const cssH = Math.max(1, this.canvas.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, qualityDprCap(this.quality));
    const w = Math.max(1, Math.round(cssW * dpr));
    const h = Math.max(1, Math.round(cssH * dpr));
    if (w === this.width && h === this.height && dpr === this.dpr) return false;
    this.width = w;
    this.height = h;
    this.cssWidth = cssW;
    this.cssHeight = cssH;
    this.dpr = dpr;
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(cssW, cssH, false);
    this.camera.aspect = cssW / cssH;
    this.camera.updateProjectionMatrix();
    return true;
  }

  setQuality(quality: QualityPreset): boolean {
    this.quality = quality;
    return this.resize();
  }

  uploadMesh(key: string, mesh: MeshPayload): void {
    if (mesh.indices.length === 0) {
      this.removeMesh(key);
      return;
    }
    if (!this.materials) return;
    const prepStart = this.opts.metrics ? performance.now() : 0;
    const prev = this.meshes.get(key);
    if (prev) {
      this.vertexCount -= prev.vertices;
      this.indexCount -= prev.indices;
      this.cpuBytes -= prev.bytes;
      this.retireMesh(prev.object, prev.object.geometry);
    }
    const geometry = createMeshGeometry(mesh);
    const object = new THREE.Mesh(geometry, this.materials.list);
    const entry = {
      object,
      bounds: new Float32Array(mesh.bounds),
      vertices: Math.floor(mesh.positions.length / 3),
      indices: mesh.indices.length,
      bytes: mesh.positions.byteLength + mesh.uvs.byteLength + mesh.rects.byteLength + mesh.tints.byteLength + mesh.flags.byteLength + mesh.indices.byteLength + mesh.bounds.byteLength,
    };
    object.onAfterRender = (_renderer, _scene, _camera, drawnGeometry) => {
      if (drawnGeometry !== geometry || !this.pendingCpuRelease.delete(geometry)) return;
      const releasedBytes = geometryBytes(geometry) - (geometry.index?.array.byteLength ?? 0);
      this.cpuBytes -= releasedBytes;
      entry.bytes -= releasedBytes;
      releaseGeometryCpu(geometry);
      this.opts.metrics?.record('cpu.bytes', this.cpuBytes);
    };
    object.frustumCulled = true;
    this.scene.add(object);
    this.meshes.set(key, entry);
    this.pendingCpuRelease.add(geometry);
    this.pendingUploadBytes += geometryBytes(geometry);
    this.pendingUploadMeshes++;
    this.vertexCount += entry.vertices;
    this.indexCount += entry.indices;
    this.cpuBytes += entry.bytes;
    this.opts.metrics?.record('cpu.bytes', this.cpuBytes);
    this.opts.metrics?.record('geometry.prep.ms', performance.now() - prepStart);
    this.opts.metrics?.record('mesh.vertices', Math.floor(mesh.positions.length / 3));
    this.opts.metrics?.record('mesh.indices', mesh.indices.length);
    this.opts.metrics?.record('mesh.bytes.cpu', entry.bytes);
  }

  removeMesh(key: string): void {
    const prev = this.meshes.get(key);
    if (!prev) return;
    this.scene.remove(prev.object);
    this.vertexCount -= prev.vertices;
    this.indexCount -= prev.indices;
    this.cpuBytes -= prev.bytes;
    this.retireMesh(prev.object, prev.object.geometry);
    this.meshes.delete(key);
    this.opts.metrics?.record('cpu.bytes', this.cpuBytes);
  }

  clearMeshes(): void {
    for (const key of [...this.meshes.keys()]) this.removeMesh(key);
  }

  render(
    cam: CameraSnapshot,
    lighting: LightingResult,
    fog: readonly [number, number],
    cutY: number | null,
  ): void {
    const renderer = this.renderer;
    const materials = this.materials;
    if (!renderer || !materials) return;
    const pose = computeCameraPose(
      cam.controlMode,
      cam.x,
      cam.y,
      cam.z,
      cam.yaw,
      cam.pitch,
      cam.dist,
    );
    this.camera.position.set(pose.eye[0], pose.eye[1], pose.eye[2]);
    this.camera.lookAt(pose.target[0], pose.target[1], pose.target[2]);
    const far = fog[1] > fog[0] ? Math.max(FAR_BASE, fog[1] * 1.5) : FAR_BASE;
    if (Math.abs(this.camera.far - far) > 1) {
      this.camera.far = far;
      this.camera.updateProjectionMatrix();
    }
    this.camera.updateMatrixWorld();
    this.camera.matrixWorldInverse.copy(this.camera.matrixWorld).invert();
    materials.update(lighting.sun, lighting.sky, fog, cutY);
    const bg = this.scene.background as THREE.Color;
    bg.setRGB(lighting.sky[0], lighting.sky[1], lighting.sky[2]);
    const renderStart = this.opts.metrics ? performance.now() : 0;
    renderer.render(this.scene, this.camera);
    if (this.opts.metrics) {
      this.opts.metrics.record('render.cpu.ms', performance.now() - renderStart);
      this.opts.metrics.record('upload.bytes', this.pendingUploadBytes);
      this.opts.metrics.record('upload.meshes', this.pendingUploadMeshes);
      this.opts.metrics.record('meshes', this.meshes.size);
      this.opts.metrics.record('draw.calls', renderer.info.render.drawCalls);
      this.opts.metrics.record('vertices', this.vertexCount);
      this.opts.metrics.record('indices', this.indexCount);
      this.opts.metrics.record('cpu.bytes', this.cpuBytes);
      this.opts.metrics.record('gpu.resources', renderer.info.memory.total);
      const memory = performance as Performance & { memory?: { usedJSHeapSize: number } };
      if (memory.memory) this.opts.metrics.record('js.heap.bytes', memory.memory.usedJSHeapSize);
      this.pendingUploadBytes = 0;
      this.pendingUploadMeshes = 0;
      if (!this.timestampPending) {
        this.timestampPending = renderer.resolveTimestampsAsync().then((ms) => {
          if (ms !== undefined && Number.isFinite(ms)) this.opts.metrics?.record('gpu.render.ms', ms);
        }).catch(() => {}).finally(() => { this.timestampPending = null; });
      }
    }
  }

  writeViewProj(out: Float32Array): Float32Array {
    this.camera.updateMatrixWorld();
    this.vpTmp.multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse);
    out.set(this.vpTmp.elements);
    return out;
  }

  eye(): [number, number, number] {
    const p = this.camera.position;
    return [p.x, p.y, p.z];
  }

  pickWorldPoint(
    clientX: number,
    clientY: number,
    targetX: number,
    targetY: number,
    targetZ: number,
  ): [number, number, number] {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    const ndcX = ((clientX - rect.left) / w) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / h) * 2;
    this.camera.updateMatrixWorld();
    this.raycaster.setFromCamera(new THREE.Vector2(ndcX, ndcY), this.camera);
    const ray = this.raycaster.ray;
    const origin: [number, number, number] = [ray.origin.x, ray.origin.y, ray.origin.z];
    const dir: [number, number, number] = [ray.direction.x, ray.direction.y, ray.direction.z];

    let bestL0 = Infinity;
    let bestLod = Infinity;
    for (const [key, m] of this.meshes) {
      const hit = intersectRayAabb(origin, dir, m.bounds);
      if (hit === null || hit <= 1e-3) continue;
      if (key.startsWith('l0:')) {
        if (hit < bestL0) bestL0 = hit;
      } else if (hit < bestLod) {
        bestLod = hit;
      }
    }
    let bestT = Infinity;
    if (Number.isFinite(bestL0) && (!Number.isFinite(bestLod) || bestL0 <= bestLod + 2)) {
      bestT = bestL0;
    } else if (Number.isFinite(bestLod)) {
      bestT = bestLod;
    }
    if (Number.isFinite(bestT)) {
      return [origin[0] + dir[0] * bestT, origin[1] + dir[1] * bestT, origin[2] + dir[2] * bestT];
    }
    if (Math.abs(dir[1]) > 1e-4) {
      const planeT = (targetY - origin[1]) / dir[1];
      if (planeT > 0 && planeT < 1024) {
        return [origin[0] + dir[0] * planeT, targetY, origin[2] + dir[2] * planeT];
      }
    }
    return [targetX, targetY, targetZ];
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.canvas.removeEventListener('webglcontextlost', this.contextLost);
    this.clearMeshes();
    this.materials?.dispose();
    this.materials = null;
    const renderer = this.renderer;
    this.renderer = null;
    if (renderer) void renderer.dispose();
    this.opts.atlas.close();
  }
}
