import * as THREE from 'three/webgpu';
import type { AtlasMeta, ControlMode, QualityPreset } from '../types';
import { computeCameraPose, intersectRayAabb, qualityDprCap } from '../lod/plan';
import type { LightingResult } from '../lod/plan';
import type { MeshPayload } from '../lod/stream';
import { createMeshGeometry, releaseGeometryCpu } from './geometry';
import { createMaterials, type Materials } from './materials';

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
  onError?: (msg: string) => void;
}

const FAR_BASE = 2400;

export class SceneRenderer {
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGPURenderer | null = null;
  private materials: Materials | null = null;
  private canvas: HTMLCanvasElement;
  private meshes = new Map<string, { object: THREE.Mesh; bounds: Float32Array }>();
  private pendingCpuRelease = new Set<THREE.BufferGeometry>();
  private quality: QualityPreset;
  private width = 0;
  private height = 0;
  private cssWidth = 0;
  private cssHeight = 0;
  private dpr = 0;
  private forceWebGL = false;
  private disposed = false;
  private recreating = false;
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
    });
    renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    renderer.onDeviceLost = () => {
      if (!this.disposed) void this.recreateRenderer(true);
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
    const prev = this.meshes.get(key);
    if (prev) {
      this.scene.remove(prev.object);
      prev.object.geometry.dispose();
    }
    const geometry = createMeshGeometry(mesh);
    const object = new THREE.Mesh(geometry, this.materials.list);
    object.frustumCulled = true;
    this.scene.add(object);
    this.meshes.set(key, { object, bounds: new Float32Array(mesh.bounds) });
    this.pendingCpuRelease.add(geometry);
  }

  removeMesh(key: string): void {
    const prev = this.meshes.get(key);
    if (!prev) return;
    this.scene.remove(prev.object);
    prev.object.geometry.dispose();
    this.meshes.delete(key);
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
    renderer.render(this.scene, this.camera);
    if (this.pendingCpuRelease.size > 0) {
      for (const geo of this.pendingCpuRelease) releaseGeometryCpu(geo);
      this.pendingCpuRelease.clear();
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
