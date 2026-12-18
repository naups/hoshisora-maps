import type {
  AtlasMeta,
  ControlMode,
  FullbrightMode,
  LodPreset,
  QualityPreset,
} from './types';
import { clamp3dSettingRadius, clampFlySpeed, clampLodPreset, normalizeAtlasMeta } from './types';
import {
  clamp3dRadius,
  computeFogRange,
  computeLighting,
  convertControlModeAnchor,
  l0TileSpan,
  planQuadtreeView,
  updateGridAnchor,
} from './lod/plan';
import { LodStream, type WorkerResponse } from './lod/stream';
import { SceneRenderer } from './render/scene';
import { ViewControls } from './render/controls';

export { projectWorldToScreen } from './lod/plan';

const L0_THROTTLE_MS = 60;

interface BridgeState {
  dim: string;
  x: number;
  y: number;
  z: number;
  night: boolean;
  radius?: number;
  controlMode?: ControlMode;
  fullbright?: FullbrightMode;
  lodPreset?: LodPreset;
  quality?: QualityPreset;
  flySpeed?: number;
  cutY?: number | null;
}

export async function mountBridge3D(opts: {
  canvas: HTMLCanvasElement;
  base: string;
  assetsRev?: string;
  buildVer?: string;
  atlasMeta?: AtlasMeta;
  dim: string;
  x: number;
  y: number;
  z: number;
  yaw?: number;
  pitch?: number;
  night: boolean;
  maxRadius: number;
  radius?: number;
  controlMode?: ControlMode;
  fullbright?: FullbrightMode;
  lodPreset?: LodPreset;
  maxLodLevel?: number;
  quality?: QualityPreset;
  flySpeed?: number;
  cutY?: number | null;
  isRulerActive?: () => boolean;
  onRulerClick3D?: (x: number, y: number, z: number) => void;
  onRulerUndo3D?: () => void;
  onPick3D?: (x: number, y: number, z: number) => void;
  onUserInteract?: () => void;
  onFrameCamera?: (
    viewProj: Float32Array,
    eye: readonly [number, number, number],
    width: number,
    height: number,
    yaw: number,
    zeroToOne: boolean,
  ) => void;
  onCanvasReplaced?: (next: HTMLCanvasElement) => void;
  onPositionChange: (x: number, y: number, z: number, yaw?: number, pitch?: number) => void;
  onError: (msg: string) => void;
}): Promise<{
  setState: (s: BridgeState) => void;
  setYawPitch: (yaw: number, pitch?: number) => void;
  requestRender: () => void;
  destroy: () => void;
}> {
  const revQuery = opts.assetsRev ? `?rev=${encodeURIComponent(opts.assetsRev)}` : '';
  const vQuery = opts.buildVer ? `?v=${encodeURIComponent(opts.buildVer)}` : '';
  const atlasMeta = normalizeAtlasMeta(opts.atlasMeta);

  const atlasRes = await fetch(`${opts.base}/api/v1/assets/atlas.webp${revQuery}`);
  if (!atlasRes.ok) throw new Error(`atlas.webp HTTP ${atlasRes.status}`);
  const atlas = await createImageBitmap(await atlasRes.blob());

  let activeCanvas = opts.canvas;
  let controls: ViewControls | null = null;
  let ro: ResizeObserver | null = null;
  let destroyed = false;
  let needsRender = true;
  const markDirty = () => {
    needsRender = true;
  };

  const replaceCanvas = (): HTMLCanvasElement => {
    const prev = activeCanvas;
    const next = prev.cloneNode(false) as HTMLCanvasElement;
    next.width = prev.width;
    next.height = prev.height;
    ro?.unobserve(prev);
    prev.replaceWith(next);
    activeCanvas = next;
    controls?.setCanvas(next);
    ro?.observe(next);
    opts.onCanvasReplaced?.(next);
    return next;
  };

  let worker: Worker | null = null;
  let scene: SceneRenderer | null = null;
  try {
    const workerUrl = new URL(`./worker3d.js${vQuery}`, import.meta.url);
    worker = new Worker(workerUrl, { type: 'module' });
    const readyWorker = worker;
    const workerReady = new Promise<void>((resolve, reject) => {
      readyWorker.onmessage = (ev: MessageEvent<{ type?: string; message?: string }>) => {
        if (ev.data.type === 'ready') resolve();
        else if (ev.data.type === 'error') reject(new Error(ev.data.message ?? '3D worker error'));
      };
      readyWorker.onerror = (ev) => reject(new Error(ev.message || '3D worker failed'));
      readyWorker.postMessage({
        type: 'init',
        base: opts.base,
        assetsRev: opts.assetsRev,
        buildVer: opts.buildVer,
      });
    });
    await workerReady;

    scene = new SceneRenderer({
      canvas: activeCanvas,
      atlas,
      atlasMeta,
      quality: opts.quality ?? 'balanced',
      replaceCanvas,
      onRendererKind: (kind) => {
        activeCanvas.dataset.renderer = kind;
      },
      onError: (msg) => opts.onError(msg),
    });
    await scene.init();
  } catch (err) {
    worker?.terminate();
    if (scene) scene.dispose();
    else atlas.close();
    throw err;
  }

  const activeWorker = worker;
  const renderer = scene;
  if (!activeWorker || !renderer) throw new Error('3D bridge initialization failed');

  let dim = opts.dim;
  let night = opts.night;
  let fullbright: FullbrightMode = opts.fullbright ?? 'auto';
  let cutY: number | null = opts.cutY ?? null;
  let quality: QualityPreset = opts.quality ?? 'balanced';
  const maxLodLevel =
    opts.maxLodLevel !== undefined && Number.isFinite(opts.maxLodLevel)
      ? Math.max(0, Math.trunc(opts.maxLodLevel))
      : 0;
  let lodPreset: LodPreset = clampLodPreset(opts.lodPreset ?? 'off', maxLodLevel);
  const maxAllowed = Number.isFinite(opts.maxRadius) ? Math.max(1, Math.trunc(opts.maxRadius)) : 8;
  let reqRadius = clamp3dRadius(opts.radius, maxAllowed);

  let anchorX: number | null = null;
  let anchorZ: number | null = null;
  let lastPlanKey = '';
  let areaTimer: number | null = null;

  const stream = new LodStream(activeWorker, {
    onMesh: (key, mesh) => {
      renderer.uploadMesh(key, mesh);
      markDirty();
    },
    onRemove: (key) => {
      renderer.removeMesh(key);
      markDirty();
    },
  });
  stream.setDimension(dim);
  activeWorker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
    if (!destroyed) stream.onMessage(ev.data);
  };

  const syncPlan = (): void => {
    if (destroyed || !controls) return;
    const span = l0TileSpan(reqRadius);
    const nextAx = updateGridAnchor(controls.targetX, anchorX, span);
    const nextAz = updateGridAnchor(controls.targetZ, anchorZ, span);
    const planKey = `${dim}:${nextAx}:${nextAz}:${span}:${lodPreset}:${maxLodLevel}`;
    if (planKey === lastPlanKey) return;
    lastPlanKey = planKey;
    anchorX = nextAx;
    anchorZ = nextAz;
    const cx = Math.floor(controls.targetX / 16);
    const cz = Math.floor(controls.targetZ / 16);
    stream.setPlan(planQuadtreeView(cx, cz, reqRadius, lodPreset, maxLodLevel, [nextAx, nextAz]));
    markDirty();
  };

  const requestArea = (immediate = false): void => {
    if (destroyed) return;
    if (immediate) {
      if (areaTimer !== null) {
        clearTimeout(areaTimer);
        areaTimer = null;
      }
      syncPlan();
      return;
    }
    if (areaTimer !== null) return;
    const reqEpoch = stream.currentEpoch;
    areaTimer = window.setTimeout(() => {
      areaTimer = null;
      if (!destroyed && reqEpoch === stream.currentEpoch) syncPlan();
    }, L0_THROTTLE_MS);
  };

  controls = new ViewControls({
    canvas: activeCanvas,
    controlMode: opts.controlMode ?? 'orbit',
    flySpeed: clampFlySpeed(opts.flySpeed ?? 1.0),
    x: opts.x,
    y: opts.y,
    z: opts.z,
    yaw: opts.yaw ?? 0.7,
    pitch: opts.pitch ?? 0.55,
    isRulerActive: opts.isRulerActive,
    pickWorldPoint: (clientX, clientY, x, y, z) => renderer.pickWorldPoint(clientX, clientY, x, y, z),
    onPositionChange: (x, y, z, yaw, pitch) => opts.onPositionChange(x, y, z, yaw, pitch),
    onUserInteract: opts.onUserInteract,
    onRulerClick3D: opts.onRulerClick3D,
    onRulerUndo3D: opts.onRulerUndo3D,
    onPick3D: opts.onPick3D,
    onDirty: markDirty,
    onAreaChange: () => requestArea(),
  });
  controls.attach();

  ro = new ResizeObserver(() => {
    if (renderer.resize()) markDirty();
  });
  ro.observe(activeCanvas);

  const vpBuf = new Float32Array(16);
  let prevTime = performance.now();
  let rafId = 0;
  const frame = (now: number): void => {
    if (destroyed || !controls) return;
    rafId = requestAnimationFrame(frame);
    if (renderer.resize()) markDirty();
    const dt = Math.min(0.1, (now - prevTime) / 1000);
    prevTime = now;
    controls.update(dt);
    if (!needsRender) return;
    needsRender = false;
    const lighting = computeLighting(dim, night, fullbright);
    const fog = computeFogRange(lodPreset, maxLodLevel, reqRadius);
    try {
      renderer.render(
        {
          x: controls.targetX,
          y: controls.targetY,
          z: controls.targetZ,
          yaw: controls.yaw,
          pitch: controls.pitch,
          dist: controls.dist,
          controlMode: controls.controlMode,
        },
        lighting,
        fog,
        cutY,
      );
      renderer.writeViewProj(vpBuf);
      opts.onFrameCamera?.(
        vpBuf,
        renderer.eye(),
        activeCanvas.clientWidth,
        activeCanvas.clientHeight,
        controls.yaw,
        false,
      );
    } catch (err) {
      opts.onError(err instanceof Error ? err.message : '3D render failed');
    }
  };
  requestArea(true);
  rafId = requestAnimationFrame(frame);

  return {
    setState(s) {
      if (destroyed || !controls) return;
      const nextControlMode = s.controlMode ?? controls.controlMode;
      const modeChanged = nextControlMode !== controls.controlMode;
      const nextRadius =
        s.radius !== undefined ? clamp3dSettingRadius(s.radius, maxAllowed) : reqRadius;
      const nextLod =
        s.lodPreset !== undefined ? clampLodPreset(s.lodPreset, maxLodLevel) : lodPreset;
      const dimChanged = s.dim !== dim;
      dim = s.dim;
      night = s.night;
      reqRadius = nextRadius;
      lodPreset = nextLod;
      if (s.fullbright) fullbright = s.fullbright;
      if (s.flySpeed !== undefined) controls.setFlySpeed(clampFlySpeed(s.flySpeed));
      if (s.cutY !== undefined) cutY = s.cutY;

      if (s.quality && s.quality !== quality) {
        quality = s.quality;
        renderer.setQuality(quality);
      }

      if (modeChanged) {
        const prevMode = controls.controlMode;
        controls.setMode(nextControlMode);
        const [nx, ny, nz] = convertControlModeAnchor(
          prevMode,
          nextControlMode,
          s.x,
          s.y,
          s.z,
          controls.yaw,
          controls.pitch,
          controls.dist,
        );
        controls.setTarget(nx, ny, nz);
        if (nx !== s.x || ny !== s.y || nz !== s.z) {
          opts.onPositionChange(nx, ny, nz, controls.yaw, controls.pitch);
        }
      } else {
        controls.setTarget(s.x, s.y, s.z);
      }

      if (dimChanged) {
        stream.clear(true);
        renderer.clearMeshes();
        stream.setDimension(dim);
        anchorX = null;
        anchorZ = null;
        lastPlanKey = '';
      }
      markDirty();
      requestArea(true);
    },
    setYawPitch(nextYaw, nextPitch) {
      if (destroyed || !controls) return;
      controls.setYawPitch(nextYaw, nextPitch);
      opts.onPositionChange(
        controls.targetX,
        controls.targetY,
        controls.targetZ,
        controls.yaw,
        controls.pitch,
      );
      markDirty();
    },
    requestRender: markDirty,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      if (areaTimer !== null) {
        clearTimeout(areaTimer);
        areaTimer = null;
      }
      cancelAnimationFrame(rafId);
      ro?.disconnect();
      ro = null;
      controls?.detach();
      controls = null;
      stream.clear(false);
      activeWorker.postMessage({ type: 'clear_lod' });
      activeWorker.terminate();
      renderer.dispose();
    },
  };
}
