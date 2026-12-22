import type { ControlMode } from '../types';
import { computeCameraVectors } from '../lod/plan';

const MAX_ORBIT_DIST = 480;

function isPopoverOpen(id: string): boolean {
  const el = document.getElementById(id);
  if (!el) return false;
  try {
    return el.matches(':popover-open');
  } catch {
    return false;
  }
}

function isUiInputActive(target: EventTarget | null): boolean {
  for (const el of [target, document.activeElement]) {
    if (
      el instanceof HTMLInputElement ||
      el instanceof HTMLTextAreaElement ||
      el instanceof HTMLSelectElement ||
      (el instanceof HTMLElement && el.isContentEditable)
    ) {
      return true;
    }
  }
  const searchDialog = document.getElementById('search-dialog') as HTMLDialogElement | null;
  if (searchDialog?.open) return true;
  return isPopoverOpen('bookmarks-panel') || isPopoverOpen('players-panel');
}

export interface ControlsOptions {
  canvas: HTMLCanvasElement;
  controlMode: ControlMode;
  flySpeed: number;
  x: number;
  y: number;
  z: number;
  yaw: number;
  pitch: number;
  dist?: number;
  isRulerActive?: () => boolean;
  pickWorldPoint: (
    clientX: number,
    clientY: number,
    x: number,
    y: number,
    z: number,
  ) => [number, number, number];
  onPositionChange: (x: number, y: number, z: number, yaw: number, pitch: number) => void;
  onUserInteract?: () => void;
  onRulerClick3D?: (x: number, y: number, z: number) => void;
  onRulerUndo3D?: () => void;
  onPick3D?: (x: number, y: number, z: number) => void;
  onDirty: () => void;
  onAreaChange: () => void;
}

interface PointerInfo {
  startX: number;
  startY: number;
  x: number;
  y: number;
  button: number;
  moved: boolean;
}

export class ViewControls {
  targetX: number;
  targetY: number;
  targetZ: number;
  yaw: number;
  pitch: number;
  dist: number;
  controlMode: ControlMode;
  flySpeed: number;

  private canvas: HTMLCanvasElement;
  private readonly pointers = new Map<number, PointerInfo>();
  private prevPinchDist = 0;
  private prevMidX = 0;
  private prevMidY = 0;
  private lastClickAt = 0;
  private lastClickX = 0;
  private lastClickY = 0;
  private readonly keys = new Set<string>();
  private readonly padActions = new Set<string>();
  private readonly padActivePointers = new Map<number, string>();
  private touchPad: HTMLElement | null = null;
  private attached = false;

  constructor(private opts: ControlsOptions) {
    this.canvas = opts.canvas;
    this.controlMode = opts.controlMode;
    this.flySpeed = opts.flySpeed;
    this.targetX = opts.x;
    this.targetY = opts.y;
    this.targetZ = opts.z;
    this.yaw = opts.yaw;
    this.pitch = opts.pitch;
    this.dist = opts.dist ?? 42;
  }

  attach(): void {
    if (this.attached) return;
    this.attached = true;
    this.attachCanvas(this.canvas);
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', this.clearKeys);
    document.addEventListener('focusin', this.onFocusIn);
    this.touchPad = document.getElementById('touch-3d-pad');
    this.touchPad?.addEventListener('pointerdown', this.onPadDown);
    this.touchPad?.addEventListener('pointerup', this.onPadUp);
    this.touchPad?.addEventListener('pointercancel', this.onPadUp);
    this.touchPad?.addEventListener('lostpointercapture', this.onPadUp);
  }

  detach(): void {
    if (!this.attached) return;
    this.attached = false;
    this.detachCanvas(this.canvas);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('blur', this.clearKeys);
    document.removeEventListener('focusin', this.onFocusIn);
    this.touchPad?.removeEventListener('pointerdown', this.onPadDown);
    this.touchPad?.removeEventListener('pointerup', this.onPadUp);
    this.touchPad?.removeEventListener('pointercancel', this.onPadUp);
    this.touchPad?.removeEventListener('lostpointercapture', this.onPadUp);
    this.keys.clear();
    this.padActions.clear();
    this.padActivePointers.clear();
  }

  setCanvas(next: HTMLCanvasElement): void {
    if (next === this.canvas) return;
    this.detachCanvas(this.canvas);
    this.canvas = next;
    this.pointers.clear();
    if (this.attached) this.attachCanvas(next);
  }

  setTarget(x: number, y: number, z: number): void {
    this.targetX = x;
    this.targetY = y;
    this.targetZ = z;
  }

  setMode(mode: ControlMode): void {
    this.controlMode = mode;
  }

  setFlySpeed(speed: number): void {
    this.flySpeed = speed;
  }

  setYawPitch(yaw: number, pitch?: number): void {
    this.yaw = yaw;
    if (pitch !== undefined && Number.isFinite(pitch)) {
      this.pitch = Math.max(-1.45, Math.min(1.45, pitch));
    }
  }

  private clearKeys = (): void => {
    this.keys.clear();
    this.padActions.clear();
  };

  private attachCanvas(el: HTMLCanvasElement): void {
    el.addEventListener('pointerdown', this.onDown);
    el.addEventListener('pointermove', this.onMove);
    el.addEventListener('pointerup', this.onUp);
    el.addEventListener('pointercancel', this.onUp);
    el.addEventListener('lostpointercapture', this.onUp);
    el.addEventListener('wheel', this.onWheel, { passive: false });
    el.addEventListener('contextmenu', this.onCtx);
  }

  private detachCanvas(el: HTMLCanvasElement): void {
    el.removeEventListener('pointerdown', this.onDown);
    el.removeEventListener('pointermove', this.onMove);
    el.removeEventListener('pointerup', this.onUp);
    el.removeEventListener('pointercancel', this.onUp);
    el.removeEventListener('lostpointercapture', this.onUp);
    el.removeEventListener('wheel', this.onWheel);
    el.removeEventListener('contextmenu', this.onCtx);
  }

  private seedPinchState(): void {
    const pts = [...this.pointers.values()];
    if (pts.length === 2) {
      this.prevMidX = (pts[0]!.x + pts[1]!.x) / 2;
      this.prevMidY = (pts[0]!.y + pts[1]!.y) / 2;
      this.prevPinchDist = Math.hypot(pts[0]!.x - pts[1]!.x, pts[0]!.y - pts[1]!.y);
    } else {
      this.prevPinchDist = 0;
    }
  }

  private onDown = (e: PointerEvent): void => {
    this.canvas.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, {
      startX: e.clientX,
      startY: e.clientY,
      x: e.clientX,
      y: e.clientY,
      button: e.button,
      moved: false,
    });
    if (this.pointers.size > 1) {
      for (const p of this.pointers.values()) p.moved = true;
    }
    if (this.pointers.size === 2) this.seedPinchState();
  };

  private onMove = (e: PointerEvent): void => {
    const prev = this.pointers.get(e.pointerId);
    if (!prev) return;
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    prev.x = e.clientX;
    prev.y = e.clientY;
    if (!prev.moved && Math.hypot(e.clientX - prev.startX, e.clientY - prev.startY) <= 5) {
      return;
    }
    prev.moved = true;

    if (this.pointers.size === 1) {
      this.opts.onUserInteract?.();
      if (this.controlMode === 'spectate') {
        this.yaw -= dx * 0.005;
        this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dy * 0.005));
        this.opts.onPositionChange(this.targetX, this.targetY, this.targetZ, this.yaw, this.pitch);
      } else if (e.pointerType === 'mouse' && prev.button !== 0) {
        const speed = this.dist * 0.002;
        this.targetX -= (Math.cos(this.yaw) * dx + Math.sin(this.yaw) * dy) * speed;
        this.targetZ -= (-Math.sin(this.yaw) * dx + Math.cos(this.yaw) * dy) * speed;
        this.opts.onPositionChange(this.targetX, this.targetY, this.targetZ, this.yaw, this.pitch);
        this.opts.onAreaChange();
      } else {
        const sign = this.controlMode === 'invert' ? -1 : 1;
        this.yaw -= dx * 0.006 * sign;
        this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch + dy * 0.006 * sign));
        this.opts.onPositionChange(this.targetX, this.targetY, this.targetZ, this.yaw, this.pitch);
      }
      this.opts.onDirty();
    } else if (this.pointers.size === 2) {
      this.opts.onUserInteract?.();
      const pts = [...this.pointers.values()];
      const curMidX = (pts[0]!.x + pts[1]!.x) / 2;
      const curMidY = (pts[0]!.y + pts[1]!.y) / 2;
      const curDist = Math.hypot(pts[0]!.x - pts[1]!.x, pts[0]!.y - pts[1]!.y);
      const midDx = curMidX - this.prevMidX;
      const midDy = curMidY - this.prevMidY;

      if (this.controlMode === 'spectate') {
        const { forward, right, flatForward } = computeCameraVectors(this.yaw, this.pitch);
        const speed = 0.15;
        this.targetX += (-right[0] * midDx + flatForward[0] * midDy) * speed;
        this.targetZ += (-right[2] * midDx + flatForward[1] * midDy) * speed;
        if (this.prevPinchDist > 0 && curDist > 0) {
          const dolly = (curDist - this.prevPinchDist) * 0.25;
          this.targetX += forward[0] * dolly;
          this.targetY += forward[1] * dolly;
          this.targetZ += forward[2] * dolly;
        }
      } else {
        const speed = this.dist * 0.002;
        this.targetX -= (Math.cos(this.yaw) * midDx + Math.sin(this.yaw) * midDy) * speed;
        this.targetZ -= (-Math.sin(this.yaw) * midDx + Math.cos(this.yaw) * midDy) * speed;
        if (this.prevPinchDist > 0 && curDist > 0) {
          this.dist = Math.max(4, Math.min(MAX_ORBIT_DIST, this.dist * (this.prevPinchDist / curDist)));
        }
      }
      this.prevMidX = curMidX;
      this.prevMidY = curMidY;
      this.prevPinchDist = curDist;
      this.opts.onPositionChange(this.targetX, this.targetY, this.targetZ, this.yaw, this.pitch);
      this.opts.onAreaChange();
      this.opts.onDirty();
    }
  };

  private onUp = (e: PointerEvent): void => {
    const p = this.pointers.get(e.pointerId);
    const wasSingleClick = e.type === 'pointerup' && this.pointers.size === 1 && p && !p.moved;
    this.pointers.delete(e.pointerId);
    this.seedPinchState();

    if (!wasSingleClick || !p) return;
    if (p.button === 2 && this.opts.isRulerActive?.()) {
      this.opts.onRulerUndo3D?.();
      return;
    }
    if (p.button !== 0) return;

    if (this.opts.isRulerActive?.()) {
      const pt = this.opts.pickWorldPoint(
        e.clientX,
        e.clientY,
        this.targetX,
        this.targetY,
        this.targetZ,
      );
      this.opts.onRulerClick3D?.(pt[0], pt[1], pt[2]);
      return;
    }

    const now = performance.now();
    if (now - this.lastClickAt <= 320 && Math.hypot(e.clientX - this.lastClickX, e.clientY - this.lastClickY) <= 12) {
      this.lastClickAt = 0;
      const pt = this.opts.pickWorldPoint(
        e.clientX,
        e.clientY,
        this.targetX,
        this.targetY,
        this.targetZ,
      );
      this.opts.onUserInteract?.();
      this.targetX = pt[0];
      this.targetY = pt[1];
      this.targetZ = pt[2];
      this.opts.onPositionChange(this.targetX, this.targetY, this.targetZ, this.yaw, this.pitch);
      this.opts.onPick3D?.(pt[0], pt[1], pt[2]);
      this.opts.onAreaChange();
      this.opts.onDirty();
    } else {
      this.lastClickAt = now;
      this.lastClickX = e.clientX;
      this.lastClickY = e.clientY;
    }
  };

  private onWheel = (e: WheelEvent): void => {
    e.preventDefault();
    if (this.controlMode === 'spectate') {
      this.opts.onUserInteract?.();
      const { forward } = computeCameraVectors(this.yaw, this.pitch);
      const step = -e.deltaY * 0.05 * this.flySpeed;
      this.targetX += forward[0] * step;
      this.targetY += forward[1] * step;
      this.targetZ += forward[2] * step;
      this.opts.onPositionChange(this.targetX, this.targetY, this.targetZ, this.yaw, this.pitch);
      this.opts.onAreaChange();
    } else {
      this.dist = Math.max(4, Math.min(MAX_ORBIT_DIST, this.dist * (1 + e.deltaY * 0.001)));
    }
    this.opts.onDirty();
  };

  private onCtx = (e: MouseEvent): void => {
    e.preventDefault();
  };

  private onKeyDown = (e: KeyboardEvent): void => {
    if (e.ctrlKey || e.metaKey || e.altKey || isUiInputActive(e.target)) {
      this.keys.clear();
      return;
    }
    this.keys.add(e.code);
    this.opts.onDirty();
  };

  private onKeyUp = (e: KeyboardEvent): void => {
    if (isUiInputActive(e.target)) {
      this.keys.clear();
      this.opts.onDirty();
      return;
    }
    this.keys.delete(e.code);
    this.opts.onDirty();
  };

  private onFocusIn = (e: FocusEvent): void => {
    if (isUiInputActive(e.target)) this.keys.clear();
  };

  private onPadDown = (e: PointerEvent): void => {
    const btn = (e.target as HTMLElement | null)?.closest<HTMLElement>('[data-action]');
    const action = btn?.dataset.action;
    if (!action) return;
    e.preventDefault();
    btn!.setPointerCapture?.(e.pointerId);
    this.padActivePointers.set(e.pointerId, action);
    this.padActions.add(action);
  };

  private onPadUp = (e: PointerEvent): void => {
    const action = this.padActivePointers.get(e.pointerId);
    if (!action) return;
    this.padActivePointers.delete(e.pointerId);
    if (![...this.padActivePointers.values()].includes(action)) {
      this.padActions.delete(action);
    }
  };

  isMoving(): boolean {
    return this.keys.size > 0 || this.padActions.size > 0;
  }

  update(dt: number): void {
    if (isUiInputActive(document.activeElement)) this.keys.clear();
    const stepSpeed = 28 * this.flySpeed * dt;
    let moved = false;
    let zoomed = false;
    const { forward, right, flatForward } = computeCameraVectors(this.yaw, this.pitch);
    const fwd: readonly [number, number, number] =
      this.controlMode === 'spectate' ? forward : [flatForward[0], 0, flatForward[1]];
    if (this.keys.has('KeyW') || this.padActions.has('fwd')) {
      this.targetX += fwd[0] * stepSpeed;
      this.targetY += fwd[1] * stepSpeed;
      this.targetZ += fwd[2] * stepSpeed;
      moved = true;
    }
    if (this.keys.has('KeyS') || this.padActions.has('back')) {
      this.targetX -= fwd[0] * stepSpeed;
      this.targetY -= fwd[1] * stepSpeed;
      this.targetZ -= fwd[2] * stepSpeed;
      moved = true;
    }
    if (this.keys.has('KeyD') || this.padActions.has('right')) {
      this.targetX += right[0] * stepSpeed;
      this.targetZ += right[2] * stepSpeed;
      moved = true;
    }
    if (this.keys.has('KeyA') || this.padActions.has('left')) {
      this.targetX -= right[0] * stepSpeed;
      this.targetZ -= right[2] * stepSpeed;
      moved = true;
    }
    if (this.keys.has('Space') || this.padActions.has('up')) {
      this.targetY += stepSpeed;
      moved = true;
    }
    if (this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') || this.padActions.has('down')) {
      this.targetY -= stepSpeed;
      moved = true;
    }
    if (this.padActions.has('zoom-in')) {
      if (this.controlMode === 'spectate') {
        this.targetX += forward[0] * stepSpeed;
        this.targetY += forward[1] * stepSpeed;
        this.targetZ += forward[2] * stepSpeed;
        moved = true;
      } else {
        this.dist = Math.max(4, this.dist * Math.exp(-1.5 * dt));
        zoomed = true;
      }
    }
    if (this.padActions.has('zoom-out')) {
      if (this.controlMode === 'spectate') {
        this.targetX -= forward[0] * stepSpeed;
        this.targetY -= forward[1] * stepSpeed;
        this.targetZ -= forward[2] * stepSpeed;
        moved = true;
      } else {
        this.dist = Math.min(MAX_ORBIT_DIST, this.dist * Math.exp(1.5 * dt));
        zoomed = true;
      }
    }

    if (moved) {
      this.opts.onUserInteract?.();
      this.opts.onPositionChange(this.targetX, this.targetY, this.targetZ, this.yaw, this.pitch);
      this.opts.onAreaChange();
    }
    if (moved || zoomed) this.opts.onDirty();
  }
}
