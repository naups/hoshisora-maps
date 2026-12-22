import { describe, expect, test } from 'bun:test';
import {
  aabbInFrustum,
  clamp3dRadius,
  computeCameraPose,
  computeCameraVectors,
  computeFogRange,
  computeLighting,
  computePassRanges,
  convertControlModeAnchor,
  extractFrustumPlanes,
  intersectRayAabb,
  l0TileSpan,
  lookAtViewProj,
  planQuadtreeView,
  projectWorldToScreen,
  qualityDprCap,
  qualityMsaa,
  updateGridAnchor,
} from '../src/lod/plan';
import { LodStream, type MeshPayload, type WorkerRequest } from '../src/lod/stream';
import { decodeLiveBinary } from '../src/live';
import { blocksPerTile, LruTileCache, snapDeviceRect } from '../src/map2d';
import { calcRulerMetrics, parseCoordQuery } from '../src/tools';
import {
  clamp3dSettingRadius,
  clampFlySpeed,
  clampLodPreset,
  formatHash,
  normalizeAtlasMeta,
  normalizeDimSlug,
  normalizeViewMode,
  parse3dSettings,
  parseHash,
  parseSavedView,
  sanitizeHexColor,
} from '../src/types';

describe('hash & dimension helpers', () => {
  test('parses and formats full hash round-trip including optional 3D yaw/pitch', () => {
    const parsed6 = parseHash('#overworld:576:67:-787:-2:3d');
    expect(parsed6).toEqual({ dim: 'overworld', x: 576, y: 67, z: -787, zoom: -2, mode: '3d' });

    const parsed8 = parseHash('#overworld:576:67:-787:-2:3d:1.25:-0.45');
    expect(parsed8).toEqual({
      dim: 'overworld',
      x: 576,
      y: 67,
      z: -787,
      zoom: -2,
      mode: '3d',
      yaw: 1.25,
      pitch: -0.45,
    });

    const parsedShort = parseHash('#the_nether:-32:96');
    expect(parsedShort).toEqual({ dim: 'the_nether', x: -32, z: 96 });

    expect(formatHash({ dim: 'the_nether', x: 72.4, y: 64, z: -98.6, zoom: 0, mode: '2d', yaw: 0.7, pitch: 0.55 })).toBe(
      '#the_nether:72:64:-99:0:2d',
    );
    expect(formatHash({ dim: 'overworld', x: 10, y: 64, z: -20, zoom: 0, mode: '3d', yaw: 0.754, pitch: -0.456 })).toBe(
      '#overworld:10:64:-20:0:3d:0.75:-0.46',
    );
    expect(normalizeDimSlug('minecraft:the_nether')).toBe('the_nether');
    expect(normalizeDimSlug('DIM1')).toBe('the_end');
  });

  test('normalizes requested 3D mode when the server disables 3D', () => {
    const requestedMode = parseHash('#overworld:0:64:0:0:3d')!.mode!;
    const savedMode = parseSavedView('{"dim":"overworld","mode":"3d","x":0,"y":64,"z":0,"zoom":0,"yaw":0,"pitch":0}')!.mode;
    expect(normalizeViewMode(requestedMode, 0)).toBe('2d');
    expect(normalizeViewMode(savedMode, 0)).toBe('2d');
    expect(normalizeViewMode('3d', undefined)).toBe('3d');
  });

  test('normalizes atlas metadata defaults and derives grid dimensions', () => {
    const defaults = normalizeAtlasMeta(undefined);
    expect(defaults.tile_size).toBe(16);
    expect(defaults.cell_size).toBe(32);
    expect(defaults.gutter).toBe(8);
    const derived = normalizeAtlasMeta({ atlas_width: 2048, atlas_height: 1024, cell_size: 32 });
    expect(derived.grid_cols).toBe(64);
    expect(derived.grid_rows).toBe(32);
  });
});

describe('binary live frame decoder', () => {
  test('decodes BrowserLiveEvent wire layout matching Rust protocol', () => {
    const name = new TextEncoder().encode('Nnaup');
    const hash = new TextEncoder().encode('deadbeef');
    const buf = new ArrayBuffer(19 + 33 + 1 + name.length + 1 + hash.length);
    const bytes = new Uint8Array(buf);
    const dv = new DataView(buf);

    bytes[0] = 0x01;
    dv.setBigUint64(1, 12345n, true);
    dv.setBigUint64(9, 3n, true);
    dv.setUint16(17, 1, true);

    // UUID 0x11223344-5566-7788-9900-aabbccddeeff
    bytes.set([0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0x00, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff], 19);
    bytes[35] = 1; // the_nether
    dv.setFloat32(36, 123.5, true);
    dv.setFloat32(40, 64.0, true);
    dv.setFloat32(44, -456.25, true);
    dv.setInt16(48, 16384, true); // ~180 deg
    dv.setInt16(50, -5461, true); // ~-15 deg
    bytes[52] = name.length;
    bytes.set(name, 53);
    bytes[53 + name.length] = hash.length;
    bytes.set(hash, 54 + name.length);

    const ev = decodeLiveBinary(buf);
    expect(ev.tick).toBe(12345);
    expect(ev.markers_revision).toBe(3);
    expect(ev.players).toHaveLength(1);
    expect(ev.players[0]!.uuid).toBe('11223344-5566-7788-9900-aabbccddeeff');
    expect(ev.players[0]!.dimension).toBe('the_nether');
    expect(ev.players[0]!.x).toBeCloseTo(123.5);
    expect(ev.players[0]!.z).toBeCloseTo(-456.25);
    expect(ev.players[0]!.name).toBe('Nnaup');
    expect(ev.players[0]!.skin_hash).toBe('deadbeef');
  });
});

describe('ruler, coords, and tile cache', () => {
  test('computes shoelace area and Nether portal conversion', () => {
    const m = calcRulerMetrics(
      [
        { x: 0, z: 0 },
        { x: 16, z: 0 },
        { x: 16, z: 16 },
        { x: 0, z: 16 },
      ],
      'overworld',
    );
    expect(m.euclidean).toBe(48);
    expect(m.manhattan).toBe(48);
    expect(m.areaBlocks).toBe(256);
    expect(m.areaChunks).toBe(1);
    expect(m.portalLabel).toBe('Nether (÷8)');
    expect(m.portalX).toBe(0);
    expect(m.portalZ).toBe(2);

    expect(parseCoordQuery('576 67 -787')).toEqual({ x: 576, y: 67, z: -787 });
    expect(parseCoordQuery('100 -200')).toEqual({ x: 100, z: -200 });
  });

  test('LRU cache evicts oldest entry and scales tile block sizes', () => {
    expect(blocksPerTile(0)).toBe(512);
    expect(blocksPerTile(-6)).toBe(32768);

    const cache = new LruTileCache(2);
    cache.set('a', { status: 'missing', bitmap: null, loadedAt: 0 });
    cache.set('b', { status: 'missing', bitmap: null, loadedAt: 0 });
    cache.get('a'); // touch 'a'
    cache.set('c', { status: 'missing', bitmap: null, loadedAt: 0 });
    expect(cache.size).toBe(2);
    expect(cache.get('b')).toBeUndefined();
    expect(cache.get('a')).toBeDefined();
    expect(cache.get('c')).toBeDefined();
  });
});

describe('3D radius and pass range helpers', () => {
  test('honors maxRadius cap and splits opaque, cutout, and translucent ranges', () => {
    expect(clamp3dRadius(4, 8)).toBe(4);
    expect(clamp3dRadius(10, 8)).toBe(8);
    expect(clamp3dRadius(undefined, 8)).toBe(2);
    expect(clamp3dRadius(0, 4)).toBe(1);
    expect(clamp3dRadius(Number.NaN, 4)).toBe(2);
    expect(clamp3dRadius(-3, 8)).toBe(1);

    expect(computePassRanges(108, 72, 24)).toEqual({ opaqueCount: 72, cutoutCount: 24, translucentCount: 12 });
    expect(computePassRanges(108, 72)).toEqual({ opaqueCount: 72, cutoutCount: 0, translucentCount: 36 });
    expect(computePassRanges(36, 0, 18)).toEqual({ opaqueCount: 0, cutoutCount: 18, translucentCount: 18 });
    expect(computePassRanges(36, undefined)).toEqual({ opaqueCount: 36, cutoutCount: 0, translucentCount: 0 });
    expect(computePassRanges(36, 999, 10)).toEqual({ opaqueCount: 36, cutoutCount: 0, translucentCount: 0 });
    expect(computePassRanges(36, 10, 999)).toEqual({ opaqueCount: 10, cutoutCount: 26, translucentCount: 0 });
    expect(computePassRanges(36, -4, -2)).toEqual({ opaqueCount: 0, cutoutCount: 0, translucentCount: 36 });
  });
});

describe('2D pixel snapping and saved view persistence', () => {
  test('snaps adjacent tile boundaries to identical physical device pixels', () => {
    const dpr = 1.25;
    const tileCss = 512 * 2 ** (-1.37);
    const origin = 317.43;
    const a = snapDeviceRect(origin, origin, origin + tileCss, origin + tileCss, dpr);
    const b = snapDeviceRect(origin + tileCss, origin + tileCss, origin + 2 * tileCss, origin + 2 * tileCss, dpr);
    expect(a.x + a.w).toBe(b.x);
    expect(a.y + a.h).toBe(b.y);
  });

  test('validates and normalizes persisted localStorage view JSON', () => {
    expect(
      parseSavedView(
        JSON.stringify({ dim: 'minecraft:the_nether', mode: '3d', x: 10, y: 70, z: -20, zoom: -1, yaw: 0.5, pitch: 0.4 }),
      ),
    ).toEqual({
      dim: 'the_nether',
      mode: '3d',
      x: 10,
      y: 70,
      z: -20,
      zoom: -1,
      yaw: 0.5,
      pitch: 0.4,
    });
    expect(parseSavedView('{"dim":"overworld","mode":"invalid","x":0,"y":64,"z":0,"zoom":0,"yaw":0,"pitch":0}')).toBeNull();
    expect(parseSavedView('{bad json')).toBeNull();
    expect(parseSavedView(null)).toBeNull();
  });

  test('computes frustum culling, AABB ray intersection, projection, and quality caps', () => {
    expect(qualityDprCap('low')).toBe(0.8);
    expect(qualityDprCap('balanced')).toBe(1.25);
    expect(qualityDprCap('ultra')).toBe(2.0);
    expect(qualityMsaa('low')).toBe(1);
    expect(qualityMsaa('balanced')).toBe(4);
    expect(qualityMsaa('ultra')).toBe(4);

    for (const zeroToOne of [true, false]) {
      const vp = lookAtViewProj([0, 64, 40], [0, 64, 0], 16 / 9, zeroToOne);
      const planes = extractFrustumPlanes(vp, zeroToOne);

      expect(aabbInFrustum(planes, [-4, 60, -4, 4, 68, 4])).toBe(true);
      expect(aabbInFrustum(planes, [-4, 60, 45, 4, 68, 50])).toBe(false); // behind camera
      expect(aabbInFrustum(planes, [-4, 60, -2500, 4, 68, -2450])).toBe(false); // beyond far
      expect(aabbInFrustum(planes, [-200, 60, -4, -150, 68, 4])).toBe(false); // outside left
      expect(aabbInFrustum(planes, [150, 60, -4, 200, 68, 4])).toBe(false); // outside right
      expect(aabbInFrustum(planes, [-4, 200, -4, 4, 210, 4])).toBe(false); // above top
      expect(aabbInFrustum(planes, [-4, -100, -4, 4, -90, 4])).toBe(false); // below bottom
      expect(aabbInFrustum(planes, [0, 0, 0, -1, -1, -1])).toBe(false); // degenerate empty

      const center = projectWorldToScreen(vp, 0, 64, 0, 1280, 720, zeroToOne);
      expect(center).not.toBeNull();
      expect(center!.x).toBeCloseTo(640, 2);
      expect(center!.y).toBeCloseTo(360, 2);
      expect(projectWorldToScreen(vp, 0, 64, 50, 1280, 720, zeroToOne)).toBeNull();
    }

    expect(intersectRayAabb([0, 0, 10], [0, 0, -1], [-2, -2, -2, 2, 2, 2])).toBeCloseTo(8, 5);
    expect(intersectRayAabb([0, 0, 10], [0, 1, 0], [-2, -2, -2, 2, 2, 2])).toBeNull();
    expect(intersectRayAabb([0, 0, 0], [0, 0, -1], [-2, -2, -2, 2, 2, 2])).toBe(0);
    expect(intersectRayAabb([5, 0, 10], [0, 0, -1], [-2, -2, -2, 2, 2, 2])).toBeNull();
  });
});

describe('3D lighting, settings, and camera mode helpers', () => {
  test('computeLighting handles Overworld, Nether, and The End Day/Night/Fullbright', () => {
    const endDay = computeLighting('the_end', false, 'auto');
    expect(endDay.sun[0]).toBeGreaterThanOrEqual(1e4);
    expect(endDay.sun[2]).toBe(1.0);
    expect(endDay.sun[3]).toBe(1.0);
    expect(endDay.sky).toEqual([0.36, 0.28, 0.44]);

    const endNight = computeLighting('minecraft:the_end', true, 'auto');
    expect(endNight.sun[2]).toBe(0.0);
    expect(endNight.sun[3]).toBe(0.82);
    expect(endNight.sky).toEqual([0.06, 0.04, 0.09]);

    const overworldDay = computeLighting('overworld', false, 'auto');
    expect(overworldDay.sun[2]).toBe(0.0);
    expect(overworldDay.sun[3]).toBe(1.0);
    expect(overworldDay.sky).toEqual([0.38, 0.62, 0.92]);

    const overworldNight = computeLighting('overworld', true, 'off');
    expect(overworldNight.sun[2]).toBe(0.0);
    expect(overworldNight.sun[3]).toBe(0.32);
    expect(overworldNight.sky).toEqual([0.03, 0.05, 0.1]);

    const forcedOn = computeLighting('overworld', true, 'on');
    expect(forcedOn.sun[2]).toBe(1.0);
    expect(forcedOn.sun[3]).toBe(1.0);
    expect(forcedOn.sky).toEqual([0.38, 0.62, 0.92]);

    const netherDay = computeLighting('the_nether', false, 'auto');
    expect(netherDay.sun[2]).toBe(0.0);
    expect(netherDay.sun[3]).toBe(1.0);
    expect(netherDay.sky).toEqual([0.22, 0.06, 0.05]);

    const netherNight = computeLighting('minecraft:the_nether', true, 'off');
    expect(netherNight.sun[2]).toBe(0.0);
    expect(netherNight.sun[3]).toBe(0.32);
    expect(netherNight.sky).toEqual([0.12, 0.03, 0.03]);

    const netherFullbright = computeLighting('the_nether', true, 'on');
    expect(netherFullbright.sun[2]).toBe(1.0);
    expect(netherFullbright.sun[3]).toBe(1.0);
    expect(netherFullbright.sky).toEqual([0.38, 0.14, 0.12]);

    const endForcedOff = computeLighting('the_end', false, 'off');
    expect(endForcedOff.sun[2]).toBe(0.0);
    expect(endForcedOff.sun[3]).toBe(1.0);

    const endNightForcedOff = computeLighting('the_end', true, 'off');
    expect(endNightForcedOff.sun[2]).toBe(0.0);
    expect(endNightForcedOff.sun[3]).toBe(0.82);
  });

  test('validates and clamps persisted 3D settings, serverUi defaults, and marker hex colors', () => {
    expect(clamp3dSettingRadius(6, 4)).toBe(4);
    expect(clamp3dSettingRadius(6, 8)).toBe(6);
    expect(clamp3dSettingRadius(10, 8)).toBe(8);
    expect(clamp3dSettingRadius(0, 4)).toBe(1);
    expect(clamp3dSettingRadius(Number.NaN, 4)).toBe(2);

    expect(clampFlySpeed(0.1)).toBe(0.5);
    expect(clampFlySpeed(5.0)).toBe(3.0);
    expect(clampFlySpeed(1.46)).toBe(1.5);
    expect(clampFlySpeed(Number.NaN)).toBe(1.0);

    expect(sanitizeHexColor('#38BDF8')).toBe('#38bdf8');
    expect(sanitizeHexColor('  #aabbcc ')).toBe('#aabbcc');
    expect(sanitizeHexColor('38bdf8')).toBeNull();
    expect(sanitizeHexColor('#fff')).toBeNull();

    expect(clampLodPreset('far', 3)).toBe('far');
    expect(clampLodPreset('far', 2)).toBe('med');
    expect(clampLodPreset('med', 1)).toBe('near');
    expect(clampLodPreset('near', 0)).toBe('off');
    expect(clampLodPreset('off', 3)).toBe('off');

    expect(parse3dSettings(null, 8)).toEqual({
      radius: 2,
      controlMode: 'orbit',
      fullbright: 'auto',
      lodPreset: 'med',
      quality: 'balanced',
      flySpeed: 1.0,
    });
    expect(
      parse3dSettings(null, 4, {
        default_3d_radius: 6,
        default_3d_camera: 'spectate',
        default_3d_lod: 'far',
        default_3d_quality: 'ultra',
        default_fly_speed: 2.2,
      }),
    ).toEqual({
      radius: 4,
      controlMode: 'spectate',
      fullbright: 'auto',
      lodPreset: 'far',
      quality: 'ultra',
      flySpeed: 2.2,
    });
    expect(parse3dSettings(null, 1)).toEqual({
      radius: 1,
      controlMode: 'orbit',
      fullbright: 'auto',
      lodPreset: 'med',
      quality: 'balanced',
      flySpeed: 1.0,
    });
    expect(
      parse3dSettings(
        JSON.stringify({ radius: 8, controlMode: 'spectate', fullbright: 'on', lodPreset: 'far', quality: 'low', flySpeed: 1.8 }),
        8,
      ),
    ).toEqual({ radius: 8, controlMode: 'spectate', fullbright: 'on', lodPreset: 'far', quality: 'low', flySpeed: 1.8 });
    expect(
      parse3dSettings(JSON.stringify({ lodPreset: 'off' }), 2),
    ).toEqual({ radius: 2, controlMode: 'orbit', fullbright: 'auto', lodPreset: 'off', quality: 'balanced', flySpeed: 1.0 });
    expect(
      parse3dSettings(
        JSON.stringify({ radius: 4, controlMode: 'bogus', fullbright: 'nope', lodPreset: 'ultra', quality: 'mega', flySpeed: 99 }),
        2,
      ),
    ).toEqual({ radius: 2, controlMode: 'orbit', fullbright: 'auto', lodPreset: 'med', quality: 'balanced', flySpeed: 3.0 });
    expect(parse3dSettings('{bad', 4)).toEqual({
      radius: 2,
      controlMode: 'orbit',
      fullbright: 'auto',
      lodPreset: 'med',
      quality: 'balanced',
      flySpeed: 1.0,
    });
  });

  test('plans chunk-radius quadtree views with fog range and disjoint full coverage', () => {
    expect(l0TileSpan(0)).toBe(1);
    expect(l0TileSpan(1)).toBe(1);
    expect(l0TileSpan(2)).toBe(2);
    expect(l0TileSpan(3)).toBe(2);
    expect(l0TileSpan(4)).toBe(3);
    expect(l0TileSpan(5)).toBe(3);
    expect(l0TileSpan(6)).toBe(4);
    expect(l0TileSpan(7)).toBe(4);
    expect(l0TileSpan(8)).toBe(5);

    for (const span of [1, 2, 3, 4, 5]) {
      for (const pos of [-1000, -257, -129, -1, 0, 1, 127, 128, 255, 4231]) {
        const anchor = updateGridAnchor(pos, null, span, 12);
        expect(Number.isInteger(anchor)).toBe(true);
      }
    }
    expect(updateGridAnchor(10, null, 2, 12)).toBe(-1);
    expect(updateGridAnchor(40, 0, 2, 12)).toBe(0); // near center of [0,128)
    expect(updateGridAnchor(80, 0, 2, 12)).toBe(0); // inside hysteresis band
    expect(updateGridAnchor(150, 0, 2, 12)).toBe(1); // crossed edge -> recentered anchor

    expect(computeFogRange('off', 3)).toEqual([0, 0]);
    expect(computeFogRange('med', 0)).toEqual([0, 0]);
    expect(computeFogRange('near', 3, 2)).toEqual([256 * 0.58, 256 * 0.98]);
    expect(computeFogRange('med', 3, 2)).toEqual([512 * 0.58, 512 * 0.98]);
    expect(computeFogRange('far', 3, 2)).toEqual([896 * 0.58, 896 * 0.98]);
    expect(computeFogRange('near', 3, 12)).toEqual([320 * 0.58, 320 * 0.98]);
    expect(computeFogRange('far', 1, 8)).toEqual([256 * 0.58, 256 * 0.98]);

    const offPlan = planQuadtreeView(0, 0, 2, 'off', 3);
    expect(offPlan.anchor).toEqual([-1, -1]);
    expect(offPlan.bounds.l0).toEqual({ minX: -1, maxX: 0, minZ: -1, maxZ: 0 });
    expect(offPlan.chunkBounds).toEqual({ minX: -4, maxX: 3, minZ: -4, maxZ: 3 });
    expect(offPlan.l0).toHaveLength(4);
    expect(offPlan.l1).toEqual([]);
    expect(offPlan.l2).toEqual([]);
    expect(offPlan.l3).toEqual([]);
    expect(offPlan.bounds.l1).toBeNull();
    expect(offPlan.l1Prefetch).toEqual([]);

    const noLodPlan = planQuadtreeView(0, 0, 2, 'med', 0);
    expect(noLodPlan.l1).toEqual([]);
    expect(noLodPlan.l2).toEqual([]);
    expect(noLodPlan.l3).toEqual([]);

    const presets = ['off', 'near', 'med', 'far'] as const;
    const cases: ReadonlyArray<readonly [number, number]> = [
      [0, 0],
      [3, -7],
      [-5, 9],
      [-1, -1],
    ];

    for (const r0 of [0, 1, 2, 3, 4, 5, 6, 7, 8]) {
      for (let pi = 0; pi < presets.length; pi++) {
        const preset = presets[pi]!;
        const [cx, cz] = cases[(r0 + pi) % cases.length]!;
        const plan = planQuadtreeView(cx, cz, r0, preset, 3);
        const m = (n: number, d: number) => ((n % d) + d) % d;

        expect(plan.bounds.l0.maxX - plan.bounds.l0.minX + 1).toBe(l0TileSpan(r0));
        expect(plan.bounds.l0.maxZ - plan.bounds.l0.minZ + 1).toBe(l0TileSpan(r0));
        if (plan.bounds.l1) {
          expect(m(plan.bounds.l1.minX, 2)).toBe(0);
          expect(m(plan.bounds.l1.maxX, 2)).toBe(1);
          expect(m(plan.bounds.l1.minZ, 2)).toBe(0);
          expect(m(plan.bounds.l1.maxZ, 2)).toBe(1);
        }
        if (plan.bounds.l2) {
          expect(m(plan.bounds.l2.minX, 2)).toBe(0);
          expect(m(plan.bounds.l2.maxX, 2)).toBe(1);
          expect(m(plan.bounds.l2.minZ, 2)).toBe(0);
          expect(m(plan.bounds.l2.maxZ, 2)).toBe(1);
        }

        for (const s of [...plan.l1, ...plan.l2, ...plan.l3]) {
          expect('clipBounds' in s).toBe(false);
          expect('clipSig' in s).toBe(false);
        }

        const span = l0TileSpan(r0);
        if (plan.bounds.l1) {
          expect(plan.l1Prefetch).toHaveLength(span * span);
          for (const p of plan.l1Prefetch) {
            expect(p.level).toBe(1);
            expect(p.sx).toBeGreaterThanOrEqual(plan.bounds.l0.minX);
            expect(p.sx).toBeLessThanOrEqual(plan.bounds.l0.maxX);
            expect(p.sz).toBeGreaterThanOrEqual(plan.bounds.l0.minZ);
            expect(p.sz).toBeLessThanOrEqual(plan.bounds.l0.maxZ);
          }
        } else {
          expect(plan.l1Prefetch).toHaveLength(0);
        }

        let outer: { minX: number; maxX: number; minZ: number; maxZ: number };
        if (plan.bounds.l3) {
          const b = plan.bounds.l3;
          outer = { minX: b.minX * 16, maxX: b.maxX * 16 + 15, minZ: b.minZ * 16, maxZ: b.maxZ * 16 + 15 };
        } else if (plan.bounds.l2) {
          const b = plan.bounds.l2;
          outer = { minX: b.minX * 8, maxX: b.maxX * 8 + 7, minZ: b.minZ * 8, maxZ: b.maxZ * 8 + 7 };
        } else if (plan.bounds.l1) {
          const b = plan.bounds.l1;
          outer = { minX: b.minX * 4, maxX: b.maxX * 4 + 3, minZ: b.minZ * 4, maxZ: b.maxZ * 4 + 3 };
        } else {
          outer = plan.chunkBounds;
        }

        const hits = new Map<string, number>();
        const mark = (x: number, z: number) => {
          const k = `${x},${z}`;
          hits.set(k, (hits.get(k) ?? 0) + 1);
        };
        for (const t of plan.l0) {
          for (let x = t.minCx; x <= t.maxCx; x++) {
            for (let z = t.minCz; z <= t.maxCz; z++) mark(x, z);
          }
        }
        for (const s of plan.l1) {
          for (let dx = 0; dx < 4; dx++) {
            for (let dz = 0; dz < 4; dz++) mark(s.sx * 4 + dx, s.sz * 4 + dz);
          }
        }
        for (const s of plan.l2) {
          for (let dx = 0; dx < 8; dx++) {
            for (let dz = 0; dz < 8; dz++) mark(s.sx * 8 + dx, s.sz * 8 + dz);
          }
        }
        for (const s of plan.l3) {
          for (let dx = 0; dx < 16; dx++) {
            for (let dz = 0; dz < 16; dz++) mark(s.sx * 16 + dx, s.sz * 16 + dz);
          }
        }
        let expectedChunks = 0;
        for (let x = outer.minX; x <= outer.maxX; x++) {
          for (let z = outer.minZ; z <= outer.maxZ; z++) {
            expectedChunks++;
            expect(hits.get(`${x},${z}`)).toBe(1);
          }
        }
        expect(hits.size).toBe(expectedChunks);

        const camX = (cx + 0.5) * 16;
        const camZ = (cz + 0.5) * 16;
        for (const [list, step] of [
          [plan.l0.map((t) => ({ x: t.tx, z: t.tz })), 64],
          [plan.l1.map((s) => ({ x: s.sx, z: s.sz })), 64],
          [plan.l2.map((s) => ({ x: s.sx, z: s.sz })), 128],
          [plan.l3.map((s) => ({ x: s.sx, z: s.sz })), 256],
        ] as const) {
          let prevDist2 = -1;
          for (const p of list) {
            const d2 = ((p.x + 0.5) * step - camX) ** 2 + ((p.z + 0.5) * step - camZ) ** 2;
            expect(d2).toBeGreaterThanOrEqual(prevDist2);
            prevDist2 = d2;
          }
        }
      }
    }

    const clamped = planQuadtreeView(0, 0, 2, 'far', 1);
    expect(clamped.l1.length).toBeGreaterThan(0);
    expect(clamped.l2).toEqual([]);
    expect(clamped.l3).toEqual([]);
  });

  test('stream queues tiles/lod with bounds and drops stale meshes on plan change', () => {
    const posted: WorkerRequest[] = [];
    const added = new Map<string, MeshPayload>();
    const removed: string[] = [];
    const fake = {
      postMessage(msg: WorkerRequest) {
        posted.push(msg);
      },
    };
    const stream = new LodStream(fake, {
      onMesh(key, mesh) {
        added.set(key, mesh);
        stream.markInstalled(key);
      },
      onRemove(key) {
        removed.push(key);
      },
    });
    stream.setDimension('overworld');
    const plan = planQuadtreeView(0, 0, 2, 'off', 0, [0, 0]);
    stream.setPlan(plan);
    const tileMsgs = posted.filter(
      (m): m is Extract<WorkerRequest, { type: 'tile' }> => m.type === 'tile',
    );
    expect(tileMsgs).toHaveLength(4);
    const first = tileMsgs[0]!;
    stream.onMessage({
      type: 'tile_mesh',
      key: first.key,
      epoch: stream.currentEpoch,
      tx: first.tx,
      tz: first.tz,
      positions: new Float32Array(0),
      uvs: new Uint16Array(0),
      rects: new Uint16Array(0),
      tints: new Uint8Array(0),
      flags: new Float32Array(0),
      indices: new Uint32Array([0, 1, 2]),
      opaqueIndexCount: 3,
      cutoutIndexCount: 0,
      bounds: new Float32Array([0, 0, 0, 1, 1, 1]),
    });
    expect(added.has(first.key)).toBe(true);
    expect(posted.filter((m) => m.type === 'tile')).toHaveLength(4);

    stream.setPlan(planQuadtreeView(0, 0, 2, 'off', 0, [4, 0]));
    expect(removed).toContain(first.key);

    const beforeEpoch = stream.currentEpoch;
    stream.clear(true);
    expect(stream.currentEpoch).toBe(beforeEpoch + 1);
    expect(posted.some((m) => m.type === 'clear_lod')).toBe(true);
  });

  test('computes view vectors and preserves camera position across orbit/spectate transitions', () => {
    const { forward, right } = computeCameraVectors(0.7, 0.55);
    expect(Math.hypot(...forward)).toBeCloseTo(1, 6);
    expect(Math.hypot(...right)).toBeCloseTo(1, 6);
    expect(forward[0] * right[0] + forward[1] * right[1] + forward[2] * right[2]).toBeCloseTo(0, 6);

    const orbitPose = computeCameraPose('orbit', 10, 64, -20, 0.7, 0.55, 42);
    const [sx, sy, sz] = convertControlModeAnchor('orbit', 'spectate', 10, 64, -20, 0.7, 0.55, 42);
    const spectatePose = computeCameraPose('spectate', sx, sy, sz, 0.7, 0.55, 42);
    expect(spectatePose.eye[0]).toBeCloseTo(orbitPose.eye[0], 5);
    expect(spectatePose.eye[1]).toBeCloseTo(orbitPose.eye[1], 5);
    expect(spectatePose.eye[2]).toBeCloseTo(orbitPose.eye[2], 5);

    const [ox, oy, oz] = convertControlModeAnchor('spectate', 'orbit', sx, sy, sz, 0.7, 0.55, 42);
    expect(ox).toBeCloseTo(10, 5);
    expect(oy).toBeCloseTo(64, 5);
    expect(oz).toBeCloseTo(-20, 5);
  });
});
