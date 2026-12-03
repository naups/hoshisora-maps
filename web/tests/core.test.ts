import { describe, expect, test } from 'bun:test';
import {
  clamp3dRadius,
  computeCameraPose,
  computeCameraVectors,
  computeFogRange,
  computeLighting,
  computePassRanges,
  convertControlModeAnchor,
  planLodRingRequests,
  selectCompatibleGlsl,
  selectCompatibleWgsl,
} from '../src/bridge3d';
import { decodeLiveBinary } from '../src/live';
import { blocksPerTile, LruTileCache, snapDeviceRect } from '../src/map2d';
import { calcRulerMetrics, parseCoordQuery } from '../src/tools';
import {
  clamp3dSettingRadius,
  clampLodPreset,
  formatHash,
  normalizeDimSlug,
  parse3dSettings,
  parseHash,
  parseSavedView,
} from '../src/types';

describe('hash & dimension helpers', () => {
  test('parses and formats full hash round-trip', () => {
    const parsed = parseHash('#overworld:576:67:-787:-2:3d');
    expect(parsed).toEqual({ dim: 'overworld', x: 576, y: 67, z: -787, zoom: -2, mode: '3d' });
    expect(formatHash({ dim: 'the_nether', x: 72.4, y: 64, z: -98.6, zoom: 0, mode: '2d' })).toBe(
      '#the_nether:72:64:-99:0:2d',
    );
    expect(normalizeDimSlug('minecraft:the_nether')).toBe('the_nether');
    expect(normalizeDimSlug('DIM1')).toBe('the_end');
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
  test('caps initial 3D radius to <= 2 and splits opaque, cutout, and translucent ranges', () => {
    expect(clamp3dRadius(4)).toBe(2);
    expect(clamp3dRadius(1)).toBe(1);
    expect(clamp3dRadius(-3)).toBe(0);
    expect(clamp3dRadius(Number.NaN)).toBe(2);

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

  test('guards against stale WGSL/GLSL shaders missing 12-float attributes or fog uniforms', () => {
    const oldWgsl = '@vertex fn vs_main(@location(0) p: vec3<f32>, @location(1) uv: vec2<f32>, @location(2) tint: vec3<f32>) {}';
    expect(selectCompatibleWgsl(oldWgsl)).toContain('fogColor');

    const preLodWgsl = '@vertex fn vs_main(@location(0) p: vec3<f32>, @location(3) tint: vec3<f32>) {}';
    expect(selectCompatibleWgsl(preLodWgsl)).toContain('fogColor');

    const newWgsl = 'struct Uniforms { fogColor: vec4<f32> }; @vertex fn vs_main(@location(0) p: vec3<f32>, @location(3) tint: vec3<f32>) {}';
    expect(selectCompatibleWgsl(newWgsl)).toBe(newWgsl);

    const oldGlsl = 'layout(location=0) in vec3 a_pos; layout(location=1) in vec2 a_uv;';
    expect(selectCompatibleGlsl(oldGlsl, 'void main(){}').vert).toContain('a_tile_rect');

    const preLodVert = 'layout(location=2) in vec4 a_tile_rect;';
    expect(selectCompatibleGlsl(preLodVert, 'void main(){}').frag).toContain('u_fogColor');

    const newFrag = 'uniform vec4 u_fogColor; void main(){}';
    expect(selectCompatibleGlsl(preLodVert, newFrag)).toEqual({ vert: preLodVert, frag: newFrag });
  });
});

describe('3D lighting, settings, and camera mode helpers', () => {
  test('computeLighting handles Overworld, Nether, and The End Day/Night/Fullbright', () => {
    const endDay = computeLighting('the_end', false, 'auto');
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

  test('validates and clamps persisted 3D settings including lodPreset', () => {
    expect(clamp3dSettingRadius(6, 4)).toBe(4);
    expect(clamp3dSettingRadius(0, 4)).toBe(1);
    expect(clamp3dSettingRadius(Number.NaN, 4)).toBe(2);

    expect(clampLodPreset('far', 3)).toBe('far');
    expect(clampLodPreset('far', 2)).toBe('med');
    expect(clampLodPreset('med', 1)).toBe('near');
    expect(clampLodPreset('near', 0)).toBe('off');
    expect(clampLodPreset('off', 3)).toBe('off');

    expect(parse3dSettings(null, 4)).toEqual({
      radius: 2,
      controlMode: 'orbit',
      fullbright: 'auto',
      lodPreset: 'med',
    });
    expect(parse3dSettings(null, 1)).toEqual({
      radius: 1,
      controlMode: 'orbit',
      fullbright: 'auto',
      lodPreset: 'med',
    });
    expect(
      parse3dSettings(
        JSON.stringify({ radius: 4, controlMode: 'spectate', fullbright: 'on', lodPreset: 'far' }),
        4,
      ),
    ).toEqual({ radius: 4, controlMode: 'spectate', fullbright: 'on', lodPreset: 'far' });
    expect(
      parse3dSettings(JSON.stringify({ lodPreset: 'off' }), 2),
    ).toEqual({ radius: 2, controlMode: 'orbit', fullbright: 'auto', lodPreset: 'off' });
    expect(
      parse3dSettings(
        JSON.stringify({ radius: 4, controlMode: 'bogus', fullbright: 'nope', lodPreset: 'ultra' }),
        2,
      ),
    ).toEqual({ radius: 2, controlMode: 'orbit', fullbright: 'auto', lodPreset: 'med' });
    expect(parse3dSettings('{bad', 4)).toEqual({
      radius: 2,
      controlMode: 'orbit',
      fullbright: 'auto',
      lodPreset: 'med',
    });
  });

  test('plans concentric Voxy LOD rings and fog horizon cleanly', () => {
    expect(planLodRingRequests(0, 0, 2, 'off', 3)).toEqual([]);
    expect(planLodRingRequests(0, 0, 2, 'med', 0)).toEqual([]);
    expect(computeFogRange('off', 3)).toEqual([0, 0]);
    expect(computeFogRange('med', 0)).toEqual([0, 0]);

    const near = planLodRingRequests(0, 0, 2, 'near', 3);
    expect(near.every((r) => r.level === 1)).toBe(true);
    // L1 covers [-12..12] chunks = [-192..208) blocks => 64-block sections sx,sz in [-3..3] (7x7 = 49)
    expect(near).toHaveLength(49);
    expect(near[0]).toMatchObject({
      level: 1,
      clipMinX: -32,
      clipMaxX: 48,
      clipMinZ: -32,
      clipMaxZ: 48,
    });
    expect(computeFogRange('near', 3)).toEqual([192 * 0.58, 192 * 0.98]);

    const med = planLodRingRequests(0, 0, 2, 'med', 3);
    const medL1 = med.filter((r) => r.level === 1);
    const medL2 = med.filter((r) => r.level === 2);
    expect(medL1).toHaveLength(49);
    // L1 grid [-192, 256) encloses L2 sx,sz in [-1..1] (9 of 49 sections skipped => 40 remaining)
    expect(medL2).toHaveLength(40);
    expect(med[0]!.level).toBe(1);
    expect(med[medL1.length]!.level).toBe(2);
    expect(medL2[0]).toMatchObject({
      clipMinX: -192,
      clipMaxX: 256,
      clipMinZ: -192,
      clipMaxZ: 256,
    });
    expect(computeFogRange('med', 3)).toEqual([384 * 0.58, 384 * 0.98]);

    const far = planLodRingRequests(-5, 9, 3, 'far', 3);
    const levels = new Set(far.map((r) => r.level));
    expect(levels).toEqual(new Set([1, 2, 3]));
    for (const r of far) {
      const secSize = 32 * (1 << r.level);
      const insideClip =
        r.sx * secSize >= r.clipMinX &&
        (r.sx + 1) * secSize <= r.clipMaxX &&
        r.sz * secSize >= r.clipMinZ &&
        (r.sz + 1) * secSize <= r.clipMaxZ;
      expect(insideClip).toBe(false);
    }
    expect(computeFogRange('far', 3)).toEqual([768 * 0.58, 768 * 0.98]);

    // Clamping to maxLodLevel < preset
    const clamped = planLodRingRequests(0, 0, 2, 'far', 1);
    expect(clamped.every((r) => r.level === 1)).toBe(true);
    expect(computeFogRange('far', 1)).toEqual([192 * 0.58, 192 * 0.98]);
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
