import { describe, expect, test } from 'bun:test';
import { clamp3dRadius, computePassRanges, selectCompatibleGlsl, selectCompatibleWgsl } from '../src/bridge3d';
import { decodeLiveBinary } from '../src/live';
import { blocksPerTile, LruTileCache, snapDeviceRect } from '../src/map2d';
import { calcRulerMetrics, parseCoordQuery } from '../src/tools';
import { formatHash, normalizeDimSlug, parseHash, parseSavedView } from '../src/types';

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

  test('guards against stale 8-float WGSL/GLSL shaders missing 12-float attributes', () => {
    const oldWgsl = '@vertex fn vs_main(@location(0) p: vec3<f32>, @location(1) uv: vec2<f32>, @location(2) tint: vec3<f32>) {}';
    expect(selectCompatibleWgsl(oldWgsl)).toContain('@location(3)');

    const newWgsl = '@vertex fn vs_main(@location(0) p: vec3<f32>, @location(3) tint: vec3<f32>) {}';
    expect(selectCompatibleWgsl(newWgsl)).toBe(newWgsl);

    const oldGlsl = 'layout(location=0) in vec3 a_pos; layout(location=1) in vec2 a_uv;';
    expect(selectCompatibleGlsl(oldGlsl, 'void main(){}').vert).toContain('a_tile_rect');

    const newGlsl = 'layout(location=2) in vec4 a_tile_rect;';
    expect(selectCompatibleGlsl(newGlsl, 'frag')).toEqual({ vert: newGlsl, frag: 'frag' });
  });
});
