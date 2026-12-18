import * as THREE from 'three/webgpu';
import {
  attribute,
  cameraPosition,
  clamp,
  distance,
  float,
  floor,
  fract,
  max,
  min,
  mix,
  mod,
  positionWorld,
  select,
  texture,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';
import type { AtlasMeta } from '../types';

export interface Materials {
  list: THREE.MeshBasicNodeMaterial[];
  update(
    sun: readonly [number, number, number, number],
    sky: readonly [number, number, number],
    fog: readonly [number, number],
    cutY: number | null,
  ): void;
  dispose(): void;
}

export function createMaterials(
  atlas: ImageBitmap,
  meta: AtlasMeta,
  maxAnisotropy: number,
): Materials {
  const atlasTex = new THREE.Texture(atlas);
  atlasTex.flipY = false;
  atlasTex.colorSpace = THREE.NoColorSpace;
  atlasTex.wrapS = THREE.ClampToEdgeWrapping;
  atlasTex.wrapT = THREE.ClampToEdgeWrapping;
  atlasTex.magFilter = THREE.LinearFilter;
  atlasTex.minFilter = THREE.LinearMipmapLinearFilter;
  atlasTex.generateMipmaps = true;
  atlasTex.anisotropy = Math.max(1, maxAnisotropy);
  atlasTex.needsUpdate = true;

  const uHalfTexel = uniform(
    new THREE.Vector2(
      0.5 / Math.max(1, meta.atlas_width),
      0.5 / Math.max(1, meta.atlas_height),
    ),
  );
  const uFullbright = uniform(0);
  const uAmbient = uniform(1);
  const uSky = uniform(new THREE.Vector3(0.38, 0.62, 0.92));
  const uFogNear = uniform(0);
  const uFogFar = uniform(0);
  const uFogEnabled = uniform(0);
  const uCutY = uniform(1e6);

  const localUv = attribute('uv', 'vec2').mul(16.0);
  const rect = attribute('rect', 'vec4');
  const tint = attribute('tint', 'vec4');
  const flags = attribute('flags', 'float');

  const isLod = mod(floor(flags), 2.0).greaterThan(0.5);
  const isEmissive = mod(floor(flags.mul(0.5)), 2.0).greaterThan(0.5);
  const isFullbright = uFullbright.greaterThan(0.5);

  const ambient = select(isFullbright, max(uAmbient, 1.0), uAmbient);
  const dayFactor = clamp(ambient.sub(0.32).div(0.68), 0.0, 1.0);
  const moonTint = mix(vec3(0.78, 0.85, 1.08), vec3(1.0, 1.0, 1.0), dayFactor);

  const peak = max(tint.r, max(tint.g, tint.b));
  const targetLuma = mix(0.84, 1.0, clamp(peak, 0.0, 1.0));
  const boost = clamp(targetLuma.div(max(peak, 0.015)), 1.0, 14.0);
  const boosted = min(
    vec3(tint.r.mul(boost), tint.g.mul(boost), tint.b.mul(boost)),
    vec3(1.0, 1.0, 1.0),
  );
  const litTint = select(isFullbright, boosted, tint.rgb);
  const lightAmount = select(isEmissive, max(ambient, clamp(tint.a, 0.0, 1.0)), ambient);

  const tiled = rect.xy.add(fract(localUv).mul(rect.zw));
  const uvMin = rect.xy.add(uHalfTexel);
  const uvMax = rect.xy.add(rect.zw).sub(uHalfTexel);
  const atlasUv = clamp(tiled, uvMin, uvMax);
  const texSample = texture(atlasTex, atlasUv);

  const texRgb = texSample.rgb.mul(litTint).mul(lightAmount).mul(moonTint);
  const texAlpha = texSample.a.mul(clamp(tint.a, 0.0, 1.0));

  const lodLight = select(
    localUv.y.lessThanEqual(0.0),
    float(1.0),
    clamp(localUv.y, 0.05, 1.0),
  );
  const lodRgbNormal = tint.rgb.mul(lodLight).mul(ambient).mul(moonTint);
  const lodRgbFull = tint.rgb.mul(mix(0.88, 1.0, lodLight));
  const lodRgb = select(isFullbright, lodRgbFull, lodRgbNormal);
  const lodAlpha = min(clamp(localUv.x, 0.0, 1.0), clamp(tint.a, 0.0, 1.0));

  const rgb = select(isLod, lodRgb, texRgb);
  const alpha = select(isLod, lodAlpha, texAlpha);

  const dist = distance(positionWorld, cameraPosition);
  const fogT = clamp(
    dist.sub(uFogNear).div(max(uFogFar.sub(uFogNear), 1.0)),
    0.0,
    1.0,
  );
  const fogged = mix(rgb, uSky, fogT.mul(fogT).mul(uFogEnabled));
  const colorNode = vec4(fogged, alpha);

  const make = (alphaTest: number, transparent: boolean, doubleSide: boolean) => {
    const mat = new THREE.MeshBasicNodeMaterial();
    mat.colorNode = colorNode;
    mat.maskNode = positionWorld.y.lessThanEqual(uCutY);
    mat.alphaTest = alphaTest;
    mat.transparent = transparent;
    mat.depthWrite = !transparent;
    mat.side = doubleSide ? THREE.DoubleSide : THREE.FrontSide;
    return mat;
  };

  const opaque = make(0.1, false, false);
  const cutout = make(0.5, false, true);
  const translucent = make(0.01, true, false);
  const list = [opaque, cutout, translucent];

  return {
    list,
    update(sun, sky, fog, cutY) {
      uFullbright.value = sun[2];
      uAmbient.value = sun[3];
      uSky.value.set(sky[0], sky[1], sky[2]);
      uFogNear.value = fog[0];
      uFogFar.value = fog[1];
      uFogEnabled.value = fog[1] > fog[0] ? 1 : 0;
      uCutY.value = cutY !== null && Number.isFinite(cutY) ? cutY : 1e6;
    },
    dispose() {
      for (const m of list) m.dispose();
      atlasTex.dispose();
    },
  };
}
