import {
  McpServer,
  WebStandardStreamableHTTPServerTransport,
  hostHeaderValidationResponse,
  originValidationResponse,
} from '@modelcontextprotocol/server';
import { z } from 'zod';
import { join, resolve } from 'node:path';
import { windmillParts, windmillState, placements } from './windmill';

type Variant = [state: string, modelId: number, status: 'model' | 'missing' | 'hidden'];
type Catalog = Record<string, Variant[]>;
type ManifestEntry = {
  visual_kind?: string;
  client_blockstate?: string;
  model_id?: string;
  textures?: Record<string, string>;
  tint?: string;
  light_emission?: number;
  opaque?: boolean;
  waterlogged?: boolean;
  render_shape?: string;
  is_full_cube?: boolean;
  voxel_bounds?: number[][];
};
type Manifest = {
  schema_version?: number;
  mc_version?: string;
  generated_at?: number;
  block_count?: number;
  state_count?: number;
  blocks: Record<string, ManifestEntry>;
};
type Cuboid = { from: [number, number, number]; to: [number, number, number] };
type Triangle = { pos: [[number, number, number], [number, number, number], [number, number, number]]; uv: [[number, number], [number, number], [number, number]]; tex_id: number; tint: boolean; cull_face: number; normal_axis: number; normal_positive: boolean };
type Model = {
  id: number;
  pass: string;
  is_full_cube: boolean;
  opaque: boolean;
  submerged: boolean;
  light_emission: number;
  tint: string;
  cuboids: Cuboid[];
  textures?: string[];
  triangles?: Triangle[];
};
type Offsets = Record<string, [number, number]>;

type LabData = {
  catalog: Catalog;
  offsets: Offsets;
  models: Bun.BunFile;
  manifest: Manifest | null;
};

const dir = resolve(import.meta.dir, '../../target/block-lab');
const data: LabData = {
  catalog: await Bun.file(join(dir, 'catalog.json')).json(),
  offsets: await Bun.file(join(dir, 'offsets.json')).json(),
  models: Bun.file(join(dir, 'models.dat')),
  manifest: await loadManifest(),
};

async function loadManifest(): Promise<Manifest | null> {
  const configured = Bun.env.BLOCK_MANIFEST_PATH;
  const candidates = configured ? [configured] : [join(dir, 'manifest.json')];
  for (const path of candidates) {
    const file = Bun.file(path);
    if (await file.exists()) return file.json();
  }
  return null;
}

function toolResult(value: unknown) {
  const text = JSON.stringify(value);
  return { content: [{ type: 'text' as const, text }], structuredContent: value };
}

function findVariants(blockId: string): Variant[] {
  const variants = data.catalog[blockId];
  if (!variants) throw new Error(`Block not found: ${blockId}`);
  return variants;
}

function selectVariant(blockId: string, state?: string): { state: string; modelId: number; status: Variant[2] } {
  const variants = findVariants(blockId);
  const selected = state === undefined
    ? variants.find((variant) => variant[2] === 'model') ?? variants[0]
    : variants.find((variant) => variant[0] === state);
  if (!selected) throw new Error(`State not found for ${blockId}: ${state}`);
  return { state: selected[0], modelId: selected[1], status: selected[2] };
}

async function readModel(modelId: number): Promise<Model> {
  const range = data.offsets[String(modelId)];
  if (!range) throw new Error(`Model not found: ${modelId}`);
  return data.models.slice(range[0], range[1]).json();
}

function modelBounds(model: Model) {
  const bounds: { min: [number, number, number]; max: [number, number, number] } = model.cuboids.reduce((box, cuboid) => {
    cuboid.from.forEach((value, axis) => { box.min[axis] = Math.min(box.min[axis]!, value); });
    cuboid.to.forEach((value, axis) => { box.max[axis] = Math.max(box.max[axis]!, value); });
    return box;
  }, { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] });
  for (const t of model.triangles ?? []) for (const p of t.pos) p.forEach((value, axis) => {
    bounds.min[axis] = Math.min(bounds.min[axis]!, value);
    bounds.max[axis] = Math.max(bounds.max[axis]!, value);
  });
  return bounds;
}

function manifestFor(blockId: string, state: string): [string, ManifestEntry] | undefined {
  const manifest = data.manifest?.blocks;
  if (!manifest) return undefined;
  const exact = `${blockId}[${state}]`;
  const base = manifest[exact] ?? manifest[blockId];
  return base ? [manifest[exact] ? exact : blockId, base] : undefined;
}

function baseInfo(blockId: string, state?: string) {
  const selected = selectVariant(blockId, state);
  const manifest = manifestFor(blockId, selected.state);
  return { blockId, ...selected, manifestKey: manifest?.[0] ?? null, manifest: manifest?.[1] ?? null };
}

function sourceInfo(blockId: string, state?: string) {
  const info = baseInfo(blockId, state);
  const entry = info.manifest;
  return {
    blockId: info.blockId,
    state: info.state,
    clientBlockstate: entry?.client_blockstate ?? null,
    modelId: info.modelId,
    modelIdSource: entry?.model_id ?? null,
    textures: entry?.textures ?? {},
    visualKind: entry?.visual_kind ?? 'generated model catalog',
    manifestKey: info.manifestKey,
  };
}

function registerTools(server: McpServer) {
  const blockInput = z.object({ block_id: z.string().min(1), state: z.string().optional() });
  server.registerTool('analyze_block', {
    description: 'Resolve a block and state into its model, geometry summary and diagnostics, render pass, tint, lighting, source metadata, and asset URLs.',
    inputSchema: blockInput,
  }, async ({ block_id, state }) => {
    const info = baseInfo(block_id, state);
    const model = await readModel(info.modelId);
    const hasInvertedBounds = model.cuboids.some((cuboid) => cuboid.from.some((value, axis) => value > cuboid.to[axis]!));
    const boundsSummary: Record<string, { size: [number, number, number]; cuboidCount: number; triangleCount: number }> = {};
    const models = new Map<number, Model>([[info.modelId, model]]);
    for (const [variantState, variantModelId] of findVariants(block_id)) {
      let variant = models.get(variantModelId);
      if (!variant) {
        variant = await readModel(variantModelId);
        models.set(variantModelId, variant);
      }
      const bounds = modelBounds(variant);
      const triangleCount = variant.triangles?.length ?? 0;
      const size: [number, number, number] = variant.cuboids.length || triangleCount
        ? [bounds.max[0]! - bounds.min[0]!, bounds.max[1]! - bounds.min[1]!, bounds.max[2]! - bounds.min[2]!]
        : [0, 0, 0];
      boundsSummary[variantState] = { size, cuboidCount: variant.cuboids.length, triangleCount };
    }
    return toolResult({
      ...info,
      hasInvertedBounds,
      isFallbackStone: info.status === 'missing',
      isPlaceholder: info.status === 'missing',
      boundsSummary,
      model: {
        id: model.id,
        pass: model.pass,
        cuboidCount: model.cuboids.length,
        triangleCount: model.triangles?.length ?? 0,
        meshTextures: [...new Set((model.triangles ?? []).map((t) => model.textures?.[t.tex_id]).filter((t): t is string => !!t))],
        isFullCube: model.is_full_cube,
        opaque: model.opaque,
        submerged: model.submerged,
        lightEmission: model.light_emission,
        tint: model.tint,
      },
      assets: {
        atlas: assetUrl('/atlas.webp'),
        model: assetUrl(`/api/model/${info.modelId}`),
        debugJson: assetUrl(`/api/debug/block/${block_id}.json${info.state ? `?state=${encodeURIComponent(info.state)}` : ''}`),
        previewPng: info.status === 'model'
          ? assetUrl(`/api/debug/block/${block_id}.png${info.state ? `?state=${encodeURIComponent(info.state)}` : ''}`)
          : null,
      },
    });
  });

  server.registerTool('render_block', {
    description: 'Render a selected block state as a PNG preview and return its preview URL plus model metadata.',
    inputSchema: blockInput,
  }, async ({ block_id, state }) => {
    const info = baseInfo(block_id, state);
    if (info.status !== 'model') throw new Error(`Block has no renderable geometry: ${block_id} (${info.status})`);
    return toolResult({
      ...info,
      previewUrl: assetUrl(`/api/debug/block/${block_id}.png?state=${encodeURIComponent(info.state)}`),
      modelUrl: assetUrl(`/api/model/${info.modelId}`),
      atlasUrl: assetUrl('/atlas.webp'),
    });
  });

  server.registerTool('get_block_style', {
    description: 'Return visual style metadata: render pass, tint, opacity, waterlogging, light emission, and server render shape.',
    inputSchema: blockInput,
  }, async ({ block_id, state }) => {
    const info = baseInfo(block_id, state);
    const model = await readModel(info.modelId);
    return toolResult({
      blockId: block_id,
      state: info.state,
      pass: model.pass,
      tint: info.manifest?.tint ?? model.tint,
      opaque: info.manifest?.opaque ?? model.opaque,
      waterlogged: info.manifest?.waterlogged ?? false,
      lightEmission: info.manifest?.light_emission ?? model.light_emission,
      visualKind: info.manifest?.visual_kind ?? null,
      renderShape: info.manifest?.render_shape ?? null,
      isFullCube: info.manifest?.is_full_cube ?? model.is_full_cube,
    });
  });

  server.registerTool('get_block_size', {
    description: 'Return model dimensions, cuboid/triangle bounds in block units, and the server voxel bounds when the manifest provides them.',
    inputSchema: blockInput,
  }, async ({ block_id, state }) => {
    const info = baseInfo(block_id, state);
    const model = await readModel(info.modelId);
    const bounds = modelBounds(model);
    return toolResult({
      blockId: block_id,
      state: info.state,
      cuboidCount: model.cuboids.length,
      triangleCount: model.triangles?.length ?? 0,
      bounds,
      size: bounds.min.map((value, axis) => bounds.max[axis]! - value),
      voxelBounds: info.manifest?.voxel_bounds ?? null,
    });
  });

  server.registerTool('get_block_source', {
    description: 'Explain where a block state visual comes from in the manifest and resolved model catalog.',
    inputSchema: blockInput,
  }, async ({ block_id, state }) => toolResult(sourceInfo(block_id, state)));

  server.registerTool('get_block_metadata', {
    description: 'Return catalog, manifest, model, state, and asset metadata for a block.',
    inputSchema: blockInput,
  }, async ({ block_id, state }) => {
    const info = baseInfo(block_id, state);
    const model = await readModel(info.modelId);
    const variants = findVariants(block_id);
    return toolResult({
      ...info,
      model: { ...model, cuboidCount: model.cuboids.length, triangleCount: model.triangles?.length ?? 0 },
      states: variants.map(([variantState, variantModelId, variantStatus]) => ({ state: variantState, modelId: variantModelId, status: variantStatus })),
      catalogVariants: variants,
      assets: {
        atlas: assetUrl('/atlas.webp'),
        model: assetUrl(`/api/model/${info.modelId}`),
        offsets: assetUrl('/api/debug/assets/offsets.json'),
      },
    });
  });

  server.registerTool('list_blocks', {
    description: 'List block IDs matching an optional namespace prefix (e.g. minecraft, create) and search query.',
    inputSchema: z.object({ query: z.string().optional(), namespace: z.string().optional(), limit: z.number().int().min(1).max(500).default(100) }),
  }, async ({ query, namespace, limit }) => {
    const prefix = namespace ? `${namespace.replace(/:$/, '')}:` : undefined;
    const needle = query?.toLowerCase();
    const blocks = Object.keys(data.catalog)
      .filter((id) => (!prefix || id.startsWith(prefix)) && (!needle || id.toLowerCase().includes(needle)))
      .slice(0, limit);
    return toolResult({ query: query ?? null, namespace: namespace ?? null, count: blocks.length, blocks });
  });

  server.registerTool('render_assembly', {
    description: 'Return the Create windmill assembly preview and its component placements.',
    inputSchema: z.object({}),
  }, async () => toolResult({
    id: 'windmill',
    state: windmillState,
    parts: windmillParts.map((blockId) => ({ blockId, ...selectVariant(blockId, windmillState) })),
    placements,
    previewUrl: assetUrl('/api/debug/assembly/windmill.png'),
    metadataUrl: assetUrl('/api/debug/assembly/windmill.json'),
  }));
}

export function createMcpServer(): McpServer {
  const server = new McpServer({ name: 'hoshisora-block-lab', version: '1.0.0' });
  registerTools(server);
  return server;
}

const publicBaseUrl = (Bun.env.MCP_PUBLIC_BASE_URL ?? 'https://block.gapin.my.id').replace(/\/$/, '');
const assetUrl = (path: string) => `${publicBaseUrl}${path}`;
const allowedHosts = (Bun.env.MCP_ALLOWED_HOSTS ?? 'block.gapin.my.id,localhost,127.0.0.1').split(',').map((host) => host.trim());
const allowedOrigins = (Bun.env.MCP_ALLOWED_ORIGINS ?? 'block.gapin.my.id,localhost,127.0.0.1,[::1]').split(',').map((origin) => {
  const value = origin.trim();
  return value.includes('://') ? new URL(value).hostname : value;
});

export async function handleMcpRequest(request: Request): Promise<Response> {
  const hostError = hostHeaderValidationResponse(request, allowedHosts);
  if (hostError) return hostError;
  const originError = originValidationResponse(request, allowedOrigins);
  if (originError) return originError;
  const origin = request.headers.get('origin');
  const cors: Record<string, string> = origin ? {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Expose-Headers': 'Mcp-Session-Id',
    Vary: 'Origin',
  } : {};
  if (request.method === 'OPTIONS') {
    return new Response(null, {
      status: 204,
      headers: {
        ...cors,
        'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type, Accept, MCP-Protocol-Version, MCP-Session-Id, Last-Event-ID',
      },
    });
  }
  const server = createMcpServer();
  const transport = new WebStandardStreamableHTTPServerTransport({
    sessionIdGenerator: undefined,
    enableJsonResponse: true,
  });
  await server.connect(transport);
  const response = await transport.handleRequest(request);
  if (!origin) return response;
  const headers = new Headers(response.headers);
  for (const [key, value] of Object.entries(cors)) headers.set(key, value);
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}
