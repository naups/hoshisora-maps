import { join, resolve } from 'node:path';
import { handleMcpRequest } from './mcp';
import { windmillParts, windmillState, placements } from './windmill';
// Serve only the inspection UI and the public model data.
const dir = resolve(import.meta.dir, '../../target/block-lab');
const catalog: Record<string, [string, number, string][]> = await Bun.file(join(dir, 'catalog.json')).json();
const offsets: Record<string, [number, number]> = await Bun.file(join(dir, 'offsets.json')).json();
const models = Bun.file(join(dir, 'models.dat'));
const files: Record<string, string> = {
  '/': join(import.meta.dir, 'index.html'), '/lab.css': join(import.meta.dir, 'lab.css'), '/lab.js': join(dir, 'lab.js'),
  '/atlas.webp': join(dir, 'atlas.webp'), '/api/blocks': join(dir, 'catalog.json'),
};
const images = new Map<string, ArrayBuffer>();
let rendering: { key: string; result: Promise<ArrayBuffer> } | undefined;

async function capture(view: string) {
  const proc = Bun.spawn(['python', join(import.meta.dir, 'render.py'), view], {
    stdout: 'pipe', stderr: 'inherit', timeout: 30000,
  });
  const png = await new Response(proc.stdout).arrayBuffer();
  if (await proc.exited !== 0 || png.byteLength === 0) throw new Error('Block Lab render failed');
  if (images.size >= 32) images.delete(images.keys().next().value!);
  images.set(view, png);
  return png;
}

async function debug(url: URL, headers: Headers, head: boolean) {
  if (url.pathname === '/api/debug' || url.pathname === '/api/debug/') {
    return Response.json({
      assets: {
        catalog: {url:'/api/blocks', format:'JSON block IDs, states and model IDs'},
        offsets: {url:'/api/debug/assets/offsets.json', format:'JSON map of model IDs to byte ranges in models.dat'},
        modelData: {url:'/api/debug/assets/models.dat', format:'Concatenated model JSON data'},
        atlas: {url:'/atlas.webp', format:'image/webp'},
        model: {url:'/api/model/{modelId}', format:'Single model JSON with cuboids, face UVs, tint and render pass'},
      },
      rendered: {
        block: {json:'/api/debug/block/{blockId}.json', png:'/api/debug/block/{blockId}.png'},
        windmill: {json:'/api/debug/assembly/windmill.json', png:'/api/debug/assembly/windmill.png'},
      },
      examples: ['/api/debug/block/create:windmill_bearing.json', '/api/debug/assembly/windmill.json'],
    }, {headers});
  }
  if (url.pathname === '/api/debug/assets/offsets.json') {
    headers.set('Content-Type', 'application/json');
    return new Response(Bun.file(join(dir, 'offsets.json')), {headers});
  }
  if (url.pathname === '/api/debug/assets/models.dat') {
    headers.set('Content-Type', 'application/octet-stream');
    return new Response(models, {headers});
  }
  const error = (status:number, message:string) => {
    headers.set('Content-Type', 'application/json');
    return Response.json({error:message}, {status, headers});
  };
  const match = /^\/api\/debug\/(block\/[^/]+|assembly\/windmill)\.(json|png)$/.exec(url.pathname);
  if (!match) return error(404, 'Gunakan /api/debug/block/<mod>:<blok>.json atau .png');
  const route = match[1]!;
  const assembly = route === 'assembly/windmill';
  const ids = assembly ? windmillParts : [route.slice(6)];
  const states = url.searchParams.getAll('state');
  if (states.length > 1 || (assembly && states.length)) return error(400, 'Varian tidak valid');
  const parts = [];
  for (const id of ids) {
    if (!Object.hasOwn(catalog, id)) return error(404, 'Blok tidak ditemukan');
    const variants = catalog[id]!;
    const state = assembly ? windmillState : states[0];
    const selected = state === undefined ? variants.find(v=>v[2]==='model') ?? variants[0] : variants.find(v=>v[0]===state);
    if (!selected) return error(400, 'Varian tidak ditemukan. Lihat /api/blocks');
    parts.push({id, state:selected[0], modelId:selected[1], status:selected[2]});
  }
  const block = parts[0]!;
  const params = new URLSearchParams();
  if (!assembly && block.state) params.set('state', block.state);
  const query = params.size ? `?${params}` : '';
  const visible = parts.every(p=>p.status !== 'hidden');
  if (match[2] === 'json') {
    const entries = await Promise.all(parts.map(async part=>{
      const range = offsets[part.modelId]!;
      return {...part, model:await models.slice(...range).json()};
    }));
    return Response.json({
      viewer:`/${route}${query}`, atlas:'/atlas.webp',
      image:visible ? `/api/debug/${route}.png${query}` : null,
      ...(assembly ? {id:'windmill', parts:entries, placements} : entries[0]),
    }, {headers});
  }
  if (!visible) return error(422, 'Blok teknis tanpa geometri');
  headers.set('Content-Type','image/png');
  if (head) return new Response(null, {headers});
  params.set('snapshot','1');
  const key = `/${route}?${params}`;
  const cached = images.get(key);
  if (cached) return new Response(cached, {headers});
  if (rendering && rendering.key !== key) {
    headers.set('Retry-After','3');
    return error(429, 'Renderer sedang digunakan');
  }
  rendering ??= {key, result:capture(key).finally(()=>{rendering = undefined;})};
  try {
    return new Response(await rendering.result, {headers});
  } catch (err) {
    console.error(err);
    return error(503, 'Gagal merender model');
  }
}

export function handleRequest(req: Request): Response | Promise<Response> {
  const url = new URL(req.url);
  const path = url.pathname;
  if (path === '/mcp') return handleMcpRequest(req);
  if (req.method !== 'GET' && req.method !== 'HEAD') return new Response(null, { status: 405 });
  let file = files[path];
  if (path === '/assembly/windmill' || (path.startsWith('/block/') && Object.hasOwn(catalog, path.slice(7)))) file = files['/'];
  const headers = new Headers({ 'X-Robots-Tag': 'noindex', 'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'no-cache' });
  if (path === '/api/debug' || path.startsWith('/api/debug/')) return debug(url, headers, req.method === 'HEAD');
  if (file) {
    if (path === '/api/blocks') headers.set('Content-Type', 'application/json');
    return new Response(Bun.file(file), { headers });
  }
  const match = /^\/api\/model\/(\d+)$/.exec(path);
  const range = match && offsets[match[1]!];
  if (!range) return new Response('Tidak ditemukan', { status: 404 });
  headers.set('Content-Type', 'application/json');
  return new Response(models.slice(...range), { headers });
}

if (import.meta.main) {
  const server = Bun.serve({
    hostname: Bun.env.BLOCK_LAB_HOST ?? '127.0.0.1', port: 8136, development: false, idleTimeout: 45,
    fetch: handleRequest,
  });
  console.log(`Block Lab: ${server.url}`);
}
