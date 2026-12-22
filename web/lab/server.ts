export {};
// Run from the repo root. Serve only the inspection UI and the public model data.
const dir = 'target/block-lab/';
const catalog: Record<string, [string, number, string][]> = await Bun.file(dir + 'catalog.json').json();
const offsets: Record<string, [number, number]> = await Bun.file(dir + 'offsets.json').json();
const models = Bun.file(dir + 'models.dat');
const files: Record<string, string> = {
  '/': 'web/lab/index.html', '/lab.css': 'web/lab/lab.css', '/lab.js': dir + 'lab.js',
  '/atlas.webp': dir + 'atlas.webp', '/api/blocks': dir + 'catalog.json',
};
const server = Bun.serve({
  hostname: '127.0.0.1', port: 8136, development: false,
  fetch(req) {
    if (req.method !== 'GET' && req.method !== 'HEAD') return new Response(null, { status: 405 });
    const path = new URL(req.url).pathname;
    let file = files[path];
    if (path === '/assembly/windmill' || (path.startsWith('/block/') && Object.hasOwn(catalog, path.slice(7)))) file = files['/'];
    const headers = new Headers({ 'X-Robots-Tag': 'noindex', 'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'no-cache' });
    if (file) {
      if (path === '/api/blocks') headers.set('Content-Type', 'application/json');
      return new Response(Bun.file(file), { headers });
    }
    const match = /^\/api\/model\/(\d+)$/.exec(path);
    const range = match && offsets[match[1]!];
    if (!range) return new Response('Tidak ditemukan', { status: 404 });
    headers.set('Content-Type', 'application/json');
    return new Response(models.slice(...range), { headers });
  },
});
console.log(`Block Lab: ${server.url}`);
