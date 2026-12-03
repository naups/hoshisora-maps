import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';

const distDir = join(import.meta.dir, 'dist');
rmSync(distDir, { recursive: true, force: true });
mkdirSync(distDir, { recursive: true });

const build = await Bun.build({
  entrypoints: [
    join(import.meta.dir, 'src/main.ts'),
    join(import.meta.dir, 'src/bridge3d.ts'),
    join(import.meta.dir, 'src/worker3d.ts'),
  ],
  outdir: distDir,
  splitting: true,
  minify: true,
  target: 'browser',
  format: 'esm',
});

if (!build.success) {
  for (const log of build.logs) console.error(log);
  process.exit(1);
}

cpSync(join(import.meta.dir, 'src/styles'), join(distDir, 'styles'), { recursive: true });

for (const asset of ['favicon.ico', 'favicon.svg']) {
  const src = join(import.meta.dir, 'public', asset);
  if (existsSync(src)) cpSync(src, join(distDir, asset));
}

const wasmPublic = join(import.meta.dir, 'public/wasm');
if (existsSync(wasmPublic)) {
  cpSync(wasmPublic, join(distDir, 'wasm'), { recursive: true });
}

const hasher = createHash('sha256');
for (const rel of [
  'main.js',
  'bridge3d.js',
  'worker3d.js',
  'styles/base.css',
  'styles/hud.css',
  'styles/overlays.css',
  'wasm/wasm_3d_bg.wasm',
]) {
  const full = join(distDir, rel);
  if (existsSync(full)) {
    hasher.update(rel);
    hasher.update(readFileSync(full));
  }
}
const buildHash = hasher.digest('hex').slice(0, 10);

const rawHtml = readFileSync(join(import.meta.dir, 'index.html'), 'utf8');
const stampedHtml = rawHtml
  .replace(
    '<meta name="hoshisora-base" content="">',
    `<meta name="hoshisora-base" content="">\n  <meta name="hoshisora-build" content="${buildHash}">`,
  )
  .replace('href="styles/base.css"', `href="styles/base.css?v=${buildHash}"`)
  .replace('href="styles/hud.css"', `href="styles/hud.css?v=${buildHash}"`)
  .replace('href="styles/overlays.css"', `href="styles/overlays.css?v=${buildHash}"`)
  .replace('src="main.js"', `src="main.js?v=${buildHash}"`);
writeFileSync(join(distDir, 'index.html'), stampedHtml);

for (const out of build.outputs) {
  const bytes = await out.arrayBuffer();
  const gz = Bun.gzipSync(new Uint8Array(bytes));
  const rel = out.path.replace(distDir + '/', '');
  console.log(`${rel}: ${bytes.byteLength} B raw, ${gz.byteLength} B gzip`);
}
