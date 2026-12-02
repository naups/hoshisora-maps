import { cpSync, existsSync, mkdirSync, rmSync } from 'node:fs';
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

cpSync(join(import.meta.dir, 'index.html'), join(distDir, 'index.html'));
cpSync(join(import.meta.dir, 'src/styles'), join(distDir, 'styles'), { recursive: true });

const wasmPublic = join(import.meta.dir, 'public/wasm');
if (existsSync(wasmPublic)) {
  cpSync(wasmPublic, join(distDir, 'wasm'), { recursive: true });
}

for (const out of build.outputs) {
  const bytes = await out.arrayBuffer();
  const gz = Bun.gzipSync(new Uint8Array(bytes));
  const rel = out.path.replace(distDir + '/', '');
  console.log(`${rel}: ${bytes.byteLength} B raw, ${gz.byteLength} B gzip`);
}
