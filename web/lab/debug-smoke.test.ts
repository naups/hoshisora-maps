import { afterAll, expect, test } from 'bun:test';
import { join } from 'node:path';
import { handleRequest } from './server';

type Variant = [string, number, string];
type Catalog = Record<string, Variant[]>;
type Offsets = Record<string, [number, number]>;

const server = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: handleRequest });
afterAll(() => server.stop(true));

async function json<T>(path: string): Promise<T> {
  const response = await fetch(new URL(path, server.url));
  expect(response.ok).toBe(true);
  return response.json() as Promise<T>;
}

test('debug model matches its catalog range and API response', async () => {
  const index = await json<{ assets: { modelData: { url: string } } }>('/api/debug');
  expect(index.assets.modelData.url).toBe('/api/debug/assets/models.dat');

  const catalog = await json<Catalog>('/api/blocks');
  const entry = Object.entries(catalog).find(([, variants]) => variants.some(([, , status]) => status === 'model'));
  expect(entry).toBeDefined();
  const [blockId, variants] = entry!;
  const [state, modelId] = variants.find(([, , status]) => status === 'model')!;

  const offsets = await json<Offsets>('/api/debug/assets/offsets.json');
  const range = offsets[String(modelId)];
  expect(range).toBeDefined();
  const modelBytes = await Bun.file(join(import.meta.dir, '../../target/block-lab/models.dat'))
    .slice(range![0], range![1])
    .arrayBuffer();
  const rangedModel = JSON.parse(new TextDecoder().decode(modelBytes));
  const model = await json(`/api/model/${modelId}`);
  expect(model).toEqual(rangedModel);

  const debugView = await json<{ modelId: number; model: unknown }>(
    `/api/debug/block/${blockId}.json?state=${encodeURIComponent(state)}`,
  );
  expect(debugView.modelId).toBe(modelId);
  expect(debugView.model).toEqual(model);
});
