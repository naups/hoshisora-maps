export interface MetricSample {
  count: number;
  total: number;
  last: number;
  max: number;
}

export interface Metrics {
  record(name: string, value: number): void;
  snapshot(): Record<string, MetricSample>;
}

const METRIC_KEYS = new Set([
  'fetch_ms',
  'body_ms',
  'cache_hit',
  'cache_miss',
  'compressed_bytes',
  'wasm_ms',
  'decompress_ms',
  'decode_ms',
  'mesh_ms',
  'extract_ms',
  'pack_ms',
  'wasm_memory_bytes',
  'position_count',
  'index_count',
  'geometry.prep.ms',
  'mesh.vertices',
  'mesh.indices',
  'mesh.bytes.cpu',
  'render.cpu.ms',
  'worker.transfer.ms',
  'upload.bytes',
  'upload.meshes',
  'meshes',
  'draw.calls',
  'vertices',
  'indices',
  'cpu.bytes',
  'gpu.resources',
  'js.heap.bytes',
  'gpu.render.ms',
]);

export function createMetrics(enabled: boolean): Metrics | undefined {
  if (!enabled) return undefined;
  const values = new Map<string, MetricSample>();
  return {
    record(name, value) {
      if (!METRIC_KEYS.has(name) || !Number.isFinite(value)) return;
      const old = values.get(name);
      if (old) {
        old.count++;
        old.total += value;
        old.last = value;
        old.max = Math.max(old.max, value);
      } else {
        values.set(name, { count: 1, total: value, last: value, max: value });
      }
    },
    snapshot() {
      return Object.fromEntries(
        [...values].map(([name, sample]) => [name, { ...sample }]),
      ) as Record<string, MetricSample>;
    },
  };
}
