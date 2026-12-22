import { expect, test } from 'bun:test';
import { createMetrics } from '../src/render/metrics';

test('metrics are opt-in and aggregate samples', () => {
  expect(createMetrics(false)).toBeUndefined();
  const metrics = createMetrics(true);
  expect(metrics).toBeDefined();
  metrics!.record('fetch_ms', 2);
  metrics!.record('fetch_ms', 5);
  expect(metrics!.snapshot().fetch_ms).toEqual({ count: 2, total: 7, last: 5, max: 5 });
});
