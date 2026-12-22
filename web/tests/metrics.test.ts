import { describe, expect, test } from 'bun:test';
import { createMetrics } from '../src/render/metrics';

describe('metrics', () => {
  test('is disabled without allocating samples and bounds keys', () => {
    expect(createMetrics(false)).toBeUndefined();
    const metrics = createMetrics(true)!;
    metrics.record('not-a-metric', 3);
    metrics.record('fetch_ms', 4);
    metrics.record('fetch_ms', 7);
    metrics.record('fetch_ms', Number.NaN);
    expect(metrics.snapshot()).toEqual({
      fetch_ms: { count: 2, total: 11, last: 7, max: 7 },
    });
  });
});
