import { describe, expect, test } from 'bun:test';
import { FrameAdmission } from '../src/render/frame';

describe('FrameAdmission', () => {
  test('keeps FIFO order while latest keyed work replaces pending work', () => {
    let now = 0;
    const applied: string[] = [];
    const admission = new FrameAdmission({
      clock: () => now,
      wake: () => {},
      apply: (op) => applied.push(op.kind === 'add' ? `${op.key}:${op.value}` : `-${op.key}`),
    });
    admission.enqueueAdd('a', 'old');
    admission.enqueueAdd('b', 'b');
    admission.enqueueAdd('a', 'new');
    admission.enqueueRemove('c');

    expect(admission.flush()).toBe(3);
    expect(applied).toEqual(['-c', 'a:new', 'b:b']);
    expect(admission.size).toBe(0);
  });

  test('admits at most two additions per flush and drains without dropping on destroy', () => {
    const applied: string[] = [];
    const admission = new FrameAdmission({
      clock: () => 0,
      wake: () => {},
      apply: (op) => applied.push(op.key),
    });
    for (const key of ['a', 'b', 'c']) admission.enqueueAdd(key, key);

    expect(admission.flush()).toBe(2);
    expect(applied).toEqual(['a', 'b']);
    expect(admission.size).toBe(1);
    expect(admission.drain()).toBe(1);
    expect(applied).toEqual(['a', 'b', 'c']);
  });

  test('an idle batch obeys byte, count and time limits without starving a large mesh', () => {
    let now = 0;
    const applied: number[] = [];
    const queue = new FrameAdmission<number>({
      clock: () => now,
      wake: () => {},
      apply: op => {
        if (op.kind === 'add') {
          applied.push(op.value);
          if (op.value === 7) now += 4;
        }
      },
    });
    const mib = 1024 * 1024;
    const cost = (size: number) => size * mib;
    const sizes = [1, 2, 3, 2, 10, 7, 1, 1, 1, 1, 1, 1, 1];
    sizes.forEach((size, i) => queue.enqueueAdd(String(i), size));
    expect(queue.flush(cost)).toBe(4);
    expect(queue.flush(cost)).toBe(1);
    expect(queue.flush(cost)).toBe(1);
    expect(queue.flush(cost)).toBe(6);
    expect(queue.flush()).toBe(1);
    expect(applied).toEqual(sizes);
  });

  test('keeps every desired addition queued without removing meshes on overflow', () => {
    const applied: string[] = [];
    const removed: string[] = [];
    const admission = new FrameAdmission({
      clock: () => 0,
      wake: () => {},
      apply: (op) => (op.kind === 'add' ? applied.push(op.key) : removed.push(op.key)),
    });
    for (let i = 0; i < 40; i++) admission.enqueueAdd(`a${i}`, `a${i}`);

    while (admission.size > 0) admission.flush();

    expect(applied).toEqual(Array.from({ length: 40 }, (_, i) => `a${i}`));
    expect(removed).toEqual([]);
  });

  test('stops the add batch at the measured four millisecond budget', () => {
    let now = 0;
    const applied: string[] = [];
    const admission = new FrameAdmission({
      clock: () => now,
      wake: () => {},
      apply: (op) => {
        applied.push(op.key);
        now += 4;
      },
    });
    admission.enqueueAdd('a', 'a');
    admission.enqueueAdd('b', 'b');
    admission.enqueueAdd('c', 'c');

    expect(admission.flush()).toBe(1);
    expect(applied).toEqual(['a']);
    expect(admission.size).toBe(2);
  });

  test('retainNeeded keeps only current adds and stale removes', () => {
    const discarded: string[] = [];
    const admission = new FrameAdmission({
      clock: () => 0,
      wake: () => {},
      apply: () => {},
      onDiscard: (op) => discarded.push(op.key),
    });
    admission.enqueueAdd('needed', 'mesh');
    admission.enqueueAdd('stale', 'mesh');
    admission.enqueueRemove('removeKeep');
    admission.enqueueRemove('otherRemove');
    admission.retainNeeded((key) => key === 'needed');

    expect(admission.size).toBe(3);
    expect(discarded).toEqual(['stale']);
  });

  test('clear discards pending callbacks without applying them', () => {
    const applied: string[] = [];
    const admission = new FrameAdmission({
      clock: () => 0,
      wake: () => {},
      apply: (op) => applied.push(op.key),
    });
    admission.enqueueAdd('a', 'a');
    admission.enqueueRemove('b');
    admission.clear();

    expect(admission.size).toBe(0);
    expect(admission.flush()).toBe(0);
    expect(applied).toEqual([]);
  });
});
