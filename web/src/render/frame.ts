export type FrameOperation<T> =
  | { kind: 'add'; key: string; value: T }
  | { kind: 'remove'; key: string };

export interface FrameAdmissionOptions<T> {
  apply: (operation: FrameOperation<T>) => void;
  wake: () => void;
  clock?: () => number;
  onPendingChange?: (size: number) => void;
  onDiscard?: (operation: FrameOperation<T>) => void;
}

const ADD_LIMIT = 2;
const IDLE_ADD_LIMIT = 6;
const IDLE_BYTE_LIMIT = 8 * 1024 * 1024;
const BUDGET_MS = 4;
const REMOVE_LIMIT = 8;

/** FIFO by key; a newer operation replaces an older one without being dropped. */
export class FrameAdmission<T> {
  private readonly pending = new Map<string, FrameOperation<T>>();
  private readonly order: string[] = [];
  private readonly clock: () => number;

  constructor(private readonly opts: FrameAdmissionOptions<T>) {
    this.clock = opts.clock ?? (() => performance.now());
  }

  get size(): number {
    return this.pending.size;
  }

  enqueueAdd(key: string, value: T): void {
    this.enqueue({ kind: 'add', key, value });
  }

  enqueueRemove(key: string): void {
    this.enqueue({ kind: 'remove', key });
  }

  retain(keep: (operation: FrameOperation<T>) => boolean): void {
    let changed = false;
    for (let i = 0; i < this.order.length; ) {
      const key = this.order[i]!;
      const operation = this.pending.get(key);
      if (!operation || !keep(operation)) {
        if (operation) this.opts.onDiscard?.(operation);
        this.pending.delete(key);
        this.order.splice(i, 1);
        changed = true;
      } else {
        i++;
      }
    }
    if (!changed) return;
    this.opts.onPendingChange?.(this.pending.size);
    if (this.pending.size > 0) this.opts.wake();
  }

  retainNeeded(needed: (key: string) => boolean): void {
    this.retain((operation) => operation.kind === 'add' ? needed(operation.key) : !needed(operation.key));
  }

  removeNow(key: string): void {
    const operation = this.pending.get(key);
    if (operation) {
      this.pending.delete(key);
      const index = this.order.indexOf(key);
      if (index >= 0) this.order.splice(index, 1);
      this.opts.onDiscard?.(operation);
    }
    this.opts.apply({ kind: 'remove', key });
    this.opts.onPendingChange?.(this.pending.size);
    if (this.pending.size > 0) this.opts.wake();
  }

  private enqueue(operation: FrameOperation<T>): void {
    if (!this.pending.has(operation.key)) this.order.push(operation.key);
    this.pending.set(operation.key, operation);
    this.opts.onPendingChange?.(this.pending.size);
    this.opts.wake();
  }

  flush(idleBytes?: (value: T) => number): number {
    const limit = idleBytes ? IDLE_ADD_LIMIT : ADD_LIMIT;
    let bytes = 0;
    const started = this.clock();
    let removed = 0;
    let added = 0;
    for (let i = 0; i < this.order.length; ) {
      const key = this.order[i]!;
      const operation = this.pending.get(key);
      if (!operation) {
        this.order.splice(i, 1);
        continue;
      }
      if (operation.kind !== 'remove' || removed >= REMOVE_LIMIT) {
        i++;
        continue;
      }
      this.pending.delete(key);
      this.order.splice(i, 1);
      this.opts.apply(operation);
      removed++;
    }
    for (let i = 0; i < this.order.length && added < limit; ) {
      const key = this.order[i]!;
      const operation = this.pending.get(key);
      if (!operation) {
        this.order.splice(i, 1);
        continue;
      }
      if (operation.kind !== 'add') {
        i++;
        continue;
      }
      if (idleBytes) {
        bytes += idleBytes(operation.value);
        // The first mesh must fit even when it exceeds the entire batch budget.
        if (added > 0 && bytes > IDLE_BYTE_LIMIT) break;
      }
      this.pending.delete(key);
      this.order.splice(i, 1);
      this.opts.apply(operation);
      added++;
      if (this.clock() - started >= BUDGET_MS) break;
    }
    this.opts.onPendingChange?.(this.pending.size);
    if (this.pending.size > 0) this.opts.wake();
    return removed + added;
  }

  clear(): void {
    this.pending.clear();
    this.order.length = 0;
    this.opts.onPendingChange?.(0);
  }

  drain(): number {
    let applied = 0;
    while (this.order.length > 0) {
      const key = this.order.shift()!;
      const operation = this.pending.get(key);
      if (!operation) continue;
      this.pending.delete(key);
      this.opts.apply(operation);
      applied++;
    }
    this.opts.onPendingChange?.(0);
    return applied;
  }
}
