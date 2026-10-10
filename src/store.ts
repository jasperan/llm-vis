import type { Store, ViewState } from './types';

export function createStore(initial: ViewState): Store {
  let state = initial;
  const subs = new Set<(s: ViewState, prev: ViewState) => void>();
  return {
    get: () => state,
    set(patch) {
      const prev = state;
      state = { ...state, ...patch };
      for (const fn of subs) fn(state, prev);
    },
    subscribe(fn) {
      subs.add(fn);
      return () => subs.delete(fn);
    },
  };
}
