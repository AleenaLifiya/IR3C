"""
uq_data.py -- lazy, prefetched training-volume store.

IR3 kept all 1251 prepared volumes in RAM (~44 GB). On the shared unified-memory GB10 that
footprint now drives training into a host-side stall (24 s/step instead of 1.4 s, GPU idle,
one core in kernel time), measured 2026-09-19. This store yields the SAME arrays -- each
volume goes through the identical deterministic `comparisons.protocol.prepare` call -- but
keeps only a small LRU window in memory and loads the next batch's subjects in background
threads while the GPU works. It never touches the training RandomState, so the sample
stream (masks, order) is unchanged.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import threading


class VolumeStore:
    def __init__(self, files, prepare_one, capacity=48, workers=4):
        self.files = list(files)
        self.prepare_one = prepare_one
        self.capacity = int(capacity)
        self.cache = collections.OrderedDict()
        self.futures = {}
        self.lock = threading.Lock()
        self.pool = cf.ThreadPoolExecutor(max_workers=workers)
        self.n_loads = 0

    def __len__(self):
        return len(self.files)

    def _load(self, i):
        p = self.prepare_one(self.files[i])
        with self.lock:
            self.n_loads += 1
        return p

    def prefetch(self, idxs):
        with self.lock:
            for i in idxs:
                i = int(i)
                if i not in self.cache and i not in self.futures:
                    self.futures[i] = self.pool.submit(self._load, i)

    def __getitem__(self, i):
        i = int(i)
        with self.lock:
            if i in self.cache:
                self.cache.move_to_end(i)
                return self.cache[i]
            fut = self.futures.pop(i, None)
        p = fut.result() if fut is not None else self._load(i)
        with self.lock:
            self.cache[i] = p
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        return p
