"""
uq_mem.py -- memory hygiene for the unified-memory GB10 (CPU and GPU share 121 GB).

CUDA allocations cannot use memory held by the Linux page cache, so a large dataset read
(or the sha256 inventory) can make a tiny `.cuda()` fail. Two tools, neither of which
modifies any file:

  evict_page_cache(roots)  posix_fadvise(DONTNEED) on every file under `roots`
                           (drops clean cached pages; unprivileged; read-only open)
  reserve_gpu(gb)          allocate-and-free `gb` GB through the PyTorch caching allocator
                           BEFORE host memory is filled, so the training working set is
                           already mapped (no empty_cache() is called during training)
"""
import os


def evict_page_cache(roots):
    n = 0
    for root in roots:
        if os.path.isfile(root):
            walk = [(os.path.dirname(root), [], [os.path.basename(root)])]
        else:
            walk = os.walk(root)
        for dp, _, fs in walk:
            for f in fs:
                p = os.path.join(dp, f)
                try:
                    fd = os.open(p, os.O_RDONLY)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    n += 1
                finally:
                    os.close(fd)
    return n


def reserve_gpu(gb):
    import torch
    x = torch.empty(int(gb * (1 << 30)), dtype=torch.uint8, device="cuda")
    del x                        # stays reserved in the caching allocator
    return torch.cuda.memory_reserved() / 1e9
