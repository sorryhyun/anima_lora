"""Host-pinned activation offloading for compiled MOSS transformer blocks.

Moves saved-for-backward tensors of the first ``n_blocks`` compiled blocks to
page-locked host RAM during forward and prefetches them back one block ahead
during backward into a fixed ring of GPU staging slots. Bit-identical to an
un-offloaded run at the SAME ``activation_memory_budget``; allows raising
``activation_memory_budget`` (e.g. 0.35 -> 0.6) on 16 GB cards without hitting
the WDDM VRAM ceiling (changing the budget itself changes the Inductor partition).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time

import psutil
import torch

MIN_BYTES = 1 << 20
DEFAULT_RAM_HEADROOM_GB = 4.0


def _check_host_ram(additional_bytes: int, headroom_gb: float = DEFAULT_RAM_HEADROOM_GB) -> None:
    """Refuse pinning more host memory if available RAM would drop below ``headroom_gb``."""
    avail = psutil.virtual_memory().available
    headroom = int(headroom_gb * (1024**3))
    if avail - additional_bytes < headroom:
        raise RuntimeError(
            f"act_offload: refusing to pin +{additional_bytes / 1024**3:.2f} GiB "
            f"(available host RAM {avail / 1024**3:.2f} GiB, required headroom "
            f"{headroom_gb:.1f} GiB). Reduce --act_offload_blocks or --activation_memory_budget."
        )


class ActOffload:
    def __init__(
        self,
        n_blocks: int,
        device: torch.device,
        n_slots: int = 3,
        lag: int = 2,
        ram_headroom_gb: float = DEFAULT_RAM_HEADROOM_GB,
    ) -> None:
        self.n = int(n_blocks)
        self.device = torch.device(device)
        self.lag = int(lag)
        self.ram_headroom_gb = float(ram_headroom_gb)
        self.host: list = [None] * self.n
        self.used: list[int] = [0] * self.n
        self.meta: list = [[] for _ in range(self.n)]
        self.inflight: dict = {}
        self.slots: list = [None] * n_slots
        self.last_use: list = [None] * n_slots
        self.out = torch.Stream(device=self.device)
        self.back = torch.Stream(device=self.device)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.reset()
        self.bytes = 0
        self.peak_host_bytes = 0
        self.wait_fwd = 0.0
        self.wait_bwd = 0.0
        self.cold = 0
        self._closed = False
        self._wrapped: list = []

    def reset(self) -> None:
        self.current = self.loading = -1
        self.active = self.loading_slot = 0
        self.pending = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for block, orig_fn in self._wrapped:
            block.forward = orig_fn
        self._wrapped.clear()
        if self.pending is not None:
            try:
                self.pending.result()
            except Exception:
                pass
            self.pending = None
        try:
            self.drain(self.n)
        finally:
            self.pool.shutdown(wait=True)
            self.host.clear()
            self.used.clear()
            self.slots.clear()
            self.last_use.clear()

    def _pinned_bytes(self) -> int:
        return sum(h.numel() for h in self.host if torch.is_tensor(h))

    def drain(self, upto: int) -> None:
        for b in [b for b in self.inflight if b <= upto]:
            t = time.perf_counter()
            self.inflight[b][0].synchronize()
            self.wait_fwd += time.perf_counter() - t
            self.inflight.pop(b)[1].clear()

    def forward(self, i: int, fn, x, rope, *args, _block=None, **kw):
        if not torch.is_grad_enabled():
            return fn(x, rope, *args, **kw)
        if i == 0:
            self.reset()
        self.drain(i - self.lag)
        if i >= self.n:
            return fn(x, rope, *args, **kw)
        skip = {rope.data_ptr()}
        skip_storages = (
            {p.untyped_storage().data_ptr() for p in _block.parameters()}
            if _block is not None and hasattr(_block, "parameters")
            else set()
        )
        spans, seen, meta = [], {}, []
        state = {"off": 0}

        def pack(t):
            st = t.untyped_storage()
            if (
                t.device.type != self.device.type
                or st.nbytes() < MIN_BYTES
                or t.data_ptr() in skip
                or st.data_ptr() in skip_storages
                or isinstance(t, torch.nn.Parameter)
                or t.dtype == torch.int8
            ):
                return t
            if st.data_ptr() not in seen:
                seen[st.data_ptr()] = state["off"]
                raw = torch.empty(0, dtype=torch.uint8, device=t.device).set_(st)
                spans.append((state["off"], raw))
                state["off"] += -(-st.nbytes() // 4096) * 4096
            meta.append(
                (seen[st.data_ptr()], t.dtype, t.shape, t.stride(), t.storage_offset())
            )
            return (i, len(meta) - 1)

        def unpack(h):
            return h if torch.is_tensor(h) else self.get(*h)

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            y = fn(x, rope, *args, **kw)
        total = state["off"]
        self.used[i] = total
        if spans:
            if not torch.is_tensor(self.host[i]) or self.host[i].numel() < total:
                # Ensure any prior async D2H/H2D on block i finished before replacing host[i].
                if i in self.inflight:
                    self.drain(i)
                # Guard the full new allocation since the prior buffer stays alive until replaced.
                _check_host_ram(total, self.ram_headroom_gb)
                self.host[i] = torch.empty(total, dtype=torch.uint8, pin_memory=True)
                self.peak_host_bytes = max(self.peak_host_bytes, self._pinned_bytes())
            self.meta[i] = meta
            done = torch.Event(device=self.device)
            done.record()
            with torch.cuda.stream(self.out):
                done.wait(self.out)
                for off, raw in spans:
                    self.host[i][off : off + raw.numel()].copy_(raw, non_blocking=True)
                ev = torch.Event(device=self.device)
                ev.record(self.out)
            self.inflight[i] = (ev, spans)
            self.bytes += total
        return y

    def _copy(self, block: int, slot: int) -> None:
        if self.last_use[slot] is not None:
            self.last_use[slot].synchronize()
        if block in self.inflight:
            self.inflight[block][0].synchronize()
        nbytes = self.used[block]
        if nbytes <= 0 or not torch.is_tensor(self.host[block]):
            return
        src = self.host[block][:nbytes]
        with torch.cuda.stream(self.back):
            self.slots[slot][:nbytes].copy_(src, non_blocking=True)
        self.back.synchronize()

    def _enter(self, block: int) -> None:
        t = time.perf_counter()
        size = max(self.used, default=0)
        if self.pending is not None:
            self.pending.result()
            self.pending = None
        if any(buf is None or buf.numel() < size for buf in self.slots):
            # Drain all in-flight slot uses before reallocating the staging ring.
            for ev in self.last_use:
                if ev is not None:
                    ev.synchronize()
            self.slots = [
                torch.empty(size, dtype=torch.uint8, device=self.device)
                for _ in self.slots
            ]
            # Fresh slots may reuse memory still referenced by default-stream ops.
            torch.cuda.current_stream().synchronize()
            self.loading = -1
        prev = self.active
        ev = torch.Event(device=self.device)
        ev.record()
        self.last_use[prev] = ev
        if block == self.loading:
            target = self.loading_slot
        else:
            self.cold += 1
            target = (prev + 1) % len(self.slots)
            self._copy(block, target)
        self.inflight.pop(block, None)
        self.current, self.active, self.loading = block, target, -1
        self.start(block - 1, prev)
        self.wait_bwd += time.perf_counter() - t

    def start(self, block: int, avoid: int) -> None:
        while block >= 0 and (self.used[block] <= 0 or not torch.is_tensor(self.host[block])):
            block -= 1
        if block < 0:
            return
        spare = next(
            s for s in range(len(self.slots)) if s not in (self.active, avoid)
        )
        self.loading, self.loading_slot = block, spare
        self.pending = self.pool.submit(self._copy, block, spare)

    def get(self, block: int, k: int) -> torch.Tensor:
        if block != self.current:
            self._enter(block)
        off, dtype, shape, stride, start = self.meta[block][k]
        return (
            self.slots[self.active][off:]
            .view(dtype)
            .as_strided(shape, stride, off // dtype.itemsize + start)
        )


def attach_act_offload(blocks, n_blocks: int, device: torch.device) -> ActOffload:
    """Wrap each block's ``forward`` with ``ActOffload`` for the first ``n_blocks`` blocks."""
    n = min(max(0, int(n_blocks)), len(blocks))
    off = ActOffload(n, device)
    for i, block in enumerate(blocks):
        fn = block.forward
        off._wrapped.append((block, fn))
        block.forward = (
            lambda x, rope, *ar, _fn=fn, _i=i, _blk=block, **kw: off.forward(
                _i, _fn, x, rope, *ar, _block=_blk, **kw
            )
        )
    return off
