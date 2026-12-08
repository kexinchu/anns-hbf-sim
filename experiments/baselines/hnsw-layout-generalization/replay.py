"""Cold-query HBF replay preserving the revealed HNSW expansion barriers.

Pages contain whole, fixed-size vector records. Bank buffers have FIFO replacement.
All consumers of a page within an expansion share one transfer. Full-page output
optionally populates a query-local LRU host cache. No later expansion is issued early.
Reported times are modeled HBF waits, excluding distance computation and host work.
"""
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass
import heapq
import math
import numpy as np


@dataclass(frozen=True)
class Config:
    vector_bytes: int = 2048
    page_bytes: int = 4096
    banks: int = 256
    channels: int = 16
    sense_us: float = 2.72
    channel_bytes_per_us: float = 24000.0
    slots: int = 2
    credits: int = 32
    output: str = 'full'
    host_cache_pages: int = 0

    def validate(self):
        assert 0 < self.vector_bytes <= self.page_bytes
        assert self.banks % self.channels == 0
        assert self.slots > 0 and self.credits > 0
        assert self.output in ('full', 'useful')
        assert not self.host_cache_pages or self.output == 'full'


def replay_query(query, vector_page, page_bank=None, config=Config()):
    config.validate()
    bank_of = (lambda page: int(page_bank[page])) if page_bank is not None else (lambda page: page % config.banks)
    buffers = [deque() for _ in range(config.banks)]
    host = OrderedDict()
    stats = dict(time_us=0.0, senses=0, sense_waves=0, waves=0,
                 page_outputs=0, output_bytes=0, bank_hits=0, host_hits=0,
                 compulsory_pages=0, vectors=0)
    ever_seen = set()
    for wave in query:
        if not len(wave):
            continue
        stats['waves'] += 1
        stats['vectors'] += len(wave)
        demand = defaultdict(set)
        for vector in wave:
            demand[int(vector_page[vector])].add(int(vector))
        stats['compulsory_pages'] += len(demand.keys() - ever_seen)
        ever_seen.update(demand)
        for page in list(demand):
            if page in host:
                stats['host_hits'] += 1
                host.move_to_end(page)
                del demand[page]
        if not demand:
            continue
        by_bank = defaultdict(list)
        amount = {}
        for page, vectors in demand.items():
            by_bank[bank_of(page)].append(page)
            amount[page] = config.page_bytes if config.output == 'full' else math.ceil(len(vectors) * config.vector_bytes / 64) * 64
        stats['page_outputs'] += len(demand)
        stats['output_bytes'] += sum(amount.values())
        active_by_channel = defaultdict(list)
        hits, misses = {}, {}
        protected = set()
        for bank, pages in by_bank.items():
            channel = bank % config.channels
            active_by_channel[channel].append(bank)
            hits[bank] = deque(p for p in pages if p in buffers[bank])
            misses[bank] = deque(p for p in pages if p not in buffers[bank])
            protected.update(hits[bank])
            stats['bank_hits'] += len(hits[bank])
        for banks in active_by_channel.values():
            banks.sort()
        events = []
        ready = defaultdict(deque)
        credits = [0] * config.channels
        sensing = set()
        transferring = set()
        before = stats['senses']

        def progress(channel, now):
            # Hits already present at the expansion boundary cannot be evicted
            # until their requested bytes have left the bank buffer.
            for bank in active_by_channel[channel]:
                while hits[bank] and credits[channel] < config.credits:
                    page = hits[bank].popleft()
                    credits[channel] += 1
                    ready[channel].append((bank, page))
            for bank in active_by_channel[channel]:
                if bank in sensing or not misses[bank] or credits[channel] >= config.credits:
                    continue
                if len(buffers[bank]) == config.slots:
                    if buffers[bank][0] in protected:
                        continue
                    buffers[bank].popleft()
                page = misses[bank].popleft()
                buffers[bank].append(page)
                protected.add(page)
                credits[channel] += 1
                sensing.add(bank)
                stats['senses'] += 1
                heapq.heappush(events, (now + config.sense_us, 0, bank, page))
            if channel not in transferring and ready[channel]:
                bank, page = ready[channel].popleft()
                transferring.add(channel)
                heapq.heappush(events, (now + amount[page] / config.channel_bytes_per_us, 1, bank, page))

        for channel in active_by_channel:
            progress(channel, 0.0)
        end = 0.0
        while events:
            now, kind, bank, page = heapq.heappop(events)
            channel = bank % config.channels
            if kind == 0:
                sensing.remove(bank)
                ready[channel].append((bank, page))
            else:
                transferring.remove(channel)
                protected.remove(page)
                credits[channel] -= 1
                if config.host_cache_pages:
                    host[page] = None
                    host.move_to_end(page)
                    if config.host_cache_pages > 0 and len(host) > config.host_cache_pages:
                        host.popitem(last=False)
            progress(channel, now)
            end = now
        assert not protected and not sensing
        assert all(not hits[b] and not misses[b] for b in by_bank)
        assert not any(credits)
        stats['time_us'] += end
        stats['sense_waves'] += stats['senses'] > before
    return stats


def replay(traces, vector_page, page_bank=None, config=Config()):
    return [replay_query(q, vector_page, page_bank, config) for q in traces]


def summarize(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]} | {
        'queries': len(rows),
        'p50_us': float(np.quantile([r['time_us'] for r in rows], .5)),
        'p95_us': float(np.quantile([r['time_us'] for r in rows], .95)),
        'p99_us': float(np.quantile([r['time_us'] for r in rows], .99)),
    }


def relaxed_latency_lower(query, config=Config()):
    """Necessary prefix pairing bound, allowing private layouts and perfect residency.

    A sense-free expansion needs all its first-touch vectors to have been brought
    in by earlier vectors. A page fits p vectors, so free-vector count <= (p-1)
    times paid-vector count at every prefix. This DP maximizes free expansions.
    It relaxes shared layouts, finite banks, occupancy, and all transfer times.
    """
    per_page = config.page_bytes // config.vector_bytes
    best = {0: 0}
    seen = 0
    waves = 0
    for wave in query:
        size = len(wave)
        if not size:
            continue
        waves += 1
        seen += size
        updates = best.copy()
        for free_waves, free_vectors in best.items():
            count = free_vectors + size
            if per_page * count <= (per_page - 1) * seen:
                updates[free_waves + 1] = min(updates.get(free_waves + 1, math.inf), count)
        best = updates
    paid = waves - max(best)
    return paid * config.sense_us
