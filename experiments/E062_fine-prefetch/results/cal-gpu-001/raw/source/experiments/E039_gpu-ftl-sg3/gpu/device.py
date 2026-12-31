"""GPU-resident B64 producer. All launch shapes are compile-time upper bounds."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
N = 256
H = 111727
ACTIVE = 64*(93+38)
G = 524288
TILES = 16384
CELLS = (ACTIVE+63)//64
BELLS = G//256
U = np.uint32
I = np.int32


def blocks(n):
    return (n+N-1)//N


class Front:
    """plan and publish enqueue only. Caller owns slot lifetime and stream."""
    def __init__(self, cp, inputs_path, *, external_slots=False):
        self.cp = cp
        self.memory = {}
        self.external_slots = external_slots
        self.ties = None
        with np.load(inputs_path) as data:
            for name in ('rank', 'start', 'sizes', 'ties'):
                if name == "ties" and name not in data:
                    continue
                arr = cp.asarray(np.ascontiguousarray(data[name]))
                setattr(self, name, arr)
                self.memory[name] = arr.nbytes
        if (self.rank.shape != (32, 64, 224) or
                (self.ties is not None and (self.ties.shape != (32, 2, TILES) or self.ties.dtype != "u1")) or
                self.start.shape != self.sizes.shape or self.start.shape != (2*H,) or
                self.start.dtype != '<i4' or self.rank.dtype != '<i4' or
                self.sizes.dtype != '<i4'):
            raise ValueError('invalid route or directory data')
        code = '\n'.join((ROOT / 'src' / name).read_text() for name in ('gpu_ftl.hpp', 'gpu_ftl.cu'))
        self.mod = cp.RawModule(code=code, options=('-std=c++17',))
        self.kernel = {k: self.mod.get_function(k) for k in (
            'mark count_heads sum_heads compact count_tiles sum_tiles fragment '
            'bucket_counts wave_offsets scatter scan_lengths expand_sq publish_sq '
            'slot_open slot_commit issue_fixture return_fixture drain_fixture commit_fixture '
            'score_begin score_done clock_mark'
        ).split()}
        for k in self.kernel.values():
            k.compile()

        def alloc(name, shape, dtype='u4'):
            a = cp.zeros(shape, dtype)
            self.memory[name] = a.nbytes
            return a
        self.err = alloc('error', 1)
        self.slots = alloc('slots', (2, 5))
        self.owner = alloc('owner', 2*H, 'u8')
        self.local = alloc('head_prefix', (2*H, 2))
        self.blocks = alloc('head_blocks', (blocks(2*H), 2))
        self.summary = alloc('head_summary', 2)
        self.src = alloc('active', (ACTIVE, 4), 'i4')
        self.cell = alloc('tile_prefix', ACTIVE)
        self.cell_blocks = alloc('tile_blocks', blocks(ACTIVE))
        self.fragments = alloc('fragments', (TILES, 4), 'i4')
        self.tags = alloc('tags', (TILES, 2))
        self.hist = alloc('hist', 200*CELLS)
        self.base = alloc('base', 200*CELLS)
        self.total = alloc('total', 200)
        self.addr = alloc('wave_offsets', 512*200)
        self.header = [alloc(f'header{j}', 2) for j in range(2)]
        self.ranges = [alloc(f'ranges{j}', (TILES, 4), 'i4') for j in range(2)]
        self.offsets = [alloc(f'offsets{j}', TILES) for j in range(2)]
        self.sq = [alloc(f'sq{j}', (G, 4)) for j in range(2)]
        self.door = [alloc(f'door{j}', (BELLS, 2)) for j in range(2)]

    def launch(self, name, count, *args, threads=N):
        self.kernel[name]((count,), (threads,), args)

    def plan(self, b, frozen=True, staged=False):
        """From 64x224 route to two descriptor lists. Only control reads counts."""
        if frozen and self.ties is None:
            raise ValueError('frozen mode requires within-cell replay ordinals')
        self.owner.fill(0)
        self.launch('mark', blocks(64*93), self.rank[b], self.owner, self.err)
        self.launch('count_heads', blocks(2*H), self.owner, self.sizes, self.local, self.blocks)
        self.launch('sum_heads', 1, self.blocks, self.summary, self.err, threads=1024)
        if staged:
            # The ablation deliberately retains the old mid-batch synchronization.
            n, pages = map(int, self.summary.get())
            if not 0 < n <= ACTIVE or not G < pages <= 2*G:
                raise ValueError('invalid staged counts')
            src = self.cp.empty((n, 4), 'i4')
        else:
            src = self.src
        self.launch('compact', blocks(2*H), self.owner, self.start, self.sizes,
                    self.local, self.blocks, src, self.err)
        for j in range(2):
            self.hist.fill(0)
            self.ranges[j].fill(0)
            self.launch('count_tiles', blocks(ACTIVE), src, self.summary, I(j), self.cell, self.cell_blocks, self.err)
            self.launch('sum_tiles', 1, self.cell_blocks, self.summary, I(j), self.header[j], self.err)
            self.launch('fragment', blocks(ACTIVE), src, self.summary, I(j), self.cell, self.cell_blocks,
                        self.ties[b, j] if frozen else np.uint64(0), I(frozen), self.fragments, self.tags, self.hist, self.err)
            self.launch('bucket_counts', 200, self.hist, self.base, self.total, self.err)
            self.launch('wave_offsets', 512, self.total, self.addr)
            self.launch('scatter', blocks(TILES), self.fragments, self.tags, self.hist, self.base,
                        self.addr, self.header[j], self.ranges[j], self.err)
            self.launch('scan_lengths', 1, self.ranges[j], self.header[j], self.offsets[j], self.err, threads=1024)

    def publish(self, j, epoch):
        """Publish one slot. Reader must acquire this generation on each bell."""
        if j not in (0, 1) or epoch <= 0 or epoch > 0xffffffff or (epoch-1)%2 != j:
            raise ValueError('invalid epoch')
        if not self.external_slots:
            self.launch('slot_open', 1, self.slots[j], self.header[j], U(epoch), self.err, threads=1)
        self.launch('expand_sq', blocks(TILES*32), self.ranges[j], self.offsets[j],
                    self.header[j], U(epoch), self.sq[j], self.err)
        self.launch('publish_sq', blocks(BELLS), self.header[j], U(epoch), self.door[j], self.err)
        if not self.external_slots:
            self.launch('slot_commit', 1, self.slots[j], self.header[j], self.err, threads=1)

    def score_begin(self, j, epoch):
        self.launch('score_begin', 1, self.slots[j], U(epoch), self.err, threads=1)

    def score_done(self, j, epoch):
        self.launch('score_done', 1, self.slots[j], U(epoch), self.err, threads=1)
