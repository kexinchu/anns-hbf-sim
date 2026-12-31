def prep(self,start,p):
    t = now()
    self.gq.set(self.queries[start : start + BATCH])
    dc = self.norm[None, :] - 2 * ((self.gq @ self.rot) @ self.cent.T)
    probed = cp.argpartition(dc, p - 1, axis=1)[:, :p].get()
    unique, inv = np.unique(probed.reshape(-1), return_inverse=True)
    mask = np.zeros(len(unique), "i4")
    np.bitwise_or.at(mask, inv, np.repeat(1 << np.arange(BATCH), p))
    starts = self.starts[unique]
    npage = self.pages[unique]
    lengths = self.sizes[unique]
    # Reorder by physical cluster and share each selected cluster within B4.
    offsets = np.r_[0, np.cumsum(npage)]
    meta = np.column_stack((starts * 4, lengths, mask, 4 * offsets[:-1])).astype(
        "i4"
    )
    groups = []
    lo = 0
    while lo < len(unique):
        hi = int(
            np.searchsorted(offsets, offsets[lo] + GROUP_PAGES, side="right") - 1
        )
        assert hi > lo
        meta[lo:hi, 3] -= I32(4 * offsets[lo])
        groups.append(
            (lo, hi, int(lengths[lo:hi].max()), int(offsets[hi] - offsets[lo]))
        )
        lo = hi
    self.meta[: len(unique)].set(meta)
    self.sync()
    pre = (now() - t) / 1e6
    return pre,probed,unique,meta,groups
def score(self,buf,lo,hi,max_rows):
    compute=[]
    t = now()
    group_meta = self.meta[lo:hi]
    self.score(
        ((max_rows + 7) // 8, hi - lo),
        (256,),
        (buf, self.gq, group_meta, I32(self.capacity), self.distance),
    )
    self.top(
        (hi - lo, BATCH),
        (32,),
        (
            self.distance,
            self.labels,
            group_meta,
            I32(self.capacity),
            I32(hi - lo),
            I32(lo),
            I32(self.partial_d.shape[1]),
            np.bool_(False),
            self.partial_d,
            self.partial_i,
        ),
    )
    self.sync()
    compute.append((now() - t) / 1e6)
    return compute[0]
def reduce(self,unique):
    t = now()
    self.top(
        (1, BATCH),
        (32,),
        (
            self.partial_d,
            self.partial_i,
            self.meta,
            I32(self.partial_d.shape[1]),
            I32(len(unique)),
            I32(0),
            I32(10),
            np.bool_(True),
            self.out_d,
            self.out_i,
        ),
    )
    answer = self.out_i.get()
    post = (now() - t) / 1e6
    return post,answer
