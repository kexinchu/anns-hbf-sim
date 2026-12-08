"""Future-information policies; selection only, hardware remains simulator-owned."""
from collections import Counter


def make_future_policy(query, vector_page, horizon=None, candidate_restricted=False):
    waves=query['demands']
    pagewaves=[list(dict.fromkeys(int(vector_page[v]) for v in w)) for w in waves]
    def policy(wi,pages,groups,state):
        stop=len(pagewaves) if horizon is None else wi+1+horizon
        future=list(dict.fromkeys(p for wave in pagewaves[wi+1:stop] for p in wave))
        if candidate_restricted:
            visible={p for g in groups for p in g}
            future=[p for p in future if p in visible]
        return future
    return policy


def relaxed_cold_lower_bound(query, vector_page, page_bank, config):
    """Unavoidable unique-page sense/channel work, with all precedence relaxed.

    Valid under initially cold per-query buffers and host cache, one-copy physical
    pages, and full-page transfer. Finite capacities, release times, link/bank
    coupling, and all but first-page dependency are relaxed. Not achievable.
    """
    pages={int(vector_page[v]) for w in query['demands'] for v in w}
    bc=Counter(int(page_bank[p]) if page_bank is not None else p%config.banks for p in pages)
    cc=Counter()
    for b,n in bc.items(): cc[b%config.channels]+=n
    sense=max(bc.values(),default=0)*config.sense_us
    transfer=max(cc.values(),default=0)*config.page_bytes/config.channel_bytes_per_us
    first=(config.sense_us+config.page_bytes/config.channel_bytes_per_us) if pages else 0.
    return dict(lower_bound_us=max(sense,transfer,first),bank_work_lb_us=sense,
                channel_work_lb_us=transfer,unique_pages=len(pages))
