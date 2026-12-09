"""Fit one shared two-vectors/page layout to seven queries and replay the eighth."""
import json

from hns_layout import HERE, color, fifo_senses, optimum_pairing, trace_queries


def evaluate(n, traces):
    default_pages = [vector // 2 for vector in range(n)]
    rows = []
    for held_out, query in enumerate(traces):
        train = [waves for i, waves in enumerate(traces) if i != held_out]
        pairs, train_minimum = optimum_pairing(n, train)
        learned_pages = color(n, pairs, train)
        assert fifo_senses(train, learned_pages) == train_minimum
        exposed_vectors = {i for waves in train for wave in waves for i in wave}
        held_ids = {i for wave in query for i in wave}
        rows.append({
            "query": held_out,
            "visits": len(held_ids),
            "seen_in_train": len(held_ids & exposed_vectors),
            "original": fifo_senses([query], default_pages),
            "shared_fit_on_seven": fifo_senses([query], learned_pages),
        })
    fields = ("visits", "seen_in_train", "original", "shared_fit_on_seven")
    return {"rows": rows, "totals": {key: sum(row[key] for row in rows) for key in fields}}


if __name__ == "__main__":
    result = evaluate(*trace_queries())
    (HERE / "hns_loo_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
