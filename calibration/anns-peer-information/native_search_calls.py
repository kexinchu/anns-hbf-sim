"""Extract original search call boundaries in fixed 32-session prefixes of two public logs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = HERE.parents[1] / "build/anns-cross-feedback/native-search-traces"
HF = "https://huggingface.co/datasets"
SOURCES = {
    "tongyi": (
        f"{HF}/i-DeepSearch/observation-masking-eval-logs/resolve/19342195a5c5c9f8ae016cac6a388d937371df8e/"
        "BrowseComp-Plus/Tongyi-DeepResearch-30B-A3B-AgentIR/node_0_shard_0.jsonl",
        "b86b70fe67299ab74b3a8155a55f825c00fe1579fcd0d561bce071e1b92868cf"),
    "tevatron": (
        f"{HF}/Tevatron/browsecomp-plus-runs/resolve/3c2b136c6382d2f7d43587bbc0a77f68b024c339/"
        "qwen3-embed-8b/gpt5.jsonl",
        "1dcb527da5659cc3563d30dbfe4ffa444c1cdd667c14869014efb2a485325b28")
}
CODE = "https://github.com/i-DeepSearch/observation-masking/blob/d60fff4e7bcdea50ddccf8fc6e037e768ced65dd/"


def rows(name, cache):
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / f"{name}-first32.jsonl"
    url, expected = SOURCES[name]
    if not path.exists():
        with urlopen(url) as source:
            payload = b"".join(source.readline() for _ in range(32))
        assert sha256(payload).hexdigest() == expected
        path.write_bytes(payload)
    payload = path.read_bytes()
    assert sha256(payload).hexdigest() == expected
    out = list(map(json.loads, payload.splitlines()))
    assert len(out) == 32
    return out


def tongyi_groups(records):
    groups = []
    for ordinal, row in enumerate(records):
        messages = row["full_messages"]
        for i, message in enumerate(messages):
            calls = message.get("tool_calls") or []
            search = [c for c in calls if c["function"]["name"] == "browser.search"]
            if not search:
                continue
            assert search == calls and message["role"] == "assistant"
            child_ids = [c["id"] for c in calls]
            after = messages[i + 1 : i + 1 + len(calls)]
            assert all(m["role"] == "tool" for m in after)
            assert child_ids == [m["tool_call_id"] for m in after]
            kind = "singleton"
            if len(calls) > 1:
                # Original multiple calls are one-indexed. Expanding one query list inserts
                # a zero-indexed suffix into IDs in the persisted assistant and result messages.
                root, first = child_ids[0].rsplit("_", 1)
                assert first in {"0", "1"}
                assert child_ids == [f"{root}_{n+int(first)}" for n in range(len(calls))]
                kind = "one_list" if first == "0" else "multiple_calls"
            texts = []
            for c in calls:
                args = c["function"]["arguments"]
                query = (json.loads(args) if isinstance(args, str) else args)["query"]
                if isinstance(query, list):
                    assert len(query) == 1
                    query = query[0]
                assert isinstance(query, str) and query.strip()
                texts.append(query)
            groups.append(dict(ordinal=ordinal, qid=row["qid"], message_index=i,
                               width=len(calls), kind=kind, ids=child_ids, queries=texts))
    return groups


def counter(values):
    return dict(sorted(Counter(values).items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=HERE / "native-search-calls.json")
    args = parser.parse_args()
    a, b = [rows(key, args.cache) for key in SOURCES]
    groups = tongyi_groups(a)
    entries = [e for row in b for e in row["result"] if e["type"] == "tool_call"]
    assert all(e["tool_name"] == "search" and isinstance(json.loads(e["arguments"])["query"], str)
               for e in entries)
    summary = {
        "sample": "first 32 complete lines, without filtering, from each pinned JSONL",
        "sources_url_and_prefix_sha256": SOURCES,
        "driver": [CODE+"utils/tool_parsers.py#L97-L110", CODE+"deploy_agent.py#L492-L530",
                   CODE+"deploy_agent.py#L434-L456"],
        "tongyi": {
            "session_ids": [r["qid"] for r in a], "search_turns": len(groups),
            "query_strings": sum(g["width"] for g in groups),
            "distinct_casefolded_whitespace_normalized_query_strings":
                len({" ".join(q.casefold().split()) for g in groups for q in g["queries"]}),
            "within_turn_normalized_duplicates": sum(
                g["width"]-len({" ".join(q.casefold().split()) for q in g["queries"]}) for g in groups),
            "width_by_native_form": {kind: counter(g["width"] for g in groups if g["kind"] == kind)
                                     for kind in ["singleton", "one_list", "multiple_calls"]},
            "first_assistant_decision_by_native_form": {
                kind: sum(g["kind"] == kind and g["message_index"] == 2 for g in groups)
                for kind in ["singleton", "one_list", "multiple_calls"]},
            "sessions_with_a_multi_string_list": len({g["qid"] for g in groups if g["kind"] == "one_list"}),
            "sessions_with_multiple_searches_in_any_turn": len({g["qid"] for g in groups if g["width"] > 1}),
            "limitation": "readiness from one assistant message and matched tool replies; no physical simultaneous GPU execution or wall-clock arrival claim"
        },
        "tevatron": {"session_ids": [r["query_id"] for r in b],
                     "scalar_search_actions": len(entries), "per_recorded_action_width": {1: len(entries)},
                     "limitation": "flattened action stream; assistant co-readiness across separate actions unobserved"}
    }
    (args.cache / "tongyi-query-groups.jsonl").write_text("".join(json.dumps(g)+"\n" for g in groups))
    args.out.write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
