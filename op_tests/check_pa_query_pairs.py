"""Validate a causal packed query pair against two GOLDEN decode calls.

The first query attends L-1 tokens; the second attends L. The arithmetic and
reduction geometry are retained, including partition-boundary behavior. This is
an attention primitive test, not full-model speculative verification acceptance.
"""

import argparse
import json
import os
import statistics
from functools import partial
from itertools import pairwise
from pathlib import Path

import torch

from aiter import paged_attention_ragged


def capture(work):
    for _ in range(3):
        work()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        work()
    return graph


def measure(graph):
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(20):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 20)
    return statistics.median(times)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["QKV_VERSION"] = "GOLDEN"
    rows = []
    shapes = [
        (1, 2),
        (24, 255),
        (24, 256),
        (24, 257),
        (24, 258),
        (24, 4097),
        (24, 32769),
        (24, 98305),
        (24, 262145),
        (1, 524288),
    ]
    heads, kv_heads, dim, partitions = 24, 4, 128, 2048
    for batch, length in shapes:
        for seed in (1, 2):
            torch.manual_seed(seed)
            lengths = [max(2, length - i * 17) for i in range(batch)]
            ptr = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(
                0, dtype=torch.int32
            )
            indices = torch.randperm(sum(lengths), device="cuda", dtype=torch.int32)
            short_ptr = ptr - torch.arange(batch + 1, device="cuda", dtype=torch.int32)
            offsets = [0]
            for n in lengths:
                offsets.append(offsets[-1] + n)
            short_indices = torch.cat(
                [
                    indices[a : b - 1]
                    for a, b in pairwise(offsets)
                ]
            )
            k = torch.randn(
                sum(lengths), 1, kv_heads, dim, device="cuda", dtype=torch.bfloat16
            )
            v = torch.randn_like(k)
            q = torch.randn(batch, 2, heads, dim, device="cuda", dtype=torch.bfloat16)
            q.mul_(0.25 if seed == 1 else 4)
            packed_q = (
                q.view(batch, 2, kv_heads, heads // kv_heads, dim)
                .permute(0, 2, 1, 3, 4)
                .reshape(batch, 2 * heads, dim)
            )
            workspace = torch.empty(
                batch * 2 * heads * partitions * (dim * 4 + 8),
                device="cuda",
                dtype=torch.uint8,
            )
            scale = torch.ones(1, device="cuda")
            last = torch.ones(batch, device="cuda", dtype=torch.int32)
            out = [
                torch.empty(batch, heads, dim, device="cuda", dtype=torch.bfloat16)
                for _ in range(2)
            ]
            packed_out = torch.empty_like(packed_q)
            kwargs = {
                "workspace_buffer": workspace,
                "key_cache": k,
                "value_cache": v,
                "scale": dim**-0.5,
                "kv_indptr": ptr,
                "kv_page_indices": indices,
                "kv_last_page_lens": last,
                "block_size": 1,
                "max_num_partitions": partitions,
                "alibi_slopes": None,
                "kv_cache_dtype": "auto",
                "kv_cache_layout": "NHD",
                "logits_soft_cap": 0.0,
                "k_scale": scale,
                "v_scale": scale,
                "partition_size": 256,
            }
            singles = [
                partial(
                    paged_attention_ragged,
                    out[0],
                    query=q[:, 0],
                    **(
                        kwargs
                        | {"kv_indptr": short_ptr, "kv_page_indices": short_indices}
                    ),
                ),
                partial(paged_attention_ragged, out[1], query=q[:, 1], **kwargs),
            ]
            paired = partial(
                paged_attention_ragged,
                packed_out,
                query=packed_q,
                query_pairs=True,
                **kwargs,
            )

            def sequential(works=singles):
                for work in works:
                    work()

            os.environ["QKV_VERSION"] = "GOLDEN"
            baseline_graph = capture(sequential)
            candidate_graph = capture(paired)

            def compare(outputs=out, packed=packed_out, b=batch):
                expected = torch.stack(outputs, dim=1)
                actual = (
                    packed.view(b, kv_heads, 2, heads // kv_heads, dim)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(b, 2, heads, dim)
                )
                return {
                    "byte_identical": torch.equal(
                        expected.view(torch.uint8), actual.view(torch.uint8)
                    ),
                    "different_values": int(torch.count_nonzero(expected != actual)),
                    "max_abs": float((expected.float() - actual.float()).abs().max()),
                    "finite": bool(torch.isfinite(actual).all()),
                }

            comparison = compare()
            timings = {"sequential": [], "paired": []}
            for label, graph in (
                ("sequential", baseline_graph),
                ("paired", candidate_graph),
                ("paired", candidate_graph),
                ("sequential", baseline_graph),
            ):
                timings[label].append(measure(graph))
            q.neg_()
            packed_q.neg_()
            baseline_graph.replay()
            candidate_graph.replay()
            torch.cuda.synchronize()
            changed = compare()
            first_before = out[0].clone()
            last_slots = indices[ptr[1:].long() - 1].long()
            v[last_slots] += 8
            baseline_graph.replay()
            candidate_graph.replay()
            torch.cuda.synchronize()
            tail_changed = compare()
            earlier_unchanged = torch.equal(
                first_before.view(torch.uint8), out[0].view(torch.uint8)
            )
            row = {
                "batch": batch,
                "length": length,
                "seed": seed,
                "comparison": comparison,
                "changed_query_comparison": changed,
                "tail_update_comparison": tail_changed,
                "earlier_query_unchanged": earlier_unchanged,
                "milliseconds": timings,
                "speedup": statistics.mean(timings["sequential"])
                / statistics.mean(timings["paired"]),
            }
            rows.append(row)
            (args.output / "results.json").write_text(json.dumps(rows, indent=2))
            print(json.dumps(row), flush=True)
            del (
                baseline_graph,
                candidate_graph,
                graph,
                sequential,
                singles,
                paired,
                compare,
                kwargs,
            )
            del k, v, q, packed_q, out, packed_out, workspace
    if not all(
        r[key]["byte_identical"] and r[key]["finite"]
        for r in rows
        for key in ("comparison", "changed_query_comparison", "tail_update_comparison")
    ):
        raise RuntimeError("Causal query pairs do not preserve exact attention outputs")
    if not all(r["earlier_query_unchanged"] for r in rows):
        raise RuntimeError("A future KV update affected an earlier query")


if __name__ == "__main__":
    main()
