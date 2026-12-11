"""Compare an opt-in launch/cache policy with GOLDEN arithmetic, bit for bit.

This is an experiment gate, including replay after changing graph inputs. It
does not replace model-level validation against an unchanged AITER revision.
"""

import argparse
import json
import os
import statistics
from functools import partial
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
    values = []
    for _ in range(5):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(20):
            graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / 20)
    return statistics.median(values)


def same_bits(a, b):
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("STRIDED", "STREAMING", "HEADS_FIRST"), default="STRIDED")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for dtype in (torch.bfloat16, torch.float16):
        for batch, length in [
            (1, 256),
            (24, 256),
            (24, 4096),
            (24, 32768),
            (24, 32769),
            (24, 98304),
            (24, 131072),
            (24, 131073),
            (24, 262144),
            (1, 524288),
        ]:
            for page_size in (1, 16):
                for seed in (1, 2):
                    torch.manual_seed(seed)
                    lengths = [max(1, length - i * 17) for i in range(batch)]
                    counts = [(n + page_size - 1) // page_size for n in lengths]
                    ptr = torch.tensor([0, *counts], device="cuda", dtype=torch.int32)
                    ptr = ptr.cumsum(0, dtype=torch.int32)
                    indices = torch.randperm(
                        sum(counts), device="cuda", dtype=torch.int32
                    )
                    last = torch.tensor(
                        [(n - 1) % page_size + 1 for n in lengths],
                        device="cuda",
                        dtype=torch.int32,
                    )
                    k = torch.randn(
                        sum(counts), page_size, 4, 128, device="cuda", dtype=dtype
                    )
                    v = torch.randn_like(k)
                    q = torch.randn(batch, 32, 128, device="cuda", dtype=dtype)[:, :24]
                    q.mul_(0.25 if seed == 1 else 4.0)
                    scale = torch.ones(1, device="cuda")
                    workspace = torch.empty(
                        batch * 24 * 2048 * (128 * 4 + 8),
                        device="cuda",
                        dtype=torch.uint8,
                    )
                    outputs, graphs, times = {}, {}, {}
                    for version in ("GOLDEN", args.variant):
                        os.environ["QKV_VERSION"] = version
                        out = torch.empty(batch, 24, 128, device="cuda", dtype=dtype)
                        work = partial(
                            paged_attention_ragged,
                            out,
                            workspace,
                            q,
                            k,
                            v,
                            128**-0.5,
                            ptr,
                            indices,
                            last,
                            page_size,
                            2048,
                            None,
                            "auto",
                            "NHD",
                            0.0,
                            scale,
                            scale,
                            None,
                            256,
                        )
                        graphs[version] = capture(work)
                        outputs[version] = out
                    abba = [measure(graphs[v]) for v in
                            ("GOLDEN", args.variant, args.variant, "GOLDEN")]
                    times = {"GOLDEN": (abba[0] + abba[3]) / 2,
                             args.variant: (abba[1] + abba[2]) / 2}
                    exact = same_bits(outputs["GOLDEN"], outputs[args.variant])
                    finite = all(
                        bool(torch.isfinite(x).all()) for x in outputs.values()
                    )
                    # Both captured graphs must read new inputs on replay.
                    q.copy_(torch.randn_like(q))
                    for graph in graphs.values():
                        graph.replay()
                    torch.cuda.synchronize()
                    changed_exact = same_bits(outputs["GOLDEN"], outputs[args.variant])
                    finite &= all(
                        bool(torch.isfinite(x).all()) for x in outputs.values()
                    )
                    row = {
                        "variant": args.variant,
                        "dtype": str(dtype),
                        "batch": batch,
                        "length": length,
                        "page_size": page_size,
                        "seed": seed,
                        "finite": finite,
                        "byte_identical": exact,
                        "changed_input_identical": changed_exact,
                        "median_ms": times,
                        "abba_ms": abba,
                        "speedup": times["GOLDEN"] / times[args.variant],
                    }
                    rows.append(row)
                    (args.output / "results.json").write_text(
                        json.dumps(rows, indent=2)
                    )
                    print(json.dumps(row), flush=True)
                    del work, graphs, graph, outputs, out, q, k, v, workspace
    if not all(
        r["finite"] and r["byte_identical"] and r["changed_input_identical"]
        for r in rows
    ):
        raise RuntimeError(f"{args.variant} attention fails exact-output acceptance")


if __name__ == "__main__":
    main()
