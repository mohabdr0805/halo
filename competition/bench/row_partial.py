"""The points of a reference row run that finished, from the kit's recordings.

The full row on 8 H200 was preempted on Modal after 5 of its 12 points, and the kit only
writes result.json at the end of a run, so ``compare.py report`` has nothing to read. This
reads each finished launch's ``recording.json`` in the kit's layout
(``<results>/<seq>x<batch>/<side>-<n>/recording.json``) and prints every run, the median
per side, their ratio, the peak memory and the last loss.

Run : python competition/bench/row_partial.py <results dir of the row>
"""

import json
import math
import statistics
import sys
from pathlib import Path


def say(line=""):
    sys.stdout.write(line + "\n")


def runs(point: Path, side: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(point.glob(f"{side}-[0-9]*/recording.json"))]


def main() -> int:
    root = Path(sys.argv[1])
    ratios = []
    say("point      side  tokens/s/GPU per run          median  reserved GiB  last loss")
    for point in sorted(
        (p for p in root.iterdir() if p.is_dir() and "x" in p.name),
        key=lambda p: tuple(int(x) for x in p.name.split("x")),
    ):
        sides = {side: runs(point, side) for side in ("base", "head")}
        if not all(sides.values()):
            continue
        medians = {}
        for side, recs in sides.items():
            rates = [r["tokens_per_second_per_gpu"] for r in recs]
            medians[side] = statistics.median(rates)
            mem = max(r["peak_mem_reserved_gib"] for r in recs)
            loss = statistics.median(r["losses"][-1] for r in recs)
            say(
                f"{point.name:<10} {side:<5} {', '.join(f'{x:,.0f}' for x in rates):<28} {medians[side]:>7,.0f}"
                f"  {mem:>12.1f}  {loss:.4f}"
            )
        ratios.append(medians["head"] / medians["base"])
        say(f"{'':<10} head / base {ratios[-1]:.3f}")
    recs = [json.loads(p.read_text()) for p in root.glob("*/head-*/recording.json")]
    commits = {r["halo_commit"][:8] for r in recs if r["halo_commit"]}
    gpus = {f"{r['world_size']} x {r['gpu_name']}" for r in recs}
    say()
    say(
        f"{len(ratios)} points, geometric mean of head / base {math.exp(sum(map(math.log, ratios)) / len(ratios)):.3f}"
    )
    say(f"head {', '.join(sorted(commits))}, {', '.join(sorted(gpus))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
