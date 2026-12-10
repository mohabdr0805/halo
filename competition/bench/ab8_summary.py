"""Summary of the 8-GPU A/B: one kit launch per line, trees alternated in one container.

Reads the ``== <tree> (<commit>) <point>`` headers and the kit's ``REFERENCE_RESULT`` lines
from a session log (or from this script's own output) and prints the runs, the mean per tree
and the ratios between neighbouring trees.

Run : python competition/bench/ab8_summary.py <log>
"""

import re
import sys
from collections import defaultdict

HEAD = re.compile(r"^== (\S+) \(([0-9a-f]{8})\) (\d+x\d+)")
FIELD = re.compile(r'"(point|rate|peak_mem_allocated_gib|peak_mem_reserved_gib|step1_loss|last_loss)":"?([0-9.x]+)')

# What each tree adds to the one before it.
TREES = [
    ("db5cca3f", "base"),
    ("d595e37b", "submission head on Dec 5"),
    ("2c7edbed", "+ group projection, loss on the trained positions, relu2 mask"),
    ("d6b5a02c", "+ dG/dA kernel, router backward on the picked experts"),
    ("b4dc7140", "+ padded receive kept on the wire"),
    ("4a8b9bf2", "+ optimizer: 48 registers, divide in the step, grouped norm"),
]
ENV = {"work+ov": "HALO_EP_SHARED_OVERLAP=1"}


def say(line=""):
    sys.stdout.write(line + "\n")


def read(path):
    runs, cur = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    for line in lines:
        m = HEAD.match(line)
        if m:
            cur = m.groups()
        elif line.startswith("REFERENCE_RESULT ") and cur:
            # the session log cuts these lines at 600 characters, so read the fields by name
            text = line.rstrip()
            r = {k: (float(v) if k != "point" else v) for k, v in FIELD.findall(text)}
            assert r["point"] == cur[2]
            runs.append((cur[0], cur[1], r, text))
            cur = None
    return runs


def label(name, commit):
    return f"{commit}+ov" if name in ENV else commit


def main(path):
    runs = read(path)
    by = defaultdict(list)
    for name, commit, r, _ in runs:
        by[(r["point"], label(name, commit))].append(r)

    say("8-GPU A/B, nemotron-3.5-lightning-sft-ep8, 8 H200 (one Brev node), 2026-12-10 04:54-05:54 UTC")
    say("One container after a dry run, the trees in alternating order (A B C ... then back), one kit launch each.")
    say("Rate in tokens/s/GPU, memory in GiB as the kit reports it (the largest rank).")
    say("The kit lines at the end are as the session log kept them, cut at 600 characters.\n")
    for c, what in TREES:
        say(f"  {c}  {what}")
    for v in ENV.values():
        say(f"  b4dc7140+ov  b4dc7140 with {v} (not in the submission)")

    points = sorted({p for p, _ in by}, key=lambda p: [int(x) for x in p.split("x")])
    order = [c for c, _ in TREES] + ["b4dc7140+ov"]
    for p in points:
        say(f"\n== {p}")
        say(f"  {'tree':<12} {'runs':<24} {'mean':>8}  {'alloc':>6} {'resv':>6}  {'loss 1 -> last':<16}")
        prev = None
        for t in order:
            rs = by.get((p, t))
            if not rs:
                continue
            rates = [r["rate"] for r in rs]
            mean = sum(rates) / len(rates)
            alloc = max(r["peak_mem_allocated_gib"] for r in rs)
            resv = max(r["peak_mem_reserved_gib"] for r in rs)
            loss = {(round(r["step1_loss"], 4), round(r["last_loss"], 4)) for r in rs}
            ratio = ""
            if prev and not t.endswith("+ov"):
                ratio = f"  {mean / prev - 1:+.1%} on the tree above"
            say(
                f"  {t:<12} {' '.join(f'{x:.0f}' for x in rates):<24} {mean:8.0f}  {alloc:6.1f} {resv:6.1f}"
                f"  {' '.join(f'{a}->{b}' for a, b in sorted(loss)):<16}{ratio}"
            )
            if not t.endswith("+ov"):
                prev = mean

    say("\n== the kit's lines, in launch order")
    for name, commit, _, line in runs:
        say(f"== {name} ({commit}) {FIELD.search(line) and dict(FIELD.findall(line))['point']}")
        say(line)


if __name__ == "__main__":
    main(sys.argv[1])
