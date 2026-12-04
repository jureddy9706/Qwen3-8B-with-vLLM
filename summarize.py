"""Print benchmark metrics side by side, one column per concurrency level."""
import re
from pathlib import Path

CONCURRENCIES = (1, 5, 20, 40)
METRIC_PATTERN = re.compile(r"^([A-Za-z][^:]+):\s+([\d.]+)\s*$")


def collect_metrics(results_dir: Path):
    rows = {}
    for concurrency in CONCURRENCIES:
        path = results_dir / f"bench_c{concurrency}.txt"
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                match = METRIC_PATTERN.match(line)
                if match:
                    label, value = match.groups()
                    rows.setdefault(label.strip(), {})[concurrency] = value
    return rows


def main():
    rows = collect_metrics(Path("results"))
    if not rows:
        raise SystemExit("No benchmark metrics found; check the results files.")
    width = max(len("Metric"), *(len(label) for label in rows))
    print("Metric".ljust(width), *[f"c{c}".rjust(10) for c in CONCURRENCIES])
    for label, values in rows.items():
        print(label.ljust(width), *[values.get(c, "").rjust(10) for c in CONCURRENCIES])


if __name__ == "__main__":
    main()
