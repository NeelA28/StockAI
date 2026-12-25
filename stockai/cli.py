"""Command line entry point: ``python -m stockai``.

Runs the lookback-by-horizon grid: can past prices predict a stock's
direction better than always guessing the commoner answer?
"""
import argparse
from pathlib import Path

from stockai import evaluate, features, grid, universe

TARGET_TITLES = {"up": "Will the stock be higher?", "beat": "Will the stock beat the market?"}


def build_parser():
    parser = argparse.ArgumentParser(prog="stockai", description=__doc__)
    parser.add_argument("--tickers", nargs="+", default=universe.TICKERS, metavar="SYMBOL",
                        help="stocks to pool (default: about 100 large US stocks)")
    parser.add_argument("--horizons", nargs="+", choices=list(grid.HORIZONS), metavar="HORIZON",
                        help=f"how far ahead to predict (default: all of {', '.join(grid.HORIZONS)})")
    parser.add_argument("--lookbacks", nargs="+", choices=list(grid.LOOKBACKS), metavar="LOOKBACK",
                        help=f"how much history to use (default: all of {', '.join(grid.LOOKBACKS)})")
    parser.add_argument("--models", nargs="+", choices=evaluate.MODELS, default=evaluate.MODELS)
    parser.add_argument("--refresh", action="store_true", help="re-download data instead of using data/")
    parser.add_argument("--out", default="results/grid.csv", help="where to save the full results")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    results = grid.run(args.tickers, args.horizons, args.lookbacks, args.models, refresh=args.refresh)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)

    print("\nEdge over the baseline, in percentage points (* = larger than its margin of error)")
    for target in features.TARGETS:
        for kind in args.models:
            print(f"\n{TARGET_TITLES[target]}  [{kind}]")
            print(grid.edge_table(results, target, kind).to_string())
    print(f"\nfull results saved to {args.out}")


if __name__ == "__main__":
    main()
