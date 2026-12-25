"""Command line entry point: ``python -m stockai <direction|next-bar|window> ...``."""
import argparse

from stockai import data, features, model


def build_parser():
    parser = argparse.ArgumentParser(prog="stockai", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--tickers", nargs="+", default=["AAPL"], metavar="SYMBOL")
    common.add_argument("--model", choices=["xgb", "linear"], default="xgb")
    common.add_argument("--test-size", type=float, default=0.2)
    common.add_argument("--days-back", type=int, help="history to download (default: the most Yahoo allows)")
    common.add_argument("--plot", metavar="PATH", help="save an XGBoost feature-importance plot here")

    sub.add_parser("direction", parents=[common], help="hourly bars: predict whether the next bar closes higher")

    nb = sub.add_parser("next-bar", parents=[common], help="hourly bars: predict a field of the next bar")
    nb.add_argument("--target", choices=["Open", "High", "Low", "Close"], default="High")

    win = sub.add_parser("window", parents=[common], help="1-minute bars: predict the next hour's high")
    win.add_argument("--window", type=int, default=60, help="minutes of history used as features")
    win.add_argument("--horizon", type=int, default=60, help="minutes ahead covered by the target")
    return parser


def run(args, bars=None):
    """Build the dataset for ``args``, fit, and return ``(model, metrics)``."""
    one_hot = len(args.tickers) > 1
    if args.command == "direction":
        if bars is None:
            bars = data.download(args.tickers, "1h", args.days_back)
        dataset = features.direction_dataset(bars, one_hot)
    elif args.command == "next-bar":
        if bars is None:
            bars = data.download(args.tickers, "1h", args.days_back)
        dataset = features.next_bar_dataset(bars, args.target, one_hot)
    else:
        if bars is None:
            bars = data.download(args.tickers, "1m", args.days_back)
        dataset = features.window_dataset(bars, args.window, args.horizon, one_hot)
    return model.train_and_evaluate(dataset, args.model, args.test_size)


def main(argv=None):
    args = build_parser().parse_args(argv)
    fitted, m = run(args)

    print(f"rows: {m['train_rows']} train / {m['test_rows']} test (most recent)")
    if args.command == "direction":
        print(f"next bar closed higher in {m['up_share']:.1%} of test rows")
        print(f"{'model accuracy':28}{m['accuracy']:>8.1%}")
        print(f"{'always guess one direction':28}{m['naive_accuracy']:>8.1%}")
        print(f"{'AUC (0.5 = coin flip)':28}{m['auc']:>8.3f}")
    else:
        print(f"{'':10}{'MAE':>10}{'RMSE':>10}")
        print(f"{'model':10}{m['mae']:>10.4f}{m['rmse']:>10.4f}")
        print(f"{'naive':10}{m['naive_mae']:>10.4f}{m['naive_rmse']:>10.4f}")

    if args.plot:
        if args.model != "xgb":
            raise SystemExit("--plot needs --model xgb")
        import matplotlib

        matplotlib.use("Agg")
        import xgboost

        ax = xgboost.plot_importance(fitted, max_num_features=20)
        ax.figure.tight_layout()
        ax.figure.savefig(args.plot)
        print(f"saved {args.plot}")


if __name__ == "__main__":
    main()
