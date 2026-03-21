from pathlib import Path
import sys

from utils import plot_metrics


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("plots/metrics.csv")
    plots_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("plots")
    plot_metrics(csv_path, plots_dir)
    print(f"wrote plots to {plots_dir}")


if __name__ == "__main__":
    main()
