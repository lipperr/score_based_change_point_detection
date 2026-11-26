"""Plot a preprocessed data set (Figs. 3-5)."""

import hydra
from hydra.utils import instantiate
import matplotlib
matplotlib.use("Agg")

from utils import dataset_label, output_directory


@hydra.main(version_base=None, config_path="configs", config_name="run")
def main(config):
    path = output_directory(config) / f"{dataset_label(config)}.png"
    instantiate(config.data).display_data(str(path))
    print(f"Plot saved to: {path}")


if __name__ == "__main__":
    main()
