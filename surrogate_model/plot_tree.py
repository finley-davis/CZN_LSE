import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import plot_tree

from config import FEATURES, OUTPUT_DIR, S
from data import load_data
from model import build_rf_model


def main():
    dfs = load_data()
    train = pd.concat(dfs.values(), ignore_index = True)
    model = build_rf_model()
    model.fit(train[FEATURES], train[S])

    fig, ax = plt.subplots(figsize = (24, 12))
    plot_tree(
        model.estimators_[0],
        feature_names = FEATURES,
        filled = True,
        rounded = True,
        max_depth = 3,
        impurity = False,
        fontsize = 10,
        ax = ax,
    )
    ax.set_title('First random forest tree')

    OUTPUT_DIR.mkdir(parents = True, exist_ok = True)
    output_path = OUTPUT_DIR / 'random_forest_tree.png'
    fig.savefig(output_path, dpi = 300, bbox_inches = 'tight')
    plt.close(fig)
    print(f'Saved decision tree plot to {output_path}')


if __name__ == '__main__':
    main()
