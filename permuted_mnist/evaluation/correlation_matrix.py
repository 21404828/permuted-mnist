from typing import (
    Dict
)

import numpy as np
import matplotlib.pyplot as plt

def predictions_correlation_matrix(
    predictions: Dict[str, np.ndarray],
):
    corr = np.corrcoef(np.array([agent_predictions for agent_predictions in predictions.values()]))

    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(np.arange(len(predictions)), list(predictions.keys()))
    plt.yticks(np.arange(len(predictions)), list(predictions.keys()))

    for i in range(len(predictions)):
        for j in range(len(predictions)):
            plt.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center")

    plt.title("Predictions Correlation Matrix")
    plt.show()
