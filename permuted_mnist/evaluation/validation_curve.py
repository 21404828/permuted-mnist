from typing import (
    Optional,
    List,
    Any
)

import numpy as np
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

from ..agent import Agent

    
def validation_curve(
    agent: Agent,
    param_name: str,
    param_space: List[Any] | np.ndarray,
    n_tasks: int = 1,
    seed: Optional[int] = None
):
    
    raise NotImplementedError

    scores = []

    for param_value in param_space:
        scores.append([])

        if isinstance(cv, int):
            kfold = KFold(n_splits=cv, shuffle=True, random_state=random_state)
        else:
            kfold = cv

        for train_idx, test_idx in kfold.split(X, y):
            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]

            model = make_model(**{param_name: param_value})

            model.fit(X_train, y_train)

            scores[-1].append(metric(
                y.iloc[test_idx],
                model.predict(X.iloc[test_idx])
            ))

    plt.figure()
    plt.plot(
        param_space,
        np.mean(scores, axis=1)
    )
    plt.fill_between(
        param_space,
        np.mean(scores, axis=1) - np.std(scores, axis=1),
        np.mean(scores, axis=1) + np.std(scores, axis=1),
        alpha=0.2
    )
    plt.xlabel(param_name)
    plt.ylabel("Score")
    plt.grid(True)
    plt.show()
