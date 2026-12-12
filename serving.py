"""Shared offline prediction for evaluation and the Streamlit app."""

import joblib
import numpy as np
import pandas as pd

from features import FEATURE_NAMES
from lexical import matrix

NEURAL = frozenset(("cnn", "bilstm", "cnn_full", "masked"))


class Predictor:
    def __init__(self, name, path):
        self.name = name
        if name in NEURAL:
            from neural import load

            self.model, self.width, self.alphabet = load(path, name)
        else:
            self.model = joblib.load(path)
            if hasattr(self.model, "n_jobs"):
                self.model.set_params(n_jobs=1)

    def scores(self, urls):
        if self.name in NEURAL:
            from neural import encode, probabilities

            return probabilities(self.model, encode(urls, self.width, self.alphabet)).astype("float64")
        if self.name == "text":
            return self.model.predict_proba(urls)[:, 1]
        x = matrix(urls, self.name == "expanded")
        if hasattr(self.model, "feature_names_in_"):
            x = pd.DataFrame(x, columns=FEATURE_NAMES)
        return self.model.predict_proba(x)[:, 1].astype("float64")

    def complexity(self):
        model = self.model
        if self.name in NEURAL:
            return {"parameters": sum(p.numel() for p in model.parameters())}
        if hasattr(model, "get_booster"):
            tree_dump = model.get_booster().get_dump()
            return {"trees": len(tree_dump), "nodes": sum(len(tree.splitlines()) for tree in tree_dump)}
        if hasattr(model, "estimators_"):
            return {"trees": len(model.estimators_), "nodes": sum(t.tree_.node_count for t in model.estimators_)}
        classifier = model.steps[-1][1] if hasattr(model, "steps") else model
        return {"parameters": int(classifier.coef_.size + classifier.intercept_.size)}


class Ensemble:
    def __init__(self, models, weights):
        self.models = models
        self.weights = weights

    def scores(self, urls):
        return np.average([model.scores(urls) for model in self.models], weights=self.weights, axis=0)


def score_url(model, raw):
    return float(model.scores([raw])[0])
