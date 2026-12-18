import unittest

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cehrgpt.explainability.gradient_attribution import fold_probe


class FoldProbeTest(unittest.TestCase):
    def test_folded_probe_predicts_as_sklearn(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(200, 16)) * rng.uniform(0.5, 3.0, 16) + rng.normal(size=16)
        labels = rng.integers(0, 2, 200)
        scaler = StandardScaler().fit(features)
        logistic = LogisticRegression().fit(scaler.transform(features), labels)

        weight, bias = fold_probe(scaler, logistic)
        folded = torch.sigmoid(torch.tensor(features, dtype=torch.float32) @ weight + bias).numpy()

        expected = logistic.predict_proba(scaler.transform(features))[:, 1]
        np.testing.assert_allclose(folded, expected, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
