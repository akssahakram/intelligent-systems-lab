"""Run with python -m unittest -v from lab11."""
import contextlib
import io
import unittest

import numpy as np

import arm_lab as lab


class ScoringTests(unittest.TestCase):
    def test_threshold_uses_validation_only_and_alarm_is_strict(self):
        validation = np.tile(np.arange(lab.WINDOWS), (lab.VALIDATION, 1))
        test = np.full((lab.TEST, lab.WINDOWS), 10000)
        test[0] = validation[0]
        cutoff, scores, alarms = lab.calibrate(np.vstack((validation, test)))
        self.assertAlmostEqual(cutoff, 5.4)
        self.assertAlmostEqual(scores[0], cutoff)
        self.assertFalse(alarms[0])
        self.assertTrue(alarms[1:].all())

    def test_audit_rejects_a_lost_case_even_if_totals_improve(self):
        y = np.repeat(np.arange(6), 3)
        old, new = y != 0, y != 0
        old[[3, 4, 15]] = False
        new[5] = False  # More vibration hits overall, but one old hit is lost.
        results = {"Reference GMM": (0.5, old.astype(float), old),
                   "Selected GMM": (0.5, new.astype(float), new)}
        with contextlib.redirect_stdout(io.StringIO()):
            passed = lab.audit(results, lab.evaluate(results, y), y)
        self.assertFalse(passed)


class ArmLabRegression(unittest.TestCase):
    def test_original_lab(self):
        try:
            path = lab.find_input()
        except ValueError as error:
            self.skipTest(str(error))
        X, y, _ = lab.read_lab(path)
        results, bic = lab.run_models(X)
        self.assertEqual(np.argmin(bic[:10]) + 1, 10)
        self.assertEqual(np.argmin(bic) + 1, 24)
        np.testing.assert_allclose(bic[[9, 23]], [24235.14245, -24505.68700], atol=0.01)
        # Each row starts with healthy false alarms, followed by hits per fault.
        expected = {"K-means": [1, 12, 6, 5, 12, 3],
                    "Reference GMM": [3, 12, 10, 12, 12, 3],
                    "Autoencoder": [0, 12, 12, 11, 12, 2],
                    "Selected GMM": [0, 12, 12, 12, 12, 8]}
        for model, counts in expected.items():
            np.testing.assert_array_equal(np.bincount(y[results[model][2]], minlength=6),
                                          counts, err_msg=model)
        self.assertTrue(lab.audit(results, lab.evaluate(results, y), y))


if __name__ == "__main__":
    unittest.main()
