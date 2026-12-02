"""Check plot semantics and geometry, rather than comparing PNG pixels."""
import unittest
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pipeline import fit_binary, fit_classifiers, prepare_data, probe_grid
from tasks import (CLASS_NAMES, boundary_mesh, draw_frame, plot_probabilities,
                   plot_regions, probability_probes)


class PlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.iris, cls.X, cls.y, cls.train, cls.validation, cls.scaler = prepare_data()
        cls.grid = probe_grid(cls.scaler)
        cls.models = fit_classifiers(cls.X, cls.y, cls.train, cls.scaler)
        cls.binary, cls.X3, cls.y3 = fit_binary(cls.iris)

    def tearDown(self):
        plt.close("all")

    def test_split_and_scaler_use_training_rows_only(self):
        self.assertEqual(len(self.train), 105)
        self.assertEqual(len(self.validation), 45)
        self.assertFalse(set(self.train) & set(self.validation))
        np.testing.assert_allclose(self.scaler.mean_, self.X[self.train].mean(axis=0))
        np.testing.assert_array_equal(np.bincount(self.y[self.validation]), [15, 15, 15])

    def test_reference_classifier_counts(self):
        for name, correct in (("logistic", 41), ("forest", 43)):
            with self.subTest(model=name):
                predicted = self.models[name].predict(self.scaler.transform(self.X[self.validation]))
                self.assertEqual(int((predicted == self.y[self.validation]).sum()), correct)

    def test_regions_keep_class_mapping_and_axes(self):
        xx, yy = np.meshgrid([1.0, 2.0, 3.0], [0.1, 0.2])
        labels = np.array([[0, 1, 2], [0, 1, 2]])
        fig, ax = plt.subplots()
        artist = plot_regions(ax, xx, yy, labels, self.X, self.y)
        self.assertEqual([int(artist.norm(k)) for k in (0, 1, 2)], [0, 1, 2])
        self.assertEqual(ax.get_xlabel(), "Petal length (cm)")
        self.assertEqual(ax.get_ylabel(), "Petal width (cm)")
        self.assertEqual([item.get_text() for item in ax.get_legend().get_texts()], list(CLASS_NAMES))

    def test_probability_panels_share_fixed_scale_and_column_order(self):
        xx, yy = np.meshgrid([1.0, 2.0], [0.1, 0.2])
        probabilities = np.tile([0.1, 0.3, 0.6], (*xx.shape, 1))
        fig, axes = plt.subplots(1, 3)
        names = ("virginica", "setosa", "versicolor")
        artists = plot_probabilities(axes, xx, yy, probabilities, names)
        for ax, artist, name in zip(axes, artists, names):
            self.assertEqual(artist.get_clim(), (0.0, 1.0))
            self.assertEqual(ax.get_title(), f"P({name})")
        self.assertEqual(len(fig.axes), 6)  # Three maps and three colorbars.

    def test_plane_points_are_actual_half_probability_inputs(self):
        mesh = boundary_mesh(self.binary, self.X3)
        inputs = np.column_stack([coordinate.ravel() for coordinate in mesh])
        np.testing.assert_allclose(self.binary.decision_function(inputs), 0, atol=1e-12)
        np.testing.assert_allclose(self.binary.predict_proba(inputs), 0.5, atol=1e-12)

    def test_plane_avoids_dividing_by_zero_last_coefficient(self):
        model = SimpleNamespace(coef_=np.array([[2.0, 1.0, 0.0]]),
                                intercept_=np.array([-4.0]), classes_=np.array([1, 2]))
        mesh = boundary_mesh(model, self.X3, resolution=4)
        np.testing.assert_allclose(2 * mesh[0] + mesh[1] - 4, 0, atol=1e-12)

    def test_3d_probability_uses_named_class_even_if_columns_reversed(self):
        class ReversedModel:
            classes_ = np.array([2, 1])

            def predict_proba(self, inputs):
                return np.tile([0.8, 0.2], (len(inputs), 1))

        probes, probability = probability_probes(ReversedModel(), self.X3)
        self.assertEqual(probes.shape, (1815, 3))
        np.testing.assert_array_equal(probability, 0.8)

    def test_saved_state_uses_standardized_grid(self):
        weights = np.zeros((2, 3))
        biases = np.array([0.0, 1.0, 0.0])
        fig, ax = plt.subplots()
        artist = draw_frame(ax, (weights, biases), self.grid,
                            self.grid["xx"].shape, self.X, self.y)
        self.assertEqual(artist.get_clim(), (-0.5, 2.5))
        self.assertEqual(ax.get_xlim(), (0.6, 7.3))
        self.assertEqual(ax.get_ylim(), (-0.1, 2.8))


if __name__ == "__main__":
    unittest.main()
