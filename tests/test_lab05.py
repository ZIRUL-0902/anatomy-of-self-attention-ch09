"""Exercise Lab 05's tagged cells and the artifacts produced from them."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import nbformat
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import generate_ch09_figures as gen
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.container import BarContainer

NOTEBOOK = ROOT / "notebooks/lab05-visualizing-and-interpreting-self-attention.ipynb"
FIGURES = ROOT / "assets/figures/ch09"
NAMES = [
    "ch09-01-attention-matrix-heatmap.png",
    "ch09-02-token-to-token-connectivity.png",
    "ch09-03-layerwise-attention-patterns.png",
    "ch09-04-attention-head-comparison.png",
    "ch09-05-attention-weight-vs-value-intervention.png",
]
TOKENS = ["the", "robot", "moves"]


def close(actual, expected, atol=1e-12):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, equal_nan=False)


def setUpModule():
    global lab
    lab = gen.load_lab()


class LabCase(unittest.TestCase):
    def setUp(self):
        self.data = lab["canonical"]()
        self.A, self.V, self.Z = (self.data[name] for name in ("A", "V", "Z"))

    def rejects(self, name, cases):
        for args in cases:
            with self.subTest(function=name, args=args), self.assertRaises(ValueError):
                lab[name](*args)


class CanonicalTests(LabCase):
    def test_projections_and_scores(self):
        d = self.data
        self.assertEqual(list(d["tokens"]), TOKENS)
        np.testing.assert_array_equal(d["X"], [[.2, .1, -.4, .7], [.3, .8, .1, -.2], [.6, -.1, .5, .4]])
        for key in ("Q", "K", "V"):
            close(d[key], d["X"] @ d["W_" + key])
        close(d["Q"], [[-.2, .8], [.4, .6], [1.1, .3]])
        close(d["K"], [[.8, .6], [.6, .2], [.3, .1]])
        close(d["V"], [[.9, -.6, .3], [.1, 1., -.1], [1., -.5, .9]])
        close(d["K_T"], d["K"].T)
        close(d["S"], [[.32, .04, .02], [.68, .36, .18], [1.06, .72, .36]])
        close(d["L"], d["S"] / np.sqrt(2.))
        for name in ("X", "Q", "K", "K_T", "V", "S", "L", "A", "Z"):
            self.assertEqual(d[name].dtype, np.float64)

    def test_full_attention_and_outputs(self):
        close(self.A, [[.38033862, .31202149, .30763989],
                       [.40004994, .31903959, .28091047],
                       [.41738200, .32818765, .25443035]], 1e-8)
        close(self.Z, [[.68114680, -.07000163, .35977534],
                       [.67285937, -.06144560, .34093044],
                       [.66289291, -.04945672, .32138315]], 1e-8)
        close(self.A.sum(axis=1), np.ones(3))
        close(self.A.sum(axis=0), [1.19777055, .95924874, .84298071], 1e-8)
        self.assertFalse(np.allclose(self.A, self.A.T))
        close(self.Z, self.A @ self.V)
        contributions = lab["weighted_contributions"](self.A, self.V)
        close(contributions, self.A[:, :, None] * self.V[None, :, :])
        close(contributions.sum(axis=1), self.Z)

    def test_rectangular_queries_with_different_value_width(self):
        rng = np.random.default_rng(42)
        q, k, v = (rng.standard_normal(shape) for shape in [(2, 4), (5, 4), (5, 3)])
        out = lab["scaled_dot_product_attention"](q, k, v)
        close(out["S"], q @ k.T)
        close(out["L"], q @ k.T / 2)
        scores = np.exp(q @ k.T / 2)
        weights = scores / scores.sum(axis=1, keepdims=True)
        close(out["A"], weights)
        close(out["Z"], weights @ v)
        self.assertEqual(lab["weighted_contributions"](weights, v).shape, (2, 5, 3))

    def test_malformed_matrices(self):
        q, k, v = (self.data[key] for key in "QKV")
        self.rejects("scaled_dot_product_attention", [
            (q[0], k, v), (q[:, :1], k, v), (q, k[:-1], v), (q + 1j, k, v), (q, k, v[:0])])
        self.rejects("validate_attention_matrix", [
            (a,) for a in ([], [[]], [.5, .5], [[1., .01]], [[1.5, -.5]],
                           [[np.nan]], [[np.inf]], [[1 + 0j]], [["1"]])])
        for name in ("weighted_value_aggregation", "weighted_contributions"):
            self.rejects(name, [(self.A, v[:2]), (self.A, v + 1j), (self.A, v[1]), (self.A * 2, v)])


class SoftmaxTests(LabCase):
    def test_large_finite_and_negative_scores(self):
        fn = lab["stable_softmax"]
        close(fn([1000, 1001, 1002]), [.09003057, .24472847, .66524096], 1e-8)
        with np.errstate(over="raise", invalid="raise"):
            close(fn([-1e308, 1e308]), [0, 1])
        close(fn([-3., -3., -3.]), [1 / 3] * 3)

    def test_translation_and_normalization_axes(self):
        fn = lab["stable_softmax"]
        x = np.array([[-2., -1., 0.], [-6., -8., -9.]])
        for axis in (0, 1, -1):
            expected = np.exp(x) / np.exp(x).sum(axis=axis, keepdims=True)
            close(fn(x, axis), expected)
            close(fn(x + 2000., axis), expected)

    def test_invalid_data_and_axes(self):
        self.rejects("stable_softmax", [
            ([],), ([[np.inf]],), ([np.nan],), ([1j],), (["1"],), ([2], -2),
            ([2], 1), ([2], 0.), ([2], True)])


class HeatmapTests(LabCase):
    def tearDown(self):
        plt.close("all")

    def test_rectangular_orientation_and_annotations(self):
        image = lab["heatmap"](self.A[:2], TOKENS[:2], TOKENS)
        ax = image.axes
        close(image.get_array(), self.A[:2])
        self.assertTrue(ax.yaxis_inverted())
        self.assertEqual(ax.get_xlabel(), "Key / Value Source Position")
        self.assertEqual(ax.get_ylabel(), "Query Position")
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], TOKENS)
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], TOKENS[:2])
        labels = {text.get_position(): text.get_text() for text in ax.texts}
        for i, j in np.ndindex(2, 3):
            self.assertEqual(labels[j, i], f"{self.A[i, j]:.4f}")

    def test_color_limits_change_without_changing_weights(self):
        original = self.A.copy()
        for limits in ((0., 1.), (self.A.min(), self.A.max())):
            image = lab["heatmap"](self.A, TOKENS, TOKENS, *limits)
            close(image.get_clim(), limits)
            np.testing.assert_array_equal(image.get_array(), original)
        np.testing.assert_array_equal(self.A, original)

    def test_mask_differs_from_a_visible_zero(self):
        matrix = np.array([[1., 0., 0.], [.3, .5, .2]])
        valid = np.array([[True, True, False], [True, True, True]])
        image = lab["heatmap"](matrix, TOKENS[:2], TOKENS, valid_mask=valid)
        np.testing.assert_array_equal(np.ma.getmaskarray(image.get_array()), ~valid)


class ConnectivityTests(LabCase):
    def test_source_target_mapping_and_self_edge(self):
        full = lab["edges"](self.A, 1)
        self.assertEqual(full["indices"], [0, 1, 2])
        self.assertEqual(full["links"], [(j, 1, self.A[1, j]) for j in range(3)])
        close([full["retained"], full["omitted"]], [1., 0.])

    def test_threshold_top_k_and_immutable_data(self):
        original = self.A.copy()
        for options in (dict(threshold=.3), dict(top_k=2), dict(threshold=self.A[1, 1])):
            result = lab["edges"](self.A, 1, **options)
            self.assertEqual(result["indices"], [0, 1])
            close([result["retained"], result["omitted"]], [.71908953, .28091047], 1e-8)
            close([link[2] for link in result["links"]], original[1, :2])
        hidden = lab["edges"](self.A, 1, threshold=1.)
        self.assertEqual(hidden["links"], [])
        close([hidden["retained"], hidden["omitted"]], [0., 1.])
        np.testing.assert_array_equal(self.A, original)

    def test_top_k_chooses_by_weight_breaking_ties_by_source_position(self):
        matrix = np.array([[.05, .25, .25, .45]])
        self.assertEqual(lab["edges"](matrix, 0, top_k=2)["indices"], [1, 3])
        self.assertEqual(lab["edges"](matrix, 0, top_k=1)["indices"], [3])
        self.rejects("edges", [(self.A, -1), (self.A, 3), (self.A, 1, -.1),
                               (self.A, 1, 1.1), (self.A, 1, 0, -1), (self.A, 1, 0, 1.5)])


class PatternTests(LabCase):
    def test_logits_and_row_probabilities(self):
        p = lab["patterns"]()
        self.assertEqual(list(p["tokens"]), ["the", "small", "robot", "repaired", "the", "motor"])
        i, j = np.indices((6, 6))
        focused = 3 * (j == 0)
        close(p["layer_logits"], [-abs(i - j), 0 * i, focused])
        close(p["head_logits"], [3 * (i == j), 3 * (j == np.maximum(i - 1, 0)), focused])
        for name in ("layer", "head"):
            exp = np.exp(p[name + "_logits"])
            close(p[name + "s"], exp / exp.sum(axis=2, keepdims=True))
            close(p[name + "s"].sum(axis=2), np.ones((3, 6)))

    def test_heads_peaks_mean_and_concentration(self):
        p = lab["patterns"]()
        positions = np.arange(6)
        preferred = [positions, np.maximum(positions - 1, 0), np.zeros(6)]
        np.testing.assert_array_equal(p["heads"].argmax(axis=2), preferred)
        close(p["mean"], p["heads"].mean(axis=0))
        close(p["mean"].sum(axis=1), 1.)
        peak = np.exp(3) / (np.exp(3) + 5)
        entropy = np.log(np.exp(3) + 5) - 3 * peak
        for head in p["heads"]:
            close(head.max(axis=1), peak)
            close(lab["attention_entropy"](head), entropy)
            close(lab["normalized_attention_entropy"](head), entropy / np.log(6))
        self.assertLess(p["mean"][4].max(), peak)

    def test_entropy_zero_mass_and_valid_source_count(self):
        a = np.array([[1., 0., 0.], [.5, .5, 0.], [1., 0., 0.]])
        mask = np.tri(3, dtype=bool)
        with np.errstate(divide="raise", invalid="raise"):
            close(lab["attention_entropy"](a), [0., np.log(2.), 0.])
            close(lab["attention_entropy"](a.T, axis=0), [0., np.log(2.), 0.])
            normalized = lab["normalized_attention_entropy"](a, mask)
        self.assertTrue(np.isnan(normalized[0]))
        close(normalized[1:], [1., 0.])
        self.rejects("normalized_attention_entropy", [
            (a, mask[:2]), (a, mask.astype(int)), (self.A, mask), (a, ~mask)])

    def test_rollout_multiplication_order_and_residual(self):
        a, b = np.array([[.8, .2], [.3, .7]]), np.array([[.4, .6], [.5, .5]])
        self.assertFalse(np.allclose(a @ b, b @ a))
        fn = lab["attention_rollout"]
        close(fn([a, b], include_residual=False), b @ a)
        close(fn([a, b]), (b + np.eye(2)) @ (a + np.eye(2)) / 4)
        close(fn([a, b]).sum(axis=1), 1.)
        self.rejects("attention_rollout", [([],), ([a, self.A],), ([a[:1]],), ([a * .5],)])


class InterventionTests(LabCase):
    def test_normalized_weight_transfer(self):
        a0, v0 = self.A.copy(), self.V.copy()
        changed = lab["transfer_attention_weight"](self.A, 1, 2, 0, .1)
        np.testing.assert_array_equal(changed[[0, 2]], a0[[0, 2]])
        close(changed[1], [.50004994, .31903959, .18091047], 1e-8)
        close(changed.sum(axis=1), 1.)
        self.assertTrue((changed >= 0.).all())
        z1 = lab["weighted_value_aggregation"](changed, self.V)
        close(z1[1], [.66285937, -.07144560, .28093044], 1e-8)
        close(z1 - self.Z, (changed - a0) @ self.V)
        close(z1[1] - self.Z[1], [-.01, -.01, -.06])
        np.testing.assert_array_equal(z1[[0, 2]], self.Z[[0, 2]])
        np.testing.assert_array_equal(self.A, a0)
        np.testing.assert_array_equal(self.V, v0)
        metrics = lab["compute_intervention_metrics"](self.A, changed, self.Z, z1)
        close(metrics["D_A"], [0, .1, 0])
        close(metrics["D_Z"], [0, np.sqrt(.0038), 0])
        close(metrics["D_max"], [0, .06, 0])

    def test_donor_limit_and_invalid_transfers(self):
        fn = lab["transfer_attention_weight"]
        available = self.A[1, 2]
        close(fn(self.A, 1, 2, 0, 0), self.A)
        self.assertEqual(fn(self.A, 1, 2, 0, available)[1, 2], 0.)
        cases = [(self.A, 1, 2, 0, amount) for amount in
                 (-.01, np.nextafter(available, np.inf), .5, np.nan, np.inf, 1j)]
        cases.extend((self.A, i, d, r, .1) for i, d, r in
                     [(3, 2, 0), (-1, 2, 0), (1.5, 2, 0), (1, 1, 1),
                      (1, True, 0), (1, -1, 0), (1, 2, 3)])
        self.rejects("transfer_attention_weight", cases)

    def test_value_edit_has_shared_source_effect(self):
        a0, v0 = self.A.copy(), self.V.copy()
        changed = lab["modify_value_feature"](self.V, 0, 0, 1.)
        close(changed - v0, np.diag([1., 0., 0.]))
        close(changed[0], [1.9, -.6, .3])
        z1 = lab["weighted_value_aggregation"](self.A, changed)
        close(z1[1], [1.07290931, -.06144560, .34093044], 1e-8)
        close(z1 - self.Z, a0 @ (changed - v0))
        close(z1[:, 0] - self.Z[:, 0], a0[:, 0])
        close(z1[:, 1:], self.Z[:, 1:])
        np.testing.assert_array_equal(self.A, a0)
        np.testing.assert_array_equal(self.V, v0)
        metrics = lab["compute_intervention_metrics"](self.A, self.A, self.Z, z1)
        close(metrics["D_A"], np.zeros(3))
        close(metrics["D_Z"], a0[:, 0])
        close(metrics["D_max"], a0[:, 0])

    def test_invalid_value_changes_and_mismatched_metrics(self):
        self.rejects("modify_value_feature", [
            (self.V, -1, 0, 1), (self.V, 0, 3, 1), (self.V, 0, 0, np.nan),
            (self.V, 0, 0, 1j), (self.V, 1, False, 1)])
        a, z = self.A, self.Z
        self.rejects("compute_intervention_metrics", [
            (a, a[:1], z, z), (a, a, z, z[:, :2]), (a, a, z[:1], z[:1]), (a, a, z, z + 1j)])

    def joint_terms(self, a, v, a1, v1):
        da, dv = a1 - a, v1 - v
        case = lab["compare"](a, v, a1, v1, len(a) - 1, [], ["A", "V"])
        terms = lab["joint_terms"](case)
        close(terms["weight"], da @ v)
        close(terms["value"], a @ dv)
        close(terms["interaction"], da @ dv)
        close(case["delta_Z"], a1 @ v1 - a @ v)
        close(case["delta_Z"], sum(terms.values()))
        return terms["interaction"]

    def test_joint_example(self):
        a1 = lab["transfer_attention_weight"](self.A, 1, 2, 0, .1)
        v1 = lab["modify_value_feature"](self.V, 0, 0, 1.)
        close(self.joint_terms(self.A, self.V, a1, v1), [[0., 0., 0.], [.1, 0., 0.], [0., 0., 0.]])

    def test_joint_seeded_rectangular_cases(self):
        rng = np.random.default_rng(42)
        for m, n, width in ((1, 2, 1), (2, 4, 5), (5, 3, 2)):
            with self.subTest(shape=(m, n, width)):
                a = rng.dirichlet(np.ones(n), size=m)
                v = rng.standard_normal((n, width))
                a1 = lab["transfer_attention_weight"](a, m - 1, 0, n - 1, a[-1, 0] / 2)
                v1 = lab["modify_value_feature"](v, n - 1, width - 1, -.75)
                interaction = self.joint_terms(a, v, a1, v1)
                close(interaction[-1, -1], -.75 * a[-1, 0] / 2)


class CounterfactualTests(LabCase):
    def test_distinct_weights_identical_outputs_and_null_direction(self):
        p, q = np.array([.7, .1, .2]), np.array([.1, .7, .2])
        v = np.array([[1., 0.], [1., 0.], [0., 2.]])
        delta = q - p
        self.assertGreater(np.linalg.norm(delta), 0.)
        close(delta.sum(), 0.)
        close(v.T @ delta, [0., 0.])
        self.assertTrue(np.all(p + delta >= 0.))
        close(lab["total_variation_distance"](p, q), .6)
        z = lab["weighted_value_aggregation"](np.stack([p, q]), v)
        close(z, [[.8, .4], [.8, .4]])
        close(np.linalg.norm(z[1] - z[0]), 0.)

    def test_affinely_independent_values_do_distinguish_distributions(self):
        v = np.array([[1., 0.], [0., 1.], [0., 0.]])
        p, q = np.array([.7, .1, .2]), np.array([.1, .7, .2])
        z = lab["weighted_value_aggregation"](np.stack([p, q]), v)
        close(z[1] - z[0], [-.6, .6])
        self.assertGreater(np.linalg.norm(z[1] - z[0]), 0.)

    def test_invalid_distributions_and_extreme_distances(self):
        p = np.array([0., 1.])
        close(lab["total_variation_distance"](p, p), 0.)
        close(lab["total_variation_distance"](p, p[::-1]), 1.)
        self.rejects("total_variation_distance", [
            (p, q) for q in ([], [1.], [np.nan, .1], [-.1, 1.1], [.1, .2], p + 0j)])


class InteractiveTests(LabCase):
    def test_modes_and_no_accumulation(self):
        analyze = lab["analyze"]
        a1 = lab["transfer_attention_weight"](self.A, 1, 2, 0, .1)
        v1 = lab["modify_value_feature"](self.V, 0, 0, 1.)
        for mode, a, v in [("A", a1, self.V), ("B", self.A, v1), ("C", a1, v1), ("A", a1, self.V)]:
            state = analyze(mode=mode, amount=.1, delta=1.)
            close(state["A"], self.A)
            close(state["V"], self.V)
            close(state["Z"], self.Z)
            close(state["A_new"], a)
            close(state["V_new"], v)
            close(state["Z_new"], a @ v)
            close(state["delta_Z"], a @ v - self.Z)
        with self.assertRaises(ValueError):
            analyze(mode="unsupported")

    def test_new_query_and_visual_settings(self):
        for scale, threshold in (("fixed", 0.), ("individual", 1.), ("shared", .3)):
            state = lab["analyze"](mode="C", query_index=2, donor_index=0, receiver_index=1,
                                   amount=.25, source_index=1, feature_index=2, delta=-1.,
                                   threshold=threshold, scale=scale)
            a, v = self.A.copy(), self.V.copy()
            a[2] += [-.25, .25, 0.]
            v[1, 2] -= 1.
            close(state["A_new"], a)
            close(state["V_new"], v)
            close(state["Z_new"], a @ v)
            close(state["metrics"]["D_A"], [0., 0., .25])
            self.assertEqual(state["query_index"], 2)
            self.assertEqual(state["visible"]["indices"], np.flatnonzero(a[2] >= threshold).tolist())

    def test_dashboard_uses_selected_color_ranges_without_data_edits(self):
        for scale in ("fixed", "shared", "individual"):
            with self.subTest(scale=scale):
                case = lab["analyze"](mode="A", scale=scale, threshold=.3)
                saved = {key: case[key].copy() for key in ("A", "V", "Z", "A_new", "V_new", "Z_new")}
                a, b = saved["A"], saved["A_new"]
                limits = {
                    "fixed": [(0., 1.)] * 2,
                    "shared": [(min(a.min(), b.min()), max(a.max(), b.max()))] * 2,
                    "individual": [(a.min(), a.max()), (b.min(), b.max())],
                }
                fig = lab["dashboard"](case)
                self.addCleanup(plt.close, fig)
                images = [im for ax in fig.axes for im in ax.images]
                self.assertEqual(len(images), 2)
                for image, matrix, interval in zip(images, (a, b), limits[scale]):
                    close(image.get_array(), matrix)
                    close(image.get_clim(), interval)
                for key, matrix in saved.items():
                    np.testing.assert_array_equal(case[key], matrix)

    def test_transfer_all_tracks_current_donor(self):
        ui, controls = lab["make_controls"](render=False)
        self.addCleanup(ui.close)
        button = controls["transfer_all"]
        for query, donor in np.ndindex(3, 3):
            controls["query_index"].value = query
            controls["donor_index"].value = donor
            controls["amount"].value = 0.
            button.click()
            self.assertEqual(controls["amount"].value, self.A[query, donor])
        controls["mode"].value = "B"
        self.assertTrue(button.disabled)
        controls["amount"].value = 0.
        button.click()
        self.assertEqual(controls["amount"].value, 0.)

    def test_control_bounds_and_reset(self):
        ui, controls = lab["make_controls"](render=False)
        self.addCleanup(ui.close)
        amount = controls["amount"]
        self.assertEqual(amount.min, 0.)
        self.assertFalse(amount.continuous_update)
        self.assertTrue(controls["delta"].disabled)
        self.assertEqual((controls["delta"].min, controls["delta"].max), (-2., 2.))
        self.assertEqual((controls["threshold"].min, controls["threshold"].max), (0., 1.))
        for i, donor in np.ndindex(3, 3):
            controls["query_index"].value = i
            controls["donor_index"].value = donor
            receiver = controls["receiver_index"]
            self.assertEqual({idx for _, idx in receiver.options}, {0, 1, 2} - {donor})
            self.assertNotEqual(receiver.value, donor)
            self.assertLessEqual(amount.max, self.A[i, donor])
            self.assertLessEqual(amount.value, amount.max)
            self.assertGreater(amount.max, 0.)
            amount.value = amount.max
        controls["mode"].value = "C"
        self.assertFalse(amount.disabled)
        self.assertFalse(controls["delta"].disabled)
        controls["mode"].value = "B"
        self.assertTrue(amount.disabled)
        self.assertFalse(controls["delta"].disabled)
        controls["delta"].value = -1.
        controls["threshold"].value = .9
        controls["scale"].value = "individual"
        controls["reset"].click()
        reset = dict(mode="A", query_index=1, donor_index=2, receiver_index=0,
                     amount=0., delta=0., scale="fixed", threshold=0.)
        for name, value in reset.items():
            self.assertEqual(controls[name].value, value)
        state = lab["analyze"](**{key: controls[key].value for key in reset})
        close(state["Z_new"], self.Z)
        close(state["delta_Z"], 0.)


class FigureTests(LabCase):
    def tearDown(self):
        plt.close("all")

    def test_image_data_orientation_and_shared_scales(self):
        patterns = lab["patterns"]()
        a1 = lab["analyze"](mode="A")["A_new"]
        panels = {1: [self.A, self.A], 3: patterns["layers"], 4: patterns["heads"],
                  5: [self.A, a1, self.A]}
        for number, expected in panels.items():
            with self.subTest(figure=number):
                fig = gen.make_figure(number, lab)
                images = [im for ax in fig.axes for im in ax.images]
                self.assertEqual(len(images), len(expected))
                for i, (image, matrix) in enumerate(zip(images, expected)):
                    close(image.get_array(), matrix)
                    self.assertTrue(image.axes.yaxis_inverted())
                    enhanced = number == 1 and i == 1
                    close(image.get_clim(), [matrix.min(), matrix.max()] if enhanced else [0., 1.])
                    labels = {text.get_position(): text.get_text() for text in image.axes.texts}
                    for y, x in np.ndindex(matrix.shape):
                        label = labels[x, y]
                        digits = 6 if number in (1, 5) else 3
                        self.assertEqual(label, f"{matrix[y, x]:.{digits}f}")
                plt.close(fig)

    def test_connectivity_arrows_and_proportional_widths(self):
        fig = gen.make_figure(2, lab)
        self.assertEqual(len(fig.axes), 2)
        for ax, count in zip(fig.axes, (3, 2)):
            arrows = [patch for patch in ax.patches if isinstance(patch, FancyArrowPatch)]
            self.assertEqual(len(arrows), count)
            for j, arrow in enumerate(arrows):
                self.assertEqual(arrow.get_gid(), f"edge-{j}-1")
                path = arrow.get_path().vertices
                self.assertLess(path[0, 0], path[2, 0])  # Source on the left, target on the right.
                close(arrow.get_linewidth(), 12 * self.A[1, j])
                self.assertIn(f"{self.A[1, j]:.6f}", [text.get_text() for text in ax.texts])

    def test_output_bar_values_common_range_and_zero_line(self):
        fig = gen.make_figure(5, lab)
        charts = [(ax, bars) for ax in fig.axes for bars in ax.containers
                  if isinstance(bars, BarContainer)]
        self.assertEqual(len(charts), 3)
        expected = [self.Z, lab["analyze"](mode="A")["Z_new"], lab["analyze"](mode="B")["Z_new"]]
        for (ax, bars), z in zip(charts, expected):
            close(ax.get_xlim(), charts[0][0].get_xlim())
            close([bar.get_width() for bar in bars], z[1])
            self.assertTrue(any(np.all(np.asarray(line.get_xdata()) == 0.) for line in ax.lines))

    def test_png_dimensions_and_reproducibility(self):
        self.assertEqual(list(gen.FIGURE_NAMES), NAMES)
        with tempfile.TemporaryDirectory() as tmp:
            runs = [Path(tmp) / name for name in ("first", "second")]
            for dest in runs:
                gen.generate_figures(lab, dest)
            for folder in (FIGURES, *runs):
                self.assertEqual({p.name for p in folder.glob("*.png")}, set(NAMES))
                for name in NAMES:
                    with self.subTest(folder=folder.name, file=name), Image.open(folder / name) as im:
                        self.assertEqual(im.format, "PNG")
                        self.assertEqual(im.size, (4800, 2700))
                        close(im.info["dpi"], [300., 300.], .01)
                        im.verify()
            # Fonts may vary across installations. Compare two runs in this environment.
            for name in NAMES:
                self.assertTrue((runs[0] / name).read_bytes() == (runs[1] / name).read_bytes(), name)


class ArtifactTests(LabCase):
    def test_notebook_sections_and_format(self):
        nb = nbformat.read(NOTEBOOK, as_version=4)
        nbformat.validate(nb)
        headings = [line for cell in nb.cells if cell.cell_type == "markdown"
                    for line in cell.source.splitlines() if line.startswith("## Experiment ")]
        topics = ["Attention Matrix Reconstruction", "Heatmap Visualization", "Token Connectivity",
                  "Layer and Head Patterns", "Attention Weight Intervention", "Value Intervention",
                  "Counterfactual Distributions", "Interactive Attention Analyzer"]
        self.assertEqual(headings, [f"## Experiment {i:02} — {t}" for i, t in enumerate(topics, 1)])

    def test_export_recalculates_from_notebook(self):
        path = ROOT / "reports/lab05-intervention-results.json"
        doc = json.loads(path.read_text(encoding="utf-8"),
                         parse_constant=lambda x: self.fail(f"Invalid JSON value {x}"))
        # Also reject finite-looking literals outside float64 range, e.g. 1e999.
        json.dumps(doc, allow_nan=False)
        c = doc["canonical_example"]
        self.assertEqual(c["tokens"], TOKENS)
        for key in ("X", "Q", "K", "V", "S", "L", "A", "Z"):
            close(c[key], self.data[key])
        close(c["row_sums"], self.A.sum(axis=1))
        close(c["column_sums"], self.A.sum(axis=0))
        for name, expected in [("weight_intervention", lab["analyze"]("A")),
                               ("value_intervention", lab["analyze"]("B")),
                               ("joint_intervention", lab["analyze"]("C")),
                               ("counterfactual_distributions", lab["counterfactual"]())]:
            with self.subTest(record=name):
                record = doc[name]
                for key in ("A", "V", "Z", "A_new", "V_new", "Z_new", "delta_Z"):
                    close(record[key], expected[key])
                for key in ("D_A", "D_Z", "D_max"):
                    close(record["metrics"][key], expected["metrics"][key])
                for key in ("query_index", "fixed", "modified"):
                    self.assertEqual(record[key], expected[key])
        self.assertIsNone(doc["entropy_results"]["single_source_example"]["normalized"])
        self.assertEqual(doc["validation"]["status"], "PASS")
        regenerated = gen.build_results(lab)
        self.assertEqual(doc["shape_checks"], regenerated["shape_checks"])
        for key in ("retained_attention_mass", "omitted_attention_mass"):
            close(doc["connectivity"][key], regenerated["connectivity"][key])
        for key in ("layer_patterns", "head_patterns"):
            self.assertIs(doc[key]["synthetic"], True)
            close(doc[key]["weights"], regenerated[key]["weights"])
        close(doc["head_mean"], regenerated["head_mean"])
        for key in ("max_weights", "entropy_nats", "normalized"):
            close(doc["entropy_results"][key], regenerated["entropy_results"][key])
        for key, check in doc["validation"]["checks"].items():
            self.assertLessEqual(check["max_abs_error"], check["atol"], key)


if __name__ == "__main__":
    unittest.main()
