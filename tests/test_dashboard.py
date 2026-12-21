"""Smoke tests for the dashboard's published data and Streamlit controls."""

from base64 import b64decode
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs

from streamlit.testing.v1 import AppTest
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.data_sources import EXTENDED_100K_RESULTS, FIGURES, H2, M21, MODEL_MANIFEST, SITES, TRANSFER, raster_download
from dashboard.data_sources import BASELINE_MAP_VALIDATION, DATA, SCORECARD_CUTOFF_CURVES, TEST_CUTOFF_TRADEOFF_CURVES
from dashboard.figures import CAPTIONS, catalog, preview_path
from dashboard.methods import (
    ALL_EVENTS, EVENT_HOLDOUTS, ORIGINAL_HOLDOUTS, RERUN, RERUN_FOLDS,
    cutoff_curve, held_out_event_scores, leaderboard,
)
from dashboard.model_index import MODELS
from dashboard.predictor_audit import RELEASED_INPUTS, STUDIES, STUDY_INPUTS, study_counts
from dashboard.predictors import INDIA, SCREEN, TRIALS, predictor_trials
from dashboard.prepare_scorecard_cutoffs import best_cutoff
from dashboard.site_errors import load_test_cutoff_changes, load_test_errors
from dashboard.sites import (
    ALL_SCORECARD_SITES, ARCHIVE_100K, BEST_CUTOFF_RESULTS, BONN_RESULTS, HIGHLIGHT_SITES, MAP_PAIRS, SCORECARD_METRICS,
    SCORECARD_MODELS, STUDY_SITES, load_preview, make_map, scorecard_scores,
)
from dashboard.swipe_map import swipe_payload
from dashboard.training import ADDED_PIN_COLOR, EARLIER_PIN_COLOR, FOCUSED_PIN_COLOR

ROOT = Path(__file__).resolve().parents[1]
TEST_CUTOFF_CHANGE_COUNTS = {
    "yeoju": {"A": (9854, 0, 6175, 0), "E": (17761, 0, 8724, 0), "100k": (0, 1194, 0, 1440)},
    "england": {"A": (0, 40, 0, 49), "E": (0, 22, 0, 31), "100k": (0, 0, 0, 2)},
    "sao_paulo": {"A": (2, 0, 0, 0), "E": (15, 0, 10, 0), "100k": (21, 0, 18, 0)},
    "oman": {"A": (0, 6, 0, 31), "E": (0, 6, 0, 34), "100k": (0, 8, 0, 27)},
}
TEST_CUTOFF_CHANGE_LABELS = ["Floods recovered", "Newly missed floods", "False alarms added", "False alarms removed"]


class DashboardTest(unittest.TestCase):
    def assert_page_loads(self, app):
        self.assertFalse(app.exception, [element.message for element in app.exception])
        self.assertFalse(app.error, [element.value for element in app.error])

    def test_site_picker_uses_each_sites_published_scores_and_downloads(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        reference = pd.read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"]).set_index(["site", "model"])
        for site in STUDY_SITES:
            app.selectbox(key="study_area").select(site).run()
            self.assert_page_loads(app)
            self.assertEqual(app.subheader[0].value, STUDY_SITES[site])
            self.assertEqual(app.metric[0].value, f"{reference.loc[(site, 'A'), 'accuracy']:.2%}")
            self.assertEqual(app.metric[1].value, f"{reference.loc[(site, 'E'), 'accuracy']:.2%}")
            self.assertEqual([button.proto.url for button in app.get("link_button")],
                             [raster_download(site, model) for model in ("A", "E")])
        for mode in ("Cutoff agreement", "Published figure"):
            app.radio(key="map_view").set_value(mode).run()
            self.assert_page_loads(app)
        self.assertTrue(app.get("image") or app.get("imgs"))

    def test_four_site_scorecard_uses_the_locked_results(self):
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params["panel"] = "scorecard"
        app.run()
        reference = pd.read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"]).set_index(["site", "model"])
        archive = pd.read_csv(ARCHIVE_100K).query('model_key == "more" and cutoff_policy == "india_locked"')
        additional = pd.read_csv(EXTENDED_100K_RESULTS)
        scorecard_100k = pd.concat([archive.rename(columns={"region": "site"}), additional]).set_index("site")
        for metric in SCORECARD_METRICS:
            with self.subTest(metric=metric), patch("dashboard.comparison_share.copy_button") as copy:
                app.selectbox(key="scorecard_metric").select(metric).run()
                self.assert_page_loads(app)
                table = app.dataframe[0].value.set_index("Study area")
                self.assertEqual(table.index.tolist(), list(HIGHLIGHT_SITES.values()))
                for site, label in HIGHLIGHT_SITES.items():
                    for model in ("A", "E"):
                        self.assertEqual(table.loc[label, f"Model {model}"], reference.loc[(site, model), metric])
                    self.assertEqual(table.loc[label, "Labeled test locations"], reference.loc[(site, "A"), "n"])
                    self.assertEqual(table.loc[label, "Extra Trees 100k"], scorecard_100k.loc[site, metric])
                if metric == "accuracy":
                    self.assertEqual(table["Published result"].tolist(), [
                        "84.93% bal. accuracy 🟢 100k", "80.00% accuracy 🟢 A/E/100k",
                        "72.48% accuracy 🟢 A/E/100k", "83.00% accuracy",
                    ])
                else:
                    self.assertNotIn("Published result", table)
                query = parse_qs(copy.call_args.kwargs["data"]["query"])
                self.assertEqual(query, {"panel": ["scorecard"], "metric": [metric]})

    def test_all_site_scorecard_includes_archived_sites_and_shares_the_metric(self):
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(panel="all-sites", metric="recall")
        with patch("dashboard.comparison_share.copy_button") as copy:
            app.run()
            self.assert_page_loads(app)
            self.assertEqual(app.radio(key="comparison_view").value, "All-site scorecard")
            table = app.dataframe[0].value.set_index("Study area")
            self.assertEqual(table.index.tolist(), list(ALL_SCORECARD_SITES.values()))
            self.assertEqual(len(table), 13)
            self.assertTrue(table["Extra Trees 100k"].notna().all())
            bonn = pd.read_csv(BONN_RESULTS).set_index("model")
            for model, row in bonn.iterrows():
                self.assertEqual(table.loc["Bonn, Germany", f"Model {model}"], row.caught_flood / row.actual_flood)
            self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]),
                             {"panel": ["all-sites"], "metric": ["recall"]})
            app.radio(key="comparison_view").set_value("Benchmark highlights").run()
            self.assertEqual(app.selectbox(key="scorecard_metric").value, "recall")

    def test_all_site_published_comparisons_follow_the_selected_cutoff(self):
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params["panel"] = "all-sites"
        app.run()
        for policy, expected in (("locked", "83.00% accuracy"), ("test_best", "83.00% accuracy 🟢 E")):
            with self.subTest(policy=policy):
                app.radio(key="scorecard_cutoff").set_value(policy).run()
                self.assert_page_loads(app)
                published = app.dataframe[0].value.set_index("Study area")["Published result"]
                self.assertEqual(published.size, 13)
                self.assertTrue(published.notna().all())
                self.assertEqual(published[ALL_SCORECARD_SITES["oman"]], expected)
                self.assertEqual(published[ALL_SCORECARD_SITES["italy"]], "0.812 ROC-AUC")
                self.assertEqual(published[ALL_SCORECARD_SITES["busan"]], "0.835 ROC-AUC")
                self.assertEqual(published[ALL_SCORECARD_SITES["bonn"]], "Flood map only")
                expected_yeoju = "84.93% bal. accuracy 🟢 " + ("A/E/100k" if policy == "test_best" else "100k")
                self.assertEqual(published[ALL_SCORECARD_SITES["yeoju"]], expected_yeoju)

    def test_best_cutoff_uses_score_breakpoints_and_keeps_a_tied_india_cutoff(self):
        flood = np.array([False, False, True, True])
        scores = np.array([0.00, 0.0525, 0.0526, 0.07])
        self.assertEqual(best_cutoff(flood, scores, 0.26), 0.0525)
        self.assertEqual(best_cutoff(flood, scores, 0.05255), 0.05255)

    def test_cutoff_curves_include_both_cutoffs_and_match_all_39_benchmarks(self):
        curves = pd.read_csv(SCORECARD_CUTOFF_CURVES).set_index(["site", "model", "cutoff"])
        best = pd.read_csv(BEST_CUTOFF_RESULTS)
        self.assertTrue(curves.index.is_unique)
        self.assertEqual(len(curves.groupby(level=["site", "model"])), 39)
        for row in best.itertuples():
            locked = curves.loc[(row.site, row.model, row.locked_cutoff)]
            peak = curves.loc[(row.site, row.model, row.cutoff)]
            self.assertAlmostEqual(locked.accuracy, row.locked_accuracy)
            np.testing.assert_allclose(peak, [row.accuracy, row.f1, row.caught_flood, row.false_alarms])

        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(panel="all-sites", cutoff="test_best")
        app.run()
        app.selectbox(key="scorecard_curve_site").select("oman").run()
        app.select_slider(key="shared_score_cutoff").set_value(0.53375).run()
        self.assertEqual(app.dataframe[1].value.columns.tolist(), ["Model A", "Model E"])
        app.toggle(key="scorecard_cutoff_100k").set_value(True).run()
        self.assert_page_loads(app)
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        traces = spec["data"]
        self.assertEqual([trace["name"] for trace in traces[::2]], list(SCORECARD_MODELS.values()))
        self.assertEqual(traces[3]["x"], [0.25, 0.53375])
        self.assertEqual(traces[5]["x"][0], 0.26)
        self.assertEqual(spec["layout"]["shapes"][0]["x0"], 0.53375)
        result = app.dataframe[1].value
        for model, label in SCORECARD_MODELS.items():
            expected = curves.loc[("oman", model, 0.53375)]
            self.assertEqual(result[label].tolist(), [f"{expected.accuracy:.2%}", f"{expected.f1:.3f}",
                                                     f"{expected.caught_flood:,.0f}", f"{expected.false_alarms:,.0f}"])
        self.assertIn("**Model E** · 150,000 Indian training rows · 19 predictor families", [item.value for item in app.caption])
        self.assertFalse(any("India-locked cutoff 0." in item.value for item in app.caption))

    def test_cutoffs_page_offers_the_same_optional_external_overlay(self):
        app = AppTest.from_string("from dashboard.methods import render_cutoffs\nrender_cutoffs()").run()
        self.assertFalse(app.toggle(key="cutoffs_cutoff_100k").value)
        app.toggle(key="cutoffs_cutoff_100k").set_value(True).run()
        self.assert_page_loads(app)
        plot = json.loads(app.get("plotly_chart")[-1].proto.spec)
        self.assertEqual([trace["name"] for trace in plot["data"][::2]], list(SCORECARD_MODELS.values()))
        self.assertEqual(app.slider(key="trial_cutoff_A").value, 0.24)

    def test_best_accuracy_view_uses_the_saved_sweeps_and_shares_the_policy(self):
        best = pd.read_csv(BEST_CUTOFF_RESULTS).set_index(["site", "model"])
        released = pd.read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"]).query('model in ["A", "E"]')
        locked = scorecard_scores(released).set_index(["site", "model"]).loc[best.index]
        self.assertEqual(len(best), 39)
        self.assertTrue(best.index.is_unique)
        self.assertEqual(best.groupby("model").size().to_dict(), {"100k": 13, "A": 13, "E": 13})
        self.assertTrue(best.accuracy.ge(locked.accuracy).all())
        np.testing.assert_allclose(best.roc_auc, locked.roc_auc)
        np.testing.assert_array_equal(best.n, locked.n)

        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(panel="all-sites", cutoff="test_best")
        with patch("dashboard.comparison_share.copy_button") as copy:
            app.run()
            self.assert_page_loads(app)
            table = app.dataframe[0].value.set_index("Study area")
            for (site, model), record in best.iterrows():
                self.assertEqual(table.loc[ALL_SCORECARD_SITES[site], SCORECARD_MODELS[model]], record.accuracy)
            self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]),
                             {"panel": ["all-sites"], "metric": ["accuracy"], "cutoff": ["test_best"]})

            app.radio(key="comparison_view").set_value("Benchmark highlights").run()
            app.selectbox(key="scorecard_metric").select("cutoff").run()
            self.assert_page_loads(app)
            table = app.dataframe[0].value.set_index("Study area")
            self.assertEqual(table.loc[HIGHLIGHT_SITES["oman"], SCORECARD_MODELS["100k"]], 0.73125)
            self.assertEqual(table.loc[SITES["england"], SCORECARD_MODELS["100k"]],
                             best.loc[("england", "100k"), "cutoff"])

    def test_scorecard_rows_open_each_map_and_keep_the_metric(self):
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(panel="scorecard", metric="f1")
        app.run()
        for row, (site, label) in enumerate(HIGHLIGHT_SITES.items()):
            with self.subTest(site=site):
                # Send a grid selection event from the same widget state as a browser click.
                state = app._tree.get_widget_states()
                state.widgets.add(id=app.dataframe[0].proto.id, string_value=json.dumps({
                    "selection": {"rows": [], "columns": [], "cells": [[row, "Study area"]]},
                }))
                app._run(state)
                self.assert_page_loads(app)
                self.assertEqual(app.selectbox(key="study_area").value, site)
                self.assertEqual(app.subheader[0].value, label)
                self.assertTrue(app.get("plotly_chart"))

                app.radio(key="comparison_view").set_value("Benchmark highlights").run()
                self.assertEqual(app.selectbox(key="scorecard_metric").value, "f1")
                self.assertEqual(app.dataframe[0].value["Study area"].tolist(), list(HIGHLIGHT_SITES.values()))

    def test_shared_comparison_links_restore_map_and_error_filters(self):
        for site in STUDY_SITES:
            with self.subTest(site=site), patch("dashboard.comparison_share.copy_button") as copy:
                expected = {"site": [site], "map": ["Show test errors"], "model": ["Only E"],
                            "missed": ["1"], "alarms": ["0"]}
                app = AppTest.from_file(str(ROOT / "app.py"))
                app.query_params.update(expected)
                app.run()
                self.assert_page_loads(app)
                self.assertEqual(app.selectbox(key="study_area").value, site)
                self.assertEqual(app.radio(key="map_view").value, "Show test errors")
                self.assertEqual(app.radio(key="error_model_filter").value, "Only E")
                self.assertTrue(app.checkbox(key="show_missed_floods").value)
                self.assertFalse(app.checkbox(key="show_false_alarms").value)
                self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]), expected)

                app.radio(key="comparison_view").set_value("Benchmark highlights").run()
                app.radio(key="comparison_view").set_value("Study area").run()
                self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]), expected)
                app.checkbox(key="show_false_alarms").check().run()
                self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]), expected | {"alarms": ["1"]})

        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(site="laos", map="invalid", model="invalid", metric="invalid")
        app.run()
        self.assert_page_loads(app)
        self.assertEqual(app.selectbox(key="study_area").value, "yeoju")
        self.assertEqual(app.selectbox(key="study_area").options, list(STUDY_SITES.values()))
        self.assertEqual(app.radio(key="map_view").value, "Scores")

    def test_swipe_uses_the_aligned_preview_scores_and_locked_cutoffs(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        app.radio(key="map_view").set_value("A/E swipe").run()
        for site in STUDY_SITES:
            app.selectbox(key="study_area").select(site).run()
            self.assert_page_loads(app)
            self.assertTrue(any("Drag the divider" in item.value for item in app.caption))
            preview = load_preview(site)
            cutoffs = {model: MODEL_MANIFEST["models"][model]["cutoff"] for model in ("A", "E")}
            payload = swipe_payload(preview, cutoffs)
            self.assertEqual(payload["lon"], preview["lon"].tolist())
            self.assertEqual(payload["lat"], preview["lat"].tolist())
            self.assertTrue(np.all(np.diff(payload["lon"]) > 0))
            self.assertTrue(np.all(np.diff(payload["lat"]) < 0))
            for model in ("A", "E"):
                scores = np.frombuffer(b64decode(payload["scores"][model]), dtype="<f8")
                np.testing.assert_array_equal(scores.reshape(preview[model].shape), preview[model])
                self.assertEqual(payload["cutoffs"][model], MODEL_MANIFEST["models"][model]["cutoff"])

    def test_study_area_100k_pairs_use_aligned_scores_and_lock_the_cutoffs(self):
        audit = json.loads(BASELINE_MAP_VALIDATION.read_text())["regions"]
        expected_coverage = {"yeoju": 39_132, "england": 104_431, "sao_paulo": 65_177, "oman": 440_275}
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        self.assertFalse(app.toggle(key="show_100k_maps").value)
        app.toggle(key="show_100k_maps").set_value(True).run()
        self.assertEqual(app.selectbox(key="map_pair").value, "ae")
        app.radio(key="map_view").set_value("A/E swipe").run()
        with patch("dashboard.comparison_share.copy_button") as copy, patch("dashboard.swipe_map.swipe_component") as swipe:
            for site in STUDY_SITES:
                app.selectbox(key="study_area").select(site).run()
                preview = load_preview(site, True)
                self.assertEqual(audit[site]["above_cutoff"], expected_coverage[site])
                self.assertEqual(audit[site]["cutoff"], 0.26)
                np.testing.assert_array_equal(np.isfinite(preview["100k"]), np.isfinite(preview["A"]))
                for pair, name, cutoff in (("a-100k", "A", 0.24), ("e-100k", "E", 0.25)):
                    with self.subTest(site=site, pair=pair):
                        app.selectbox(key="map_pair").select(pair).run()
                        self.assert_page_loads(app)
                        self.assertEqual(app.dataframe[0].value["Score cutoff"].tolist(), [cutoff, 0.26])
                        self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]),
                                         {"site": [site], "map": ["A/E swipe"], "pair": [pair]})
                        self.assertEqual([button.proto.url for button in app.get("link_button")],
                                         [raster_download(site, model) for model in (name, "100k")])
                        payload = swipe.call_args.kwargs["data"]
                        self.assertEqual(payload["cutoffs"], {name: cutoff, "100k": 0.26})
                        scores = np.frombuffer(b64decode(payload["scores"]["100k"]), dtype="<f8")
                        np.testing.assert_array_equal(scores.reshape(preview[name].shape), preview["100k"])
                        agreement = make_map(site, "Cutoff agreement", payload["cutoffs"])
                        flags = (preview[name] > cutoff).astype(float) + 2 * (preview["100k"] > 0.26)
                        flags[~np.isfinite(preview["100k"])] = np.nan
                        np.testing.assert_array_equal(agreement.data[0].z, flags)

        link = AppTest.from_file(str(ROOT / "app.py"))
        link.query_params.update(site="england", map="Scores", pair="e-100k", cutoff="test_best")
        link.run()
        self.assert_page_loads(link)
        self.assertTrue(link.toggle(key="show_100k_maps").value)
        self.assertEqual(link.selectbox(key="map_pair").value, "e-100k")
        self.assertEqual(link.dataframe[0].value["Score cutoff"].tolist(), [0.25, 0.26])

    def test_study_area_best_cutoffs_drive_the_shared_view_and_map(self):
        best = pd.read_csv(BEST_CUTOFF_RESULTS).set_index(["site", "model"])
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(cutoff="test_best", map="A/E swipe")
        with patch("dashboard.comparison_share.copy_button") as copy, patch("dashboard.swipe_map.swipe_component") as swipe:
            app.run()
            for site in STUDY_SITES:
                with self.subTest(site=site):
                    app.selectbox(key="study_area").select(site).run()
                    self.assert_page_loads(app)
                    models = best.loc[site].loc[["A", "E"]]
                    cutoffs = models.cutoff.to_dict()
                    self.assertEqual([card.value for card in app.metric[:2]],
                                     [f"{accuracy:.2%}" for accuracy in models.accuracy])
                    self.assertEqual(app.dataframe[0].value["Score cutoff"].tolist(), list(cutoffs.values()))
                    self.assertEqual(swipe.call_args.kwargs["data"]["cutoffs"], cutoffs)
                    self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]),
                                     {"site": [site], "map": ["A/E swipe"], "cutoff": ["test_best"]})
                    preview = load_preview(site)
                    expected = (preview["A"] > cutoffs["A"]).astype(float) + 2 * (preview["E"] > cutoffs["E"])
                    expected[~np.isfinite(preview["A"]) | ~np.isfinite(preview["E"])] = np.nan
                    np.testing.assert_array_equal(make_map(site, "Cutoff agreement", cutoffs).data[0].z, expected)

            app.radio(key="comparison_view").set_value("Benchmark highlights").run()
            self.assertEqual(app.radio(key="scorecard_cutoff").value, "test_best")
            captions = [item.value for item in app.caption]
            self.assertIn("**Model A** · 150,000 Indian training rows · 17 predictor families", captions)
            self.assertIn("**Model E** · 150,000 Indian training rows · 19 predictor families", captions)
            self.assertIn("**Extra Trees 100k** · 100,000 Indian training rows · 15 predictor families", captions)
            app.radio(key="scorecard_cutoff").set_value("locked").run()
            locked = [item.value for item in app.caption]
            for cutoff in ("0.24", "0.25", "0.26"):
                self.assertTrue(any(item.endswith(f"India-locked cutoff {cutoff}") for item in locked))

    def test_oman_point_agreement_and_errors_match_the_archived_cutoffs(self):
        points = pd.read_csv(DATA / "oman_test_points.csv", float_precision="round_trip")
        self.assertEqual((len(points), points.flood.sum()), (82, 41))
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(site="oman", map="Cutoff agreement")
        app.run()
        self.assertEqual(app.selectbox(key="study_area").value, "oman")
        self.assertEqual([button.proto.url for button in app.get("link_button")],
                         [raster_download("oman", model) for model in ("A", "E")])
        for policy in ("locked", "test_best"):
            app.radio(key="scorecard_cutoff").set_value(policy).run()
            app.radio(key="map_view").set_value("Cutoff agreement").run()
            self.assert_page_loads(app)
            metrics = app.dataframe[0].value
            for name, short in (("Model A", "A"), ("Model E", "E")):
                call = points[f"{short}_score"] > metrics.loc[name, "Score cutoff"]
                self.assertAlmostEqual((call == points.flood).mean(), metrics.loc[name, "Accuracy"])
            with patch("dashboard.site_errors.st.download_button", wraps=st.download_button) as download:
                app.radio(key="map_view").set_value("Show test errors").run()
            self.assert_page_loads(app)
            self.assertEqual(download.call_count, 1)
            errors = pd.read_csv(StringIO(download.call_args.kwargs["data"]))
            for name in ("A", "E"):
                results = errors[f"model_{name.lower()}_prediction"]
                missed = ((errors.reference_label == "Flood") & (results == "Dry")).sum()
                alarms = ((errors.reference_label == "Dry") & (results == "Flood")).sum()
                self.assertEqual(missed, metrics.loc[f"Model {name}", "Missed floods"])
                self.assertEqual(f"{alarms} / 41", metrics.loc[f"Model {name}", "False alarms"])

    def test_cutoff_comparisons_use_full_grid_counts_and_two_preview_maps(self):
        valid_cells = {"yeoju": 160409, "england": 394505, "sao_paulo": 386400, "oman": 440640}
        flagged = {
            "yeoju": {
                "ae": [[26491, 23800, 22030], [33459, 33877, 30205]],
                "a-100k": [[26491, 39132, 25705], [33459, 37683, 30540]],
                "e-100k": [[23800, 39132, 22695], [33877, 37683, 29441]],
            },
            "england": {
                "ae": [[81593, 87905, 70500], [53925, 73286, 49507]],
                "a-100k": [[81593, 104431, 71556], [53925, 103962, 51266]],
                "e-100k": [[87905, 104431, 69610], [73286, 103962, 61636]],
            },
            "sao_paulo": {
                "ae": [[53858, 44750, 36490], [57644, 72542, 49428]],
                "a-100k": [[53858, 65177, 45967], [57644, 100293, 54014]],
                "e-100k": [[44750, 65177, 35578], [72542, 100293, 57559]],
            },
            "oman": {
                "ae": [[439635, 427986, 427965], [170425, 154206, 143291]],
                "a-100k": [[439635, 440275, 439580], [170425, 166312, 124610]],
                "e-100k": [[427986, 440275, 427965], [154206, 166312, 122518]],
            },
        }
        best = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip").set_index(["site", "model"])
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(site="oman", map="Compare cutoffs", cutoff="test_best")
        app.run()
        self.assertEqual(app.selectbox(key="study_area").value, "oman")
        self.assertFalse(app.toggle(key="show_100k_maps").value)
        with patch("dashboard.comparison_share.copy_button") as copy:
            for pair, (left, right) in MAP_PAIRS.items():
                if pair != "ae":
                    app.toggle(key="show_100k_maps").set_value(True).run()
                    app.selectbox(key="map_pair").select(pair).run()
                for site in STUDY_SITES:
                    with self.subTest(site=site, pair=pair):
                        app.selectbox(key="study_area").select(site).run()
                        self.assert_page_loads(app)
                        self.assertEqual(app.radio(key="map_view").value, "Compare cutoffs")
                        shared = {"site": [site], "map": ["Compare cutoffs"]}
                        if pair != "ae":
                            shared["pair"] = [pair]
                        self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]), shared)
                        self.assertEqual([button.proto.url for button in app.get("link_button")],
                                         [raster_download(site, model) for model in (left, right)])
                        table = app.dataframe[0].value
                        self.assertEqual(table["Cutoff policy"].tolist(), ["India-locked", "Best on test sample"])
                        np.testing.assert_allclose(table[[f"{left} flags", f"{right} flags", "Both flag"]],
                                                   np.array(flagged[site][pair]) / valid_cells[site])
                        chart = json.loads(app.get("plotly_chart")[0].proto.spec)
                        self.assertEqual([trace["xaxis"] for trace in chart["data"]], ["x", "x2"])
                        locked = {"A": .24, "E": .25, "100k": .26}
                        cutoffs = ((locked[left], locked[right]),
                                   tuple(float(best.loc[(site, model), "cutoff"]) for model in (left, right)))
                        preview = load_preview(site, right == "100k")
                        a, b = preview[left], preview[right]
                        for trace, (left_cutoff, right_cutoff) in zip(chart["data"], cutoffs, strict=True):
                            payload = trace["z"]
                            flags = np.frombuffer(b64decode(payload["bdata"]), dtype=payload["dtype"]).reshape(a.shape)
                            expected = (a > left_cutoff).astype(float) + 2 * (b > right_cutoff)
                            expected[~np.isfinite(a) | ~np.isfinite(b)] = np.nan
                            np.testing.assert_array_equal(flags, expected)

        app.toggle(key="show_100k_maps").set_value(False).run()
        self.assertEqual(app.dataframe[0].value.columns.tolist(), ["Cutoff policy", "A flags", "E flags", "Both flag"])
        app.radio(key="map_view").set_value("Scores").run()
        self.assertEqual(app.radio(key="scorecard_cutoff").value, "test_best")

        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(site="sao_paulo", map="Compare cutoffs", pair="e-100k")
        app.run()
        self.assert_page_loads(app)
        self.assertTrue(app.toggle(key="show_100k_maps").value)
        self.assertEqual(app.selectbox(key="map_pair").value, "e-100k")
        self.assertEqual(app.dataframe[0].value.columns.tolist(), ["Cutoff policy", "E flags", "100k flags", "Both flag"])

    def test_cutoff_changes_use_full_grid_counts_and_map_each_transition(self):
        expected = {
            "yeoju": (160409, {"A": (6968, 0), "E": (10077, 0), "100k": (0, 1449)}),
            "england": (394505, {"A": (0, 27668), "E": (0, 14619), "100k": (0, 469)}),
            "sao_paulo": (386400, {"A": (3786, 0), "E": (27792, 0), "100k": (35116, 0)}),
            "oman": (440640, {"A": (0, 269210), "E": (0, 273780), "100k": (0, 273963)}),
        }
        best = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip").set_index(["site", "model"])
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(map="Compare cutoffs", pair="e-100k")
        app.run()
        self.assertFalse(app.toggle(key="show_cutoff_changes").value)
        app.toggle(key="show_cutoff_changes").set_value(True).run()
        with patch("dashboard.comparison_share.copy_button") as copy:
            for site, (cells, counts) in expected.items():
                app.selectbox(key="study_area").select(site).run()
                for model, (new, removed) in counts.items():
                    with self.subTest(site=site, model=model):
                        app.radio(key="cutoff_change_model").set_value(model).run()
                        self.assert_page_loads(app)
                        self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]),
                                         {"site": [site], "map": ["Compare cutoffs"], "change": [model]})
                        table = app.dataframe[0].value
                        self.assertEqual(table["Change"].tolist(), ["Newly flagged", "No longer flagged"])
                        self.assertEqual(table["Cells"].tolist(), [new, removed])
                        np.testing.assert_allclose(table["Share of grid"], np.array([new, removed]) / cells)
                        self.assertEqual(app.get("link_button")[0].proto.url, raster_download(site, model))

                        record = best.loc[(site, model)]
                        self.assertIn(f"India-locked cutoff **{record.locked_cutoff:g}** → "
                                      f"Best on test sample **{record.cutoff:g}**", [cap.value for cap in app.caption])
                        scores = load_preview(site, model == "100k")[model]
                        chart = json.loads(app.get("plotly_chart")[0].proto.spec)
                        [trace] = chart["data"]
                        self.assertEqual(trace["colorbar"]["ticktext"], ["No longer flagged", "Unchanged", "Newly flagged"])
                        payload = trace["z"]
                        actual = np.frombuffer(b64decode(payload["bdata"]), dtype=payload["dtype"]).reshape(scores.shape)
                        previous, current = scores > float(record.locked_cutoff), scores > float(record.cutoff)
                        changes = np.select([current & ~previous, previous & ~current], [1.0, -1.0])
                        changes[~np.isfinite(scores)] = np.nan
                        np.testing.assert_array_equal(actual, changes)

        app.toggle(key="show_cutoff_changes").set_value(False).run()
        self.assertEqual(app.selectbox(key="map_pair").value, "e-100k")
        self.assertEqual(len(json.loads(app.get("plotly_chart")[0].proto.spec)["data"]), 2)

        shared = AppTest.from_file(str(ROOT / "app.py"))
        shared.query_params.update(site="england", map="Compare cutoffs", change="100k")
        shared.run()
        self.assert_page_loads(shared)
        self.assertTrue(shared.toggle(key="show_cutoff_changes").value)
        self.assertEqual(shared.radio(key="cutoff_change_model").value, "100k")
        self.assertEqual(shared.dataframe[0].value["Cells"].tolist(), [0, 469])

    def test_comparison_summary_csv_contains_selected_pair_for_both_policies(self):
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(map="Compare cutoffs", pair="a-100k")
        app.run()
        best = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip").set_index(["site", "model"])
        released = pd.read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"]).query('model in ["A", "E"]')
        locked = scorecard_scores(released).set_index(["site", "model"])
        with patch("streamlit.download_button", wraps=st.download_button) as download:
            for site in STUDY_SITES:
                app.selectbox(key="study_area").select(site).run()
                for pair, models in MAP_PAIRS.items():
                    with self.subTest(site=site, pair=pair):
                        download.reset_mock()
                        app.selectbox(key="map_pair").select(pair).run()
                        self.assert_page_loads(app)
                        download.assert_called_once()
                        args = download.call_args.kwargs
                        csv = pd.read_csv(StringIO(args["data"]), float_precision="round_trip")
                        self.assertEqual(args["file_name"], f"{site}_{'-'.join(models).lower()}_cutoff_comparison.csv")
                        self.assertEqual(csv.site.tolist(), [site] * 4)
                        self.assertEqual(csv.model.tolist(), list(models) * 2)
                        self.assertEqual(csv.cutoff_policy.tolist(), ["India-locked"] * 2 + ["Best on test sample"] * 2)
                        coverage = app.dataframe[0].value
                        np.testing.assert_allclose(csv.grid_percent_flagged,
                                                   coverage[[f"{model} flags" for model in models]].to_numpy().ravel() * 100)
                        np.testing.assert_allclose(csv.grid_percent_both_flagged, coverage["Both flag"].repeat(2) * 100)
                        np.testing.assert_allclose(csv.flagged_cells / csv.mapped_cells * 100, csv.grid_percent_flagged)
                        np.testing.assert_allclose(csv.both_flagged_cells / csv.mapped_cells * 100, csv.grid_percent_both_flagged)
                        fields = ["cutoff", "accuracy", "roc_auc", "f1", "caught_flood", "missed_flood", "false_alarms"]
                        keys = [(site, model) for model in models]
                        np.testing.assert_allclose(csv[fields], pd.concat([locked.loc[keys], best.loc[keys]])[fields])

    def test_test_error_points_match_both_cutoff_benchmarks(self):
        for policy, source in (("locked", TRANSFER / MODEL_MANIFEST["reference_metrics"]),
                               ("test_best", BEST_CUTOFF_RESULTS)):
            reference = pd.read_csv(source).set_index(["site", "model"])
            for site in SITES:
                with self.subTest(site=site, policy=policy):
                    points = load_test_errors(site, policy)
                    truth = points["flood"]
                    self.assertTrue(((truth != points["A"]) | (truth != points["E"])).all())
                    self.assertTrue(np.isfinite(points["lon"]).all() and np.isfinite(points["lat"]).all())
                    for model in ("A", "E"):
                        missed = int((truth & ~points[model]).sum())
                        alarms = int((~truth & points[model]).sum())
                        expected = reference.loc[(site, model)]
                        self.assertEqual((missed, alarms), (expected.missed_flood, expected.false_alarms))

    def test_test_error_filters_and_point_details(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        app.radio(key="map_view").set_value("Show test errors").run()
        for site in (site for site in STUDY_SITES if site in SITES):
            with self.subTest(site=site):
                app.selectbox(key="study_area").select(site).run()
                self.assert_page_loads(app)
                traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
                self.assertEqual([trace["name"] for trace in traces], ["Missed floods", "False alarms"])
                points = load_test_errors(site)
                for trace, label in zip(traces, (True, False)):
                    payload = trace["customdata"]
                    indices = np.frombuffer(b64decode(payload["bdata"]), dtype=payload["dtype"])
                    np.testing.assert_array_equal(indices, np.flatnonzero(points["flood"] == label))

                index = int(np.flatnonzero(~points["flood"])[0])
                app.session_state[f"error_points_{site}"] = {"selection": {"points": [{"customdata": index}]}}
                app.run()
                a = "Flood" if points["A"][index] else "Dry"
                e = "Flood" if points["E"][index] else "Dry"
                self.assertTrue(any(f"**Reference label** Dry · **Model A** {a} · **Model E** {e}" in item.value
                                    for item in app.markdown))

        app.checkbox(key="show_false_alarms").uncheck().run()
        [trace] = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
        self.assertEqual(trace["name"], "Missed floods")
        self.assertFalse(any("**Reference label**" in item.value for item in app.markdown))
        app.checkbox(key="show_missed_floods").uncheck().run()
        self.assertFalse(app.get("plotly_chart"))
        app.checkbox(key="show_false_alarms").check().run()
        [trace] = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
        self.assertEqual(trace["name"], "False alarms")
        self.assert_page_loads(app)

    def test_test_error_model_filter_composes_with_error_types(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        app.radio(key="map_view").set_value("Show test errors").run()
        for site in (site for site in STUDY_SITES if site in SITES):
            app.selectbox(key="study_area").select(site).run()
            points = load_test_errors(site)
            expected_outcomes = {
                "Only A": (False, True),
                "Only E": (True, False),
                "Both": (False, False),
            }
            for choice, (a_correct, e_correct) in expected_outcomes.items():
                with self.subTest(site=site, choice=choice):
                    app.radio(key="error_model_filter").set_value(choice).run()
                    truth = points["flood"]
                    matches = ((points["A"] == truth) == a_correct) & ((points["E"] == truth) == e_correct)
                    for missed_only in (False, True):
                        with patch("dashboard.site_errors.st.download_button", wraps=st.download_button) as download:
                            app.checkbox(key="show_false_alarms").set_value(not missed_only).run()
                        self.assert_page_loads(app)
                        expected = {}
                        for label, actual in (("Missed floods", True), ("False alarms", False)):
                            ids = np.flatnonzero(matches & (truth == actual))
                            if len(ids) and (actual or not missed_only):
                                expected[label] = ids
                        actual = {}
                        for chart in app.get("plotly_chart"):
                            for trace in json.loads(chart.proto.spec)["data"]:
                                payload = trace["customdata"]
                                actual[trace["name"]] = np.frombuffer(b64decode(payload["bdata"]), dtype=payload["dtype"])
                        self.assertEqual(actual.keys(), expected.keys())
                        for label, indices in actual.items():
                            np.testing.assert_array_equal(indices, expected[label])
                        if not expected:
                            self.assertIn("No test points match these filters.", [item.value for item in app.caption])
                            self.assertFalse(app.get("download_button"))
                            download.assert_not_called()
                            continue

                        [button] = app.get("download_button")
                        self.assertEqual(button.proto.label, "Download CSV")
                        download.assert_called_once()
                        args = download.call_args.kwargs
                        self.assertEqual(args["file_name"], f"{site}_test_errors.csv")
                        self.assertEqual(args["mime"], "text/csv")
                        indices = np.sort(np.concatenate(list(expected.values())))
                        exported = pd.read_csv(StringIO(args["data"]), float_precision="round_trip")
                        pd.testing.assert_frame_equal(exported, pd.DataFrame({
                            "latitude": points["lat"][indices],
                            "longitude": points["lon"][indices],
                            "reference_label": np.where(truth[indices], "Flood", "Dry"),
                            "model_a_prediction": np.where(points["A"][indices], "Flood", "Dry"),
                            "model_e_prediction": np.where(points["E"][indices], "Flood", "Dry"),
                        }))

    def test_test_errors_support_100k_pairs_and_export_selected_predictions(self):
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(map="Show test errors", pair="e-100k", model="Only 100k", cutoff="test_best")
        app.run()
        self.assertEqual(app.radio(key="error_model_filter").value, "Only 100k")
        self.assertEqual(app.radio(key="scorecard_cutoff").value, "test_best")
        best = pd.read_csv(BEST_CUTOFF_RESULTS).set_index(["site", "model"])
        released = pd.read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"]).query('model in ["A", "E"]')
        locked = scorecard_scores(released).set_index(["site", "model"])
        with patch("streamlit.download_button", wraps=st.download_button) as download:
            for site in STUDY_SITES:
                app.selectbox(key="study_area").select(site).run()
                for pair in ("a-100k", "e-100k"):
                    models = MAP_PAIRS[pair]
                    app.selectbox(key="map_pair").select(pair).run()
                    for policy, reference in (("locked", locked), ("test_best", best)):
                        with self.subTest(site=site, pair=pair, policy=policy):
                            points = load_test_errors(site, policy, models)
                            truth = points["flood"]
                            for model in models:
                                row = reference.loc[(site, model)]
                                self.assertEqual((int((truth & ~points[model]).sum()), int((~truth & points[model]).sum())),
                                                 (row.missed_flood, row.false_alarms))
                            rows = (truth != points["100k"]) & (truth == points[models[0]])
                            download.reset_mock()
                            app.radio(key="scorecard_cutoff").set_value(policy).run()
                            self.assert_page_loads(app)
                            self.assertIn("Only 100k", app.radio(key="error_model_filter").options)
                            if not rows.any():
                                download.assert_not_called()
                                continue
                            download.assert_called_once()
                            csv = pd.read_csv(StringIO(download.call_args.kwargs["data"]), float_precision="round_trip")
                            self.assertEqual(len(csv), rows.sum())
                            self.assertTrue(csv.reference_label.ne(csv.model_100k_prediction).all())
                            self.assertTrue(csv.reference_label.eq(csv[f"model_{models[0].lower()}_prediction"]).all())

        app.radio(key="error_model_filter").set_value("Only E").run()
        app.selectbox(key="map_pair").select("a-100k").run()
        self.assertEqual(app.radio(key="error_model_filter").value, "All errors")

    def test_test_point_cutoff_changes_match_archived_predictions_for_every_site_and_model(self):
        labels = TEST_CUTOFF_CHANGE_LABELS
        best = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip").set_index(["site", "model"])
        released = pd.read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"]).query('model in ["A", "E"]')
        locked = scorecard_scores(released).set_index(["site", "model"])
        tradeoffs = {"yeoju": "Extra Trees 100k", "england": "Model A"}
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(map="Show test errors", pair="e-100k", cutoff="test_best")
        app.run()
        self.assertFalse(app.toggle(key="show_test_cutoff_changes").value)
        app.toggle(key="show_test_cutoff_changes").set_value(True).run()
        with patch("dashboard.comparison_share.copy_button") as copy:
            for site in STUDY_SITES:
                app.selectbox(key="study_area").select(site).run()
                expected = {"Change": [*labels, "Accuracy change (pp)", "Flood F1 change"]}
                for model, name in SCORECARD_MODELS.items():
                    before, after = locked.loc[(site, model)], best.loc[(site, model)]
                    expected[name] = [*TEST_CUTOFF_CHANGE_COUNTS[site][model],
                                      100 * (after.accuracy - before.accuracy), after.f1 - before.f1]
                expected = pd.DataFrame(expected)
                for model in SCORECARD_MODELS:
                    with self.subTest(site=site, model=model):
                        app.radio(key="test_cutoff_change_model").set_value(model).run()
                        self.assert_page_loads(app)
                        self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]),
                                         {"site": [site], "map": ["Show test errors"], "error_change": [model]})
                        pd.testing.assert_frame_equal(app.dataframe[0].value, expected)
                        notices = [cap.value for cap in app.caption if cap.value.startswith("Accuracy rose while flood F1 fell")]
                        self.assertEqual(notices, [f"Accuracy rose while flood F1 fell for **{tradeoffs[site]}**."]
                                         if site in tradeoffs else [])
                        record = best.loc[(site, model)]
                        self.assertIn(f"India-locked cutoff **{record.locked_cutoff:g}** → Best on test sample "
                                      f"**{record.cutoff:g}** · {int(record.n):,} labeled test points",
                                      [cap.value for cap in app.caption])
                        data = load_test_cutoff_changes(site, model)
                        self.assertTrue(np.all(data["locked"] != data["test_best"]))
                        cases = zip(labels, [True, True, False, False], [True, False, True, False])
                        mapped = {label: np.flatnonzero((data["flood"] == actual) & (data["test_best"] == call))
                                  for label, actual, call in cases}
                        chart = json.loads(app.get("plotly_chart")[-1].proto.spec)
                        self.assertEqual([trace["name"] for trace in chart["data"]],
                                         [label for label, points in mapped.items() if len(points)])
                        for trace in chart["data"]:
                            payload = trace["customdata"]
                            indices = np.frombuffer(b64decode(payload["bdata"]), dtype=payload["dtype"])
                            np.testing.assert_array_equal(indices, mapped[trace["name"]])

        data = load_test_cutoff_changes("oman", "100k")
        chosen = int(np.flatnonzero(~data["flood"])[0])
        app.session_state["test_cutoff_changes_oman_100k"] = {"selection": {"points": [{"customdata": chosen}]}}
        app.run()
        self.assertTrue(any("**Reference label** Dry · **India-locked** Flood · **Best on test sample** Dry" in item.value
                            for item in app.markdown))
        app.toggle(key="show_test_cutoff_changes").set_value(False).run()
        self.assertEqual(app.selectbox(key="map_pair").value, "e-100k")
        self.assertEqual(app.radio(key="scorecard_cutoff").value, "test_best")

        shared = AppTest.from_file(str(ROOT / "app.py"))
        shared.query_params.update(site="england", map="Show test errors", error_change="100k")
        shared.run()
        self.assert_page_loads(shared)
        self.assertTrue(shared.toggle(key="show_test_cutoff_changes").value)
        self.assertEqual(shared.radio(key="test_cutoff_change_model").value, "100k")
        self.assertEqual(shared.dataframe[0].value.set_index("Change").loc[labels, "Extra Trees 100k"].tolist(), [0, 0, 0, 2])

    def test_filtered_test_point_changes_export_the_same_points_shown_on_the_map(self):
        cases = [
            ("yeoju", "E", "Floods recovered", True, True, 17761),
            ("england", "100k", "False alarms removed", False, False, 2),
            ("sao_paulo", "100k", "False alarms added", False, True, 18),
            ("oman", "A", "Newly missed floods", True, False, 6),
        ]
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(map="Show test errors", error_change="100k")
        app.run()
        self.assertEqual(app.selectbox(key="test_cutoff_change_type").value, "All changes")
        with (
            patch("streamlit.download_button", wraps=st.download_button) as download,
            patch("dashboard.comparison_share.copy_button") as copy,
        ):
            for site, model, change, actual, call, count in cases:
                with self.subTest(site=site, model=model):
                    app.selectbox(key="study_area").select(site).run()
                    app.radio(key="test_cutoff_change_model").set_value(model).run()
                    comparison = app.dataframe[0].value
                    download.reset_mock()
                    app.selectbox(key="test_cutoff_change_type").select(change).run()
                    self.assert_page_loads(app)
                    pd.testing.assert_frame_equal(app.dataframe[0].value, comparison)
                    self.assertEqual(comparison.set_index("Change").loc[change, SCORECARD_MODELS[model]], count)
                    self.assertEqual(parse_qs(copy.call_args.kwargs["data"]["query"]),
                                     {"site": [site], "map": ["Show test errors"], "error_change": [model],
                                      "change_type": [change]})
                    data = load_test_cutoff_changes(site, model)
                    mask = (data["flood"] == actual) & (data["test_best"] == call)
                    [trace] = json.loads(app.get("plotly_chart")[-1].proto.spec)["data"]
                    self.assertEqual(trace["name"], change)
                    payload = trace["customdata"]
                    np.testing.assert_array_equal(np.frombuffer(b64decode(payload["bdata"]), dtype=payload["dtype"]),
                                                  np.flatnonzero(mask))
                    [points_download] = [call for call in download.call_args_list if call.args == ("Download CSV",)]
                    args = points_download.kwargs
                    suffix = change.lower().replace(" ", "_")
                    self.assertEqual(args["file_name"], f"{site}_{model.lower()}_test_cutoff_changes_{suffix}.csv")
                    pd.testing.assert_frame_equal(
                        pd.read_csv(StringIO(args["data"]), float_precision="round_trip"),
                        pd.DataFrame({"latitude": data["lat"][mask], "longitude": data["lon"][mask],
                                      "reference_label": np.where(data["flood"][mask], "Flood", "Dry"),
                                      "india_locked_prediction": np.where(data["locked"][mask], "Flood", "Dry"),
                                      "best_test_prediction": np.where(data["test_best"][mask], "Flood", "Dry"),
                                      "change_type": change}),
                    )

            download.reset_mock()
            app.selectbox(key="test_cutoff_change_type").select("Floods recovered").run()
            self.assert_page_loads(app)
            pd.testing.assert_frame_equal(app.dataframe[0].value, comparison)
            self.assertEqual(len(app.get("plotly_chart")), 1)
            self.assertEqual([call.args for call in download.call_args_list],
                             [("Download all-site cutoff changes CSV",), ("Download all-site limit CSV",)])

            download.reset_mock()
            app.selectbox(key="test_cutoff_change_type").select("All changes").run()
            [points_download] = [call for call in download.call_args_list if call.args == ("Download CSV",)]
            all_points = pd.read_csv(StringIO(points_download.kwargs["data"]))
            self.assertEqual(all_points.change_type.value_counts().to_dict(), {"Newly missed floods": 6, "False alarms removed": 31})

        shared = AppTest.from_file(str(ROOT / "app.py"))
        shared.query_params.update(site="england", map="Show test errors", error_change="100k",
                                   change_type="False alarms removed")
        shared.run()
        self.assert_page_loads(shared)
        self.assertEqual(shared.selectbox(key="test_cutoff_change_type").value, "False alarms removed")
        counts = shared.dataframe[0].value.set_index("Change").loc[TEST_CUTOFF_CHANGE_LABELS, "Extra Trees 100k"]
        self.assertEqual(counts.tolist(), [0, 0, 0, 2])

    def test_all_site_test_cutoff_changes_csv_includes_every_model_and_site(self):
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(site="oman", map="Show test errors", error_change="100k", change_type="Floods recovered")
        label = "Download all-site cutoff changes CSV"
        with patch("streamlit.download_button", wraps=st.download_button) as download:
            app.run()
            self.assert_page_loads(app)
            [all_sites] = [call for call in download.call_args_list if call.args == (label,)]
            args = all_sites.kwargs
            self.assertEqual(args["file_name"], "all_site_test_cutoff_changes.csv")
            self.assertEqual(args["mime"], "text/csv")
            csv = pd.read_csv(StringIO(args["data"]), float_precision="round_trip")
            self.assertEqual(len(csv), 12)
            pairs = [(site, model) for site in STUDY_SITES for model in SCORECARD_MODELS]
            self.assertEqual(list(zip(csv["Study area"], csv["Model"])),
                             [(STUDY_SITES[site], SCORECARD_MODELS[model]) for site, model in pairs])
            self.assertEqual(list(csv[TEST_CUTOFF_CHANGE_LABELS].itertuples(index=False, name=None)),
                             [TEST_CUTOFF_CHANGE_COUNTS[site][model] for site, model in pairs])
            cutoff_rows = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip").set_index(["site", "model"]).loc[pairs]
            np.testing.assert_array_equal(csv["Labeled test points"], cutoff_rows.n)
            np.testing.assert_array_equal(csv["India-locked cutoff"], cutoff_rows.locked_cutoff)
            np.testing.assert_array_equal(csv["Best cutoff on test sample"], cutoff_rows.cutoff)
            np.testing.assert_allclose(csv["India-locked accuracy (%)"], 100 * cutoff_rows.locked_accuracy)
            np.testing.assert_allclose(csv["Accuracy at best test cutoff (%)"], 100 * cutoff_rows.accuracy)
            np.testing.assert_allclose(csv["Accuracy change (pp)"], 100 * (cutoff_rows.accuracy - cutoff_rows.locked_accuracy))
            locked_caught = cutoff_rows.caught_flood.to_numpy() - csv["Floods recovered"] + csv["Newly missed floods"]
            locked_alarms = cutoff_rows.false_alarms.to_numpy() - csv["False alarms added"] + csv["False alarms removed"]
            locked_f1 = 2 * locked_caught / (cutoff_rows.actual_flood.to_numpy() + locked_caught + locked_alarms)
            np.testing.assert_allclose(csv["India-locked flood F1"], locked_f1)
            np.testing.assert_allclose(csv["Flood F1 at best test cutoff"], cutoff_rows.f1)
            np.testing.assert_allclose(csv["Flood F1 change"], cutoff_rows.f1.to_numpy() - locked_f1, atol=1e-12)

            app.selectbox(key="study_area").select("sao_paulo").run()
            app.radio(key="test_cutoff_change_model").set_value("A").run()
            download.reset_mock()
            app.selectbox(key="test_cutoff_change_type").select("All changes").run()
            [all_sites] = [call for call in download.call_args_list if call.args == (label,)]
            self.assertEqual(all_sites.kwargs["data"], args["data"])

    def test_test_cutoff_tradeoff_respects_the_false_alarm_limit_at_all_sites(self):
        sweep = pd.read_csv(TEST_CUTOFF_TRADEOFF_CURVES, float_precision="round_trip").set_index(["site", "model", "cutoff"])
        best = pd.read_csv(BEST_CUTOFF_RESULTS, float_precision="round_trip").set_index(["site", "model"])
        released = pd.read_csv(TRANSFER / MODEL_MANIFEST["reference_metrics"]).query('model in ["A", "E"]')
        locked = scorecard_scores(released).set_index(["site", "model"])
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(map="Show test errors", error_change="100k", change_type="Floods recovered")
        app.run()
        self.assertEqual(app.slider(key="max_test_false_alarm_rate").value, 10)
        for site in STUDY_SITES:
            app.selectbox(key="study_area").select(site).run()
            for limit in (0, 10, 37, 100):
                app.slider(key="max_test_false_alarm_rate").set_value(limit).run()
                self.assert_page_loads(app)
                self.assertEqual(app.expander[0].label, "Flood recall vs. false-alarm rate")
                results = app.expander[0].dataframe[0].value.set_index("Model")
                chart = json.loads(app.get("plotly_chart")[0].proto.spec)
                self.assertEqual(chart["layout"]["xaxis"]["title"]["text"], "False-alarm rate")
                self.assertEqual(chart["layout"]["yaxis"]["title"]["text"], "Flood recall")
                self.assertEqual(chart["layout"]["shapes"][0]["x0"], limit / 100)
                traces = zip(SCORECARD_MODELS.items(), chart["data"][::2], chart["data"][1::2], strict=True)
                for (model, label), line, markers in traces:
                    with self.subTest(site=site, model=model, limit=limit):
                        points = sweep.loc[(site, model)].sort_index(ascending=False)
                        before, after = locked.loc[(site, model)], best.loc[(site, model)]
                        self.assertEqual(line["name"], label)
                        self.assertEqual(line["customdata"], points.index.tolist())
                        np.testing.assert_allclose(line["x"], points.false_alarms / after.actual_dry)
                        np.testing.assert_allclose(line["y"], points.caught_flood / after.actual_flood)
                        eligible = points.loc[points.false_alarms <= limit * after.actual_dry // 100]
                        selected = max(eligible.itertuples(), key=lambda row: (row.caught_flood, -row.false_alarms, row.Index))
                        expected_recall = selected.caught_flood / after.actual_flood
                        expected_alarm_rate = selected.false_alarms / after.actual_dry
                        np.testing.assert_allclose(results.loc[label], [selected.Index, expected_recall, expected_alarm_rate])
                        self.assertEqual(markers["customdata"], [before.cutoff, after.cutoff, selected.Index])
                        self.assertEqual(markers["text"], ["India-locked", "Best on test sample", "Highest recall within limit"])
                        self.assertEqual(markers["marker"]["symbol"], ["circle-open", "diamond", "square-open"])
                        np.testing.assert_allclose(markers["x"], [before.false_alarms / before.actual_dry,
                                                                  after.false_alarms / after.actual_dry, expected_alarm_rate])
                        np.testing.assert_allclose(markers["y"], [before.caught_flood / before.actual_flood,
                                                                  after.caught_flood / after.actual_flood, expected_recall])

    def test_all_site_limit_csv_uses_the_selected_limit_for_all_twelve_models_and_sites(self):
        sweep = (pd.read_csv(TEST_CUTOFF_TRADEOFF_CURVES, float_precision="round_trip")
                 .set_index(["site", "model"]).sort_index())
        metadata = pd.read_csv(BEST_CUTOFF_RESULTS).set_index(["site", "model"])
        app = AppTest.from_file(str(ROOT / "app.py"))
        app.query_params.update(site="oman", map="Show test errors", error_change="100k", change_type="Floods recovered")
        app.run()
        pairs = [(site, model) for site in STUDY_SITES for model in SCORECARD_MODELS]
        label = "Download all-site limit CSV"
        with patch("streamlit.download_button", wraps=st.download_button) as download:
            for limit in (0, 10, 37, 100):
                with self.subTest(limit=limit):
                    download.reset_mock()
                    app.slider(key="max_test_false_alarm_rate").set_value(limit).run()
                    self.assert_page_loads(app)
                    [button] = [call for call in download.call_args_list if call.args == (label,)]
                    args = button.kwargs
                    self.assertEqual(args["file_name"], f"false_alarm_limit_{limit}pct_all_sites.csv")
                    self.assertEqual(args["mime"], "text/csv")
                    csv = pd.read_csv(StringIO(args["data"]), float_precision="round_trip")
                    self.assertEqual(list(zip(csv["Study area"], csv["Model"])),
                                     [(STUDY_SITES[site], SCORECARD_MODELS[model]) for site, model in pairs])
                    self.assertEqual(csv["Max false-alarm rate (%)"].tolist(), [limit] * len(pairs))
                    for row, (site, model) in zip(csv.to_dict("records"), pairs, strict=True):
                        reference = metadata.loc[(site, model)]
                        points = sweep.loc[(site, model)]
                        eligible = points.loc[points.false_alarms <= limit * reference.actual_dry // 100]
                        best = max(eligible.itertuples(), key=lambda point: (point.caught_flood, -point.false_alarms, point.cutoff))
                        self.assertEqual(row["Cutoff"], best.cutoff)
                        self.assertAlmostEqual(row["Highest flood recall (%)"], 100 * best.caught_flood / reference.actual_flood)
                        self.assertAlmostEqual(row["Actual false-alarm rate (%)"], 100 * best.false_alarms / reference.actual_dry)

    def test_rankings_use_distinct_protocols(self):
        for protocol, leader in (
            ("Original · Held-out events", "M21 Extra Trees"),
            ("Original · Spatial blocks", "H2 Soft-Voting (RF+XGB+MLP)"),
            (RERUN, "H2 soft voting"),
        ):
            table = leaderboard(protocol)
            self.assertEqual(len(table), 26)
            self.assertEqual(table.loc[table.auc.idxmax(), "model"], leader)

        app = AppTest.from_string("from dashboard.methods import render_models\nrender_models()").run()
        self.assert_page_loads(app)
        app.selectbox(key="model_protocol").select(RERUN).run()
        app.slider(key="ranking_limit").set_value(26).run()
        self.assert_page_loads(app)
        self.assertEqual(app.metric[0].value, "26")
        self.assertEqual(app.metric[1].value, "#5")

    def test_two_model_event_chart_uses_all_four_saved_folds(self):
        original = "Original · Held-out events"
        metrics = ["auc", "f1", "accuracy"]
        for protocol, policy in ((original, "inner_tuned"), (RERUN, "inner_tuned"), (RERUN, "fixed_0.50")):
            folds = held_out_event_scores(protocol, policy)
            self.assertEqual(len(folds), 26 * 4)
            self.assertFalse(folds[["model", "event"]].isna().any().any())
            self.assertFalse(folds.duplicated(["model", "event"]).any())
            by_event = folds.groupby("model")[metrics].mean().sort_index()
            combined = leaderboard(protocol, policy).set_index("model")[metrics].sort_index()
            pd.testing.assert_frame_equal(by_event, combined)

        app = AppTest.from_string("from dashboard.methods import render_models\nrender_models()").run()
        self.assert_page_loads(app)
        self.assertEqual(app.selectbox(key="event_pair_first_original").value, M21)
        self.assertEqual(app.selectbox(key="event_pair_second_original").value, H2)
        app.selectbox(key="event_pair_first_original").select("H4 CNN-BiLSTM").run()
        app.selectbox(key="event_pair_second_original").select("M24 TabNet").run()
        self.assert_page_loads(app)
        chart = json.loads(app.get("plotly_chart")[1].proto.spec)
        self.assertEqual([trace["name"] for trace in chart["data"]], ["H4 CNN-BiLSTM", "M24 TabNet"])
        self.assertEqual(chart["data"][0]["y"], ["Assam 2020", "Assam 2022", "Bihar 2020", "Kerala 2018"])
        self.assertTrue(any("provisional fast configurations" in item.value for item in app.caption))
        app.selectbox(key="model_protocol").select("Original · Spatial blocks").run()
        self.assert_page_loads(app)
        self.assertEqual(json.loads(app.get("plotly_chart")[1].proto.spec)["data"], chart["data"])

        app.selectbox(key="model_protocol").select(RERUN).run()
        app.selectbox(key="ranking_metric").select("Accuracy").run()
        next(item for item in app.radio if item.label == "Rerun cutoff policy").set_value("Common cutoff 0.50").run()
        self.assert_page_loads(app)
        source = pd.read_csv(RERUN_FOLDS)
        chart = json.loads(app.get("plotly_chart")[1].proto.spec)
        self.assertEqual([trace["name"] for trace in chart["data"]], ["Extra Trees", "H2 soft voting"])
        for trace in chart["data"]:
            expected = source.loc[source.model.eq(trace["name"]) & source.threshold_policy.eq("fixed_0.50")]
            np.testing.assert_array_equal(trace["x"], expected.sort_values("event").accuracy.tolist())

    def test_model_index_matches_the_original_rankings(self):
        ranking = leaderboard("Original · Held-out events")
        self.assertCountEqual([label for _, label, _, _ in MODELS], ranking.model)
        app = AppTest.from_string("from dashboard.methods import render_models\nrender_models()").run()
        self.assert_page_loads(app)
        index = app.expander[0].dataframe[0].value.set_index("ID")
        self.assertEqual(index.loc["M21", "Model"], "Extra Trees")
        self.assertIn("H2 Soft-Voting", index.loc["M07", "Original ranking label"])

    def test_cutoff_controls_preserve_the_model_specific_locks(self):
        app = AppTest.from_string("from dashboard.methods import render_cutoffs\nrender_cutoffs()").run()
        app.radio(key="cutoff_protocol").set_value(ORIGINAL_HOLDOUTS).run()

        def matrix_cells():
            return [json.loads(chart.proto.spec)["data"][0]["text"] for chart in app.get("plotly_chart")[:2]]

        self.assert_page_loads(app)
        self.assertEqual(app.slider(key="trial_cutoff_A").value, 0.24)
        baseline, trial = matrix_cells()
        self.assertEqual(trial, baseline)
        self.assertEqual(baseline, [
            ["<b>14,794</b><br>Floods caught", "<b>1,206</b><br>Missed floods"],
            ["<b>8,598</b><br>False alarms", "<b>7,402</b><br>Correctly dry"],
        ])
        app.slider(key="trial_cutoff_A").set_value(0.50).run()
        self.assert_page_loads(app)
        expected = cutoff_curve("A", "All holdout regions").loc[50]
        self.assertIn(f"**Trial cutoff 0.50** · Flood F1 {expected['Flood F1']:.3f}",
                      [item.value for item in app.markdown])
        locked_cells, trial_cells = matrix_cells()
        self.assertEqual(locked_cells, baseline)
        self.assertEqual(trial_cells, [
            ["<b>8,646</b> (-6,148)<br>Floods caught", "<b>7,354</b> (+6,148)<br>Missed floods"],
            ["<b>2,851</b> (-5,747)<br>False alarms", "<b>13,149</b> (+5,747)<br>Correctly dry"],
        ])
        app.radio(key="cutoff_model").set_value("E").run()
        self.assert_page_loads(app)
        self.assertEqual(app.slider(key="trial_cutoff_E").value, 0.25)
        app.selectbox(key="cutoff_region").select("Bihar").run()
        self.assert_page_loads(app)
        baseline, trial = matrix_cells()
        self.assertEqual(trial, baseline)
        self.assertEqual(baseline, [
            ["<b>3,849</b><br>Floods caught", "<b>151</b><br>Missed floods"],
            ["<b>3,319</b><br>False alarms", "<b>681</b><br>Correctly dry"],
        ])
        app.slider(key="trial_cutoff_E").set_value(0.50).run()
        self.assert_page_loads(app)
        self.assertEqual(matrix_cells(), [baseline, [
            ["<b>1,922</b> (-1,927)<br>Floods caught", "<b>2,078</b> (+1,927)<br>Missed floods"],
            ["<b>1,033</b> (-2,286)<br>False alarms", "<b>2,967</b> (+2,286)<br>Correctly dry"],
        ]])

    def test_event_cutoffs_cover_all_five_folds_and_45_groups(self):
        data = ROOT / "dashboard/data"
        inventory = pd.read_csv(data / "india_training_events.csv").set_index("event")
        receipt = json.loads((data / "india_event_validation.json").read_text())
        folds = receipt["folds"]
        self.assertEqual(len(folds), 5)
        self.assertEqual(sum(fold["held_out_rows"] for fold in folds), 150_000)
        self.assertCountEqual([event for fold in folds for event in fold["events"]], inventory.index)
        self.assertTrue(any({"assam_2020", "assam_2022"}.issubset(fold["events"]) for fold in folds))
        counts = pd.read_csv(data / "india_event_cutoff_counts.csv")
        self.assertFalse(counts.duplicated(["model", "event", "cutoff_percent"]).any())
        self.assertEqual(len(counts), 2 * 45 * 91)
        for model, cutoff in (("A", 24), ("E", 25)):
            curve = cutoff_curve(model, ALL_EVENTS, EVENT_HOLDOUTS)
            self.assertEqual(curve.loc[cutoff, "actual_flood"], 75_000)
            self.assertEqual(curve.loc[cutoff, "actual_dry"], 75_000)
        app = AppTest.from_string("from dashboard.methods import render_cutoffs\nrender_cutoffs()").run()
        self.assertEqual(app.radio(key="cutoff_protocol").value, EVENT_HOLDOUTS)
        self.assertEqual(len(app.selectbox(key="cutoff_event").options), 46)
        app.radio(key="cutoff_model").set_value("E").run()
        app.selectbox(key="cutoff_event").select("assam_2022").run()
        app.slider(key="trial_cutoff_E").set_value(0.40).run()
        self.assert_page_loads(app)
        self.assertEqual(app.selectbox(key="cutoff_event").value, "assam_2022")
        row = cutoff_curve("E", "assam_2022", EVENT_HOLDOUTS).loc[40]
        self.assertIn(f"**Trial cutoff 0.40** · Flood F1 {row['Flood F1']:.3f}",
                      [element.value for element in app.markdown])

    def test_predictor_explorer_uses_archived_trials_and_holdout_importance(self):
        importance = pd.read_csv(ROOT / "dashboard/data/ae_predictor_importance.csv")
        for model, settings in MODEL_MANIFEST["models"].items():
            families = set(settings["columns"]) - {"aspect_north"}
            model_rows = importance.loc[importance.model.eq(model)]
            self.assertEqual(set(model_rows.family), families)
            self.assertTrue(model_rows.groupby(["family", "fold"]).size().eq(3).all())
            self.assertEqual(set(model_rows.fold), set(range(1, 6)))
        app = AppTest.from_string("from dashboard.predictors import render_predictors\nrender_predictors()").run()
        self.assert_page_loads(app)
        app.radio(key="importance_scope").set_value("E only").run()
        traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
        self.assertEqual([trace["name"] for trace in traces], ["Model E"])
        for stage in (SCREEN, *TRIALS):
            app.selectbox(key="predictor_stage").select(stage).run()
            self.assert_page_loads(app)
            results, sets = predictor_trials(stage)
            self.assertEqual(set(sets), set(results.loc[results.site.eq(INDIA), "variant"]))
        stage = "Group hydrology and soil predictors"
        app.selectbox(key="predictor_stage").select(stage).run()
        app.selectbox(key=f"predictor_site_{stage}").select("laos").run()
        app.multiselect(key=f"predictor_families_{stage}").set_value(["relative_extreme_rain"]).run()
        self.assert_page_loads(app)
        self.assertEqual(app.dataframe[-1].value["Variant"].tolist(), ["F · Add rainfall extreme"])

    def test_external_predictor_audit_matches_the_readme_and_study_picker(self):
        self.assertEqual(len(STUDIES), 10)
        self.assertEqual(len(STUDY_INPUTS), 45)
        self.assertEqual(len(STUDY_INPUTS & RELEASED_INPUTS), 16)
        readme = (ROOT / "README.md").read_text()
        for study in STUDIES:
            counts = " | ".join(str(value) for value in study_counts(study).values())
            self.assertIn(f'| [{study["site"]}]({study["source"]}) | {counts} |', readme)
        app = AppTest.from_string("from dashboard.predictors import render_predictors\nrender_predictors()").run()
        picker = app.selectbox(key="reference_predictors")
        self.assertCountEqual(picker.options, [study["site"] for study in STUDIES])
        picker.select(STUDIES[-1]).run()
        self.assert_page_loads(app)
        detail = app.expander[1].dataframe[1].value
        self.assertEqual(detail["Study predictor"].tolist(), list(STUDIES[-1]["inputs"].values()))

    def test_predictor_family_overlap_uses_the_100k_training_lock(self):
        app = AppTest.from_string("from dashboard.predictors import render_predictors\nrender_predictors()").run()
        self.assertNotIn("Extra Trees 100k", app.expander[0].dataframe[0].value.columns)
        app.toggle(key="predictor_baseline").set_value(True).run()
        app.radio(key="predictor_membership").set_value("Used by 100k").run()
        self.assert_page_loads(app)
        table = app.expander[0].dataframe[0].value
        self.assertEqual(len(table), 15)
        self.assertEqual(table["Model A"].eq("Yes").sum(), 15)
        self.assertEqual(table["Model E"].eq("Yes").sum(), 12)
        self.assertEqual(table["Predictor family"].eq("Slope aspect").sum(), 1)

    def test_gallery_covers_the_published_figure_files(self):
        files = {
            path for directory in (FIGURES, TRANSFER / "outputs" / "figures")
            for path in directory.iterdir() if path.suffix in (".png", ".pdf")
        }
        groups = catalog()
        catalog_files = {file for group in groups.values() for formats in group.values() for file in formats.values()}
        self.assertEqual(catalog_files, files)
        self.assertTrue({file.stem for file in files}.issubset(CAPTIONS))
        for figures in groups.values():
            for formats in figures.values():
                self.assertTrue(preview_path(formats).is_file())
        with patch("dashboard.figures.figure_grid", return_value=SimpleNamespace(selected=None)) as grid:
            app = AppTest.from_string("from dashboard.figures import render_figures\nrender_figures()").run()
            for group, figures in groups.items():
                app.selectbox(key="figure_section").select(group).run()
                self.assert_page_loads(app)
                cards = grid.call_args.kwargs["data"]
                self.assertEqual([card["title"] for card in cards], list(figures))
                self.assertTrue(all(card["thumbnail"].startswith("data:image/jpeg;base64,") for card in cards))

            grid.return_value.selected = "Original India study · Sampling windows"
            app.selectbox(key="figure_section").select("Training data and validation").run()
            self.assert_page_loads(app)
            self.assertIn(CAPTIONS["study_windows"], [caption.value for caption in app.caption])
            self.assertEqual([button.proto.label for button in app.get("download_button")], ["Download PDF"])
            self.assertTrue(app.get("image") or app.get("imgs"))
            grid.return_value.selected = "Original study · Held-out event ROC-AUC leaderboard"
            app.selectbox(key="figure_section").select("Model comparison").run()
            self.assert_page_loads(app)
            self.assertIn(CAPTIONS["01_event_auc_leaderboard"], [caption.value for caption in app.caption])
            self.assertEqual([button.proto.label for button in app.get("download_button")], ["Download PNG", "Download PDF"])

    def test_enlarged_figure_navigation_stays_in_the_section(self):
        app = AppTest.from_string(
            "import streamlit as st\n"
            "from dashboard.figures import catalog, render_enlarged_figure\n"
            "figures = catalog()['Training data and validation']\n"
            "st.session_state.setdefault('enlarged_figure_index', 4)\n"
            "st.dialog('Training data and validation')(render_enlarged_figure)(tuple(figures.items()))\n"
        ).run()
        self.assert_page_loads(app)
        self.assertEqual(app.button(key="figure_previous").proto.shortcut, "left")
        self.assertEqual(app.button(key="figure_next").proto.shortcut, "right")
        before = [button.proto.url for button in app.get("download_button")]
        self.assertIn("5 of 7", [caption.value for caption in app.caption])
        self.assertIn("100%", [caption.value for caption in app.caption])
        self.assertTrue(app.button(key="figure_zoom_out").proto.disabled)
        self.assertFalse(app.get("bidi_component"))
        for zoom in (150, 200, 300, 400):
            app.button(key="figure_zoom_in").click().run()
            self.assert_page_loads(app)
            self.assertIn(f"{zoom}%", [caption.value for caption in app.caption])
            self.assertEqual([json.loads(pan.proto.json) for pan in app.get("bidi_component")], ["figure_viewport_4"])
        self.assertTrue(app.button(key="figure_zoom_in").proto.disabled)
        app.button(key="figure_zoom_out").click().run()
        self.assertIn("300%", [caption.value for caption in app.caption])
        app.button(key="figure_zoom_fit").click().run()
        self.assertIn("100%", [caption.value for caption in app.caption])
        self.assertFalse(app.get("bidi_component"))
        app.button(key="figure_zoom_in").click().run()
        self.assertIn("150%", [caption.value for caption in app.caption])

        app.button(key="figure_next").click().run()
        self.assert_page_loads(app)
        self.assertEqual(app.subheader[0].value, "Original India study · Sampling windows")
        self.assertIn(CAPTIONS["study_windows"], [caption.value for caption in app.caption])
        self.assertIn("6 of 7", [caption.value for caption in app.caption])
        self.assertIn("100%", [caption.value for caption in app.caption])
        self.assertFalse(app.get("bidi_component"))
        self.assertEqual([button.proto.label for button in app.get("download_button")], ["Download PDF"])
        self.assertNotIn(app.get("download_button")[0].proto.url, before)

        app.button(key="figure_next").click().run()
        self.assert_page_loads(app)
        self.assertEqual(app.subheader[0].value, "Original M21 · Radar comparison")
        self.assertTrue(app.button(key="figure_next").proto.disabled)
        app.button(key="figure_previous").click().run()
        self.assert_page_loads(app)
        self.assertEqual(app.subheader[0].value, "Original India study · Sampling windows")
        app.session_state["enlarged_figure_index"] = 0
        app.run()
        self.assertTrue(app.button(key="figure_previous").proto.disabled)

    def test_original_india_study_is_accessible(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        app.switch_page("dashboard/original.py").run()
        self.assert_page_loads(app)
        self.assertEqual(app.title[0].value, "Original India study")
        self.assertIn("Dataset explorer", [tab.label for tab in app.tabs])

    def test_150k_study_filters_the_training_roster(self):
        app = AppTest.from_string("from dashboard.training import render_training\nrender_training()").run()
        self.assert_page_loads(app)
        self.assertEqual(app.title[0].value, "150k India study")
        self.assertEqual([card.value for card in app.metric], ["14", "50,000", "25,000", "25,000"])
        self.assertEqual(len(app.dataframe[0].value), 45)
        self.assertEqual(app.dataframe[0].value["Training rows"].sum(), 150_000)
        self.assertEqual(len(json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]["lat"]), 45)
        app.radio(key="training_stage_view").set_value("Added at stage").run()
        self.assert_page_loads(app)
        self.assertEqual(len(app.dataframe[0].value), 14)
        self.assertEqual(app.dataframe[0].value["Training rows"].sum(), 50_000)
        app.radio(key="training_stage_view").set_value("Through stage").run()
        app.text_input(key="training_query").set_value("aSSaM 2020").run()
        self.assert_page_loads(app)
        self.assertEqual(app.dataframe[0].value["Study area"].tolist(), ["Assam"])
        self.assertTrue(app.dataframe[0].value["Label date or window"].iloc[0].startswith("2020-"))
        self.assertEqual(len(app.get("download_button")), 1)
        trace = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
        self.assertEqual(trace["customdata"], [["assam_2020", "2020-06-30 to 2020-07-18", 4000, 4000, "Earlier stage"]])
        app.session_state["training_event"] = "assam_2020"
        app.run()
        self.assert_page_loads(app)
        self.assertIn("4,000 flood samples · 4,000 dry samples", app.markdown[-1].value)
        self.assertIn("26.3597° N, 91.2646° E", app.caption[-1].value)
        chart = json.loads(app.get("plotly_chart")[0].proto.spec)
        self.assertEqual(chart["data"][0]["marker"]["color"], [FOCUSED_PIN_COLOR])
        view = chart["layout"]["map"]
        self.assertEqual(view["center"], {"lat": 26.3597, "lon": 91.2646})
        self.assertEqual(view["zoom"], 9)
        app.selectbox(key="training_source").select("Global Flood Database").run()
        self.assert_page_loads(app)
        self.assertEqual(app.info[0].value, "No event groups match these filters.")
        self.assertFalse(app.get("plotly_chart"))
        self.assertFalse(app.get("download_button"))
        app.text_input(key="training_query").set_value("chennai").run()
        self.assert_page_loads(app)
        self.assertEqual(app.dataframe[0].value["Label source"].tolist(), ["Global Flood Database (DFO 4309)"])
        self.assertFalse(any("4,000 flood samples" in element.value for element in app.markdown))

    def test_training_stage_slider_reports_additions_at_each_stage(self):
        app = AppTest.from_string("from dashboard.training import render_training\nrender_training()").run()
        previous_size = 0
        previous_events = 0
        for size, added_events in zip([32_000, 38_082, 46_988, 63_186, 81_922, 100_000, 150_000], [4, 3, 5, 5, 6, 8, 14]):
            app.sidebar.select_slider(key="training_stage").set_value(size).run()
            self.assert_page_loads(app)
            added_rows = size - previous_size
            expected = [added_events, added_rows, added_rows // 2, added_rows // 2]
            self.assertEqual([card.value for card in app.metric], [f"{value:,}" for value in expected])
            self.assertEqual(app.dataframe[0].value["Training rows"].sum(), size)
            trace = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
            self.assertEqual(trace["marker"]["color"], [EARLIER_PIN_COLOR] * previous_events + [ADDED_PIN_COLOR] * added_events)
            previous_size = size
            previous_events += added_events
        app.radio(key="training_stage_view").set_value("Added at stage").run()
        app.sidebar.select_slider(key="training_stage").set_value(38_082).run()
        self.assertEqual(app.dataframe[0].value["Training rows"].sum(), 6082)
        trace = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
        self.assertEqual(trace["marker"]["color"], [ADDED_PIN_COLOR] * 3)
        app.text_input(key="training_query").set_value("Chennai").run()
        self.assertEqual(app.dataframe[0].value["Training rows"].sum(), 1500)
        self.assertEqual([card.value for card in app.metric], ["3", "6,082", "3,041", "3,041"])

    def test_training_expansion_playback_accumulates_and_pauses(self):
        app = AppTest.from_string("from dashboard.training import render_training\nrender_training()").run()
        with patch("dashboard.training.monotonic", return_value=100.0) as now:
            app.button(key="training_play").click().run()
            self.assert_page_loads(app)
            self.assertEqual(len(app.dataframe[0].value), 4)
            self.assertEqual(app.sidebar.select_slider(key="training_stage").value, 32_000)
            self.assertEqual(app.button(key="training_play").label, "Pause expansion")
            camera = json.loads(app.get("plotly_chart")[0].proto.spec)["layout"]["map"]
            now.return_value = 103.5
            app.run()
            self.assertEqual(app.dataframe[0].value["Training rows"].sum(), 46_988)
            self.assertEqual(app.sidebar.select_slider(key="training_stage").value, 46_988)
            chart = json.loads(app.get("plotly_chart")[0].proto.spec)
            self.assertEqual(chart["layout"]["map"], camera)
            self.assertEqual(chart["data"][0]["marker"]["color"], [EARLIER_PIN_COLOR] * 7 + [ADDED_PIN_COLOR] * 5)
            app.button(key="training_play").click().run()
            now.return_value = 110.0
            app.run()
            self.assertEqual(app.dataframe[0].value["Training rows"].sum(), 46_988)
            self.assertEqual(app.button(key="training_play").label, "Play expansion")
            app.button(key="training_play").click().run()
            now.return_value = 130.0
            app.run()
            self.assert_page_loads(app)
            self.assertEqual(len(app.dataframe[0].value), 45)
            self.assertEqual(app.button(key="training_play").label, "Play expansion")
            app.button(key="training_overview").click().run()
            self.assert_page_loads(app)
            self.assertEqual(app.sidebar.select_slider(key="training_stage").value, 150_000)
            self.assertEqual(len(app.dataframe[0].value), 45)
            app.button(key="training_play").click().run()
            app.sidebar.select_slider(key="training_stage").set_value(81_922).run()
            self.assert_page_loads(app)
            self.assertEqual(app.button(key="training_play").label, "Play expansion")
            self.assertEqual(app.dataframe[0].value["Training rows"].sum(), 81_922)


if __name__ == "__main__":
    unittest.main()
