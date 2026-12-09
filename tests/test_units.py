"""Unit tests for the pure logic. No server, no GPU, no network.

    python -m unittest discover -s tests
"""
import datetime
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llmbench import device as device_mod  # noqa: E402
from llmbench import framework as framework_mod  # noqa: E402
from llmbench.cli import _label_for, _result_stem, _run_label  # noqa: E402
from llmbench.client import Client  # noqa: E402
from llmbench.device import _pretty_gpu_name, _short_amd_name  # noqa: E402
from llmbench.framework import _quant_from_id  # noqa: E402
from llmbench.plot import (METRICS, _drop_reason, _grid_shape, _load_problem,  # noqa: E402
                           _report, _shape_problem, audit, collect_files, filter_files,
                           label_for, main as plot_main, regex_arg, series)
from llmbench.sweep import run as run_sweep, word_prompt  # noqa: E402
from llmbench.util import normalize_base, slug, stat  # noqa: E402

try:  # the repo runs without matplotlib; these tests are the only ones that need it
    import matplotlib
    matplotlib.use("Agg")
    HAVE_MPL = True
except Exception:  # noqa: BLE001
    HAVE_MPL = False


class TestQuant(unittest.TestCase):
    def test_unsloth_ud(self):
        self.assertEqual(_quant_from_id("qwen3.8-flash-next-unsloth-UD-IQ4_XS"), "UD-IQ4_XS")

    def test_llama_q(self):
        self.assertEqual(_quant_from_id("Meta-Llama-3-8B-Instruct-Q4_K_M.gguf"), "Q4_K_M")

    def test_plain_q(self):
        self.assertEqual(_quant_from_id("Llama-3.2-3B-Q8_0"), "Q8_0")

    def test_none(self):
        self.assertIsNone(_quant_from_id("meta-llama/Llama-3.1-8B-Instruct"))


class TestGpuName(unittest.TestCase):
    def test_apu_name_from_cpu(self):
        raw = ("Advanced Micro Devices, Inc. [AMD/ATI] Strix Halo "
               "[Radeon Graphics / Radeon 8050S Graphics / Radeon 8060S Graphics] (rev d1)")
        name, note = _pretty_gpu_name(raw, "AMD", "AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S")
        self.assertEqual(name, "Radeon 8060S")
        self.assertIn("unified", note)

    def test_nvidia_untouched(self):
        name, note = _pretty_gpu_name("NVIDIA GeForce RTX 5090", "NVIDIA", "Intel Core i9")
        self.assertEqual(name, "NVIDIA GeForce RTX 5090")
        self.assertIsNone(note)


class TestDeviceDetection(unittest.TestCase):
    def test_short_amd_name_keeps_the_model_code(self):
        self.assertEqual(_short_amd_name("AMD Radeon AI PRO R9700"), "R9700")
        self.assertEqual(_short_amd_name("Radeon 8060S"), "Radeon 8060S")

    def test_amd_smi_reads_the_marketing_name_and_vram(self):
        payload = json.dumps({"gpu_data": [{
            "asic": {"market_name": "AMD Radeon AI PRO R9700",
                     "target_graphics_version": "gfx1201"},
            "vram": {"size": {"value": 32624, "unit": "MB"}},
        }]})
        with mock.patch.object(device_mod, "run_cmd", return_value=payload):
            cards = device_mod._amd_smi()
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["name"], "AMD Radeon AI PRO R9700")
        self.assertEqual(cards[0]["memory_total_gib"], 31.86)
        self.assertEqual(cards[0]["architecture"], "gfx1201")

    def test_rocm_smi_does_not_parse_the_csv_header_as_a_card(self):
        payload = (
            "device,VRAM Total Memory (B),VRAM Total Used Memory (B),Card Series,"
            "Card Model,Card Vendor,Card SKU,Subsystem ID,Device Rev,Node ID,GUID,GFX Version\n"
            "card0,34208743424,29227503616,N/A,0x7551,Advanced Micro Devices Inc. [AMD/ATI],"
            "APM107573,0x5413,0xc0,1,44899,gfx1201")
        with mock.patch.object(device_mod, "run_cmd", return_value=payload):
            cards = device_mod._rocm_smi()
        self.assertEqual(len(cards), 1)              # the header is not a card
        self.assertEqual(cards[0]["memory_total_gib"], 31.86)   # bytes -> GiB
        self.assertEqual(cards[0]["architecture"], "gfx1201")


class TestRunLabel(unittest.TestCase):
    dev = {"accelerator": {"name": "R9700"}}
    fw = {"name": "Radiance", "version": "2.7.0"}
    model = {"id": "qwen4-35b"}

    def test_label_is_gpu_engine_version_model(self):
        self.assertEqual(_run_label(self.dev, self.fw, self.model),
                         "R9700-radiance-2.7.0-qwen4-35b")

    def test_a_missing_version_drops_only_that_segment(self):
        fw = {"name": "llama.cpp (llama-server)", "version": None}
        self.assertEqual(_run_label(self.dev, fw, self.model),
                         "R9700-llama.cpp-qwen4-35b")

    def test_spaces_in_names_become_hyphens(self):
        dev = {"accelerator": {"name": "NVIDIA GeForce RTX 4090"}}
        model = {"id": "Meta Llama 3.1 8B"}
        self.assertEqual(_run_label(dev, self.fw, model),
                         "NVIDIA-GeForce-RTX-4090-radiance-2.7.0-Meta-Llama-3.1-8B")

    def test_explicit_label_wins(self):
        args = mock.Mock(label="my run")
        self.assertEqual(_label_for(args, self.dev, self.fw, self.model), "my run")

    def test_result_stem_has_the_date_and_version(self):
        now = datetime.datetime(2026, 12, 8, 12, 0, 0)
        self.assertEqual(_result_stem(now, self.dev, self.fw, self.model),
                         "2026-12-08-r9700-radiance-2.7.0-qwen4-35b")

    def test_result_stem_omits_an_unknown_version(self):
        now = datetime.datetime(2026, 12, 8)
        fw = {"name": "llama.cpp (llama-server)", "version": None}
        self.assertEqual(_result_stem(now, self.dev, fw, self.model),
                         "2026-12-08-r9700-llama.cpp-qwen4-35b")


class TestFrameworkModelId(unittest.TestCase):
    responses = {
        "/v1/status": None,
        "/health": None,
        "/props": {"default_generation_settings": {"n_ctx": 262144},
                   "model_path": "/models/qwen4-35b-a3b-iq8r-df2.rad",
                   "build_info": "radiance 2.7.0"},
        "/v1/models": {"data": [{"id": "qwen4-35b", "max_model_len": 262144}]},
        "/metrics": None,
    }

    def _probe(self, responses=None):
        responses = responses or self.responses

        def fake_get(url, key="", timeout=10.0):
            return next((v for suffix, v in responses.items() if url.endswith(suffix)), None)

        with mock.patch.object(framework_mod, "http_get_json", side_effect=fake_get), \
             mock.patch.object(framework_mod, "http_get_text", return_value=None):
            return framework_mod.probe("http://127.0.0.1:8000")

    def test_api_model_id_wins_over_the_props_path(self):
        """A multi-model server serves an alias; /props only knows the file path."""
        out = self._probe()
        self.assertEqual(out["model"]["id"], "qwen4-35b")
        self.assertEqual(out["model"]["detected_by"], "/v1/models")

    def test_radiance_is_recognised_from_the_build_info(self):
        out = self._probe()
        self.assertEqual(out["framework"]["name"], "Radiance")
        self.assertEqual(out["framework"]["version"], "2.7.0")

    def test_llama_cpp_reports_its_build_as_the_version(self):
        responses = dict(self.responses)
        responses["/props"] = dict(self.responses["/props"], build_info="b12973-59b716523")
        out = self._probe(responses)
        self.assertEqual(out["framework"]["name"], "llama.cpp (llama-server)")
        self.assertEqual(out["framework"]["version"], "b12973")


class TestClientErrors(unittest.TestCase):
    def test_a_failed_minimal_retry_is_recorded_not_raised(self):
        import io
        import urllib.error
        err = urllib.error.HTTPError(
            "http://x/v1/chat/completions", 404, "Not Found", {},
            io.BytesIO(b'{"error": {"message": "no model"}}'))
        client = Client("http://x", model="wrong")
        with mock.patch.object(client, "_stream", side_effect=[err, err]):
            rec = client.chat([{"role": "user", "content": "hi"}], 8)
        self.assertFalse(rec["ok"])
        self.assertIn("404", rec["error"])


class TestSweepFailFast(unittest.TestCase):
    def test_an_unreachable_server_stops_after_the_warm_up(self):
        calls = []

        class Dead:
            def chat(self, *args, **kwargs):
                calls.append(1)
                return {"ok": False, "error": "Connection refused"}

        out = run_sweep(Dead(), [4096, 8192], 3, 8, log=lambda *a: None)
        self.assertEqual(len(calls), 1)          # no per-length retry storm
        self.assertEqual(out["records"], [])
        self.assertIn("Connection refused", out["error"])


class TestUtil(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(slug("AMD Radeon 8060S"), "amd-radeon-8060s")

    def test_normalize_base(self):
        self.assertEqual(normalize_base("127.0.0.1:8080/"), "http://127.0.0.1:8080")

    def test_stat(self):
        s = stat([1, 2, 3])
        self.assertEqual((s["median"], s["min"], s["max"], s["n"]), (2, 1, 3, 3))

    def test_stat_empty(self):
        self.assertIsNone(stat([]))


class TestPrompt(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(word_prompt(50), word_prompt(50))

    def test_scales(self):
        self.assertLess(len(word_prompt(10)), len(word_prompt(1000)))


class TestPlotSeries(unittest.TestCase):
    def test_sorted_with_error_bars(self):
        r = {"results": [
            {"prompt_tokens": {"median": 16384}, "decode_tps": {"median": 40, "min": 38, "max": 42}},
            {"prompt_tokens": {"median": 4096}, "decode_tps": {"median": 30, "min": 29, "max": 31}},
        ]}
        xs, ys, lo, hi = series(r, "decode")
        self.assertEqual(xs, [4096, 16384])
        self.assertEqual(ys, [30, 40])
        self.assertEqual(lo, [1, 2])
        self.assertEqual(hi, [1, 2])

    def test_skips_missing(self):
        r = {"results": [{"prompt_tokens": {"median": 100}, "decode_tps": None}]}
        self.assertEqual(series(r, "decode"), ([], [], [], []))

    def test_falls_back_to_target_tokens(self):
        # Servers that omit usage leave prompt_tokens null; target_tokens still places the point.
        r = {"results": [
            {"target_tokens": 8192, "prompt_tokens": None,
             "decode_tps": {"median": 33, "min": 31, "max": 34}},
            {"target_tokens": 4096, "prompt_tokens": None,
             "decode_tps": {"median": 30, "min": 29, "max": 30}},
        ]}
        xs, ys, lo, hi = series(r, "decode")
        self.assertEqual(xs, [4096, 8192])
        self.assertEqual(ys, [30, 33])
        self.assertEqual(lo, [1, 2])
        self.assertEqual(hi, [0, 1])

    def test_prefers_measured_prompt_tokens(self):
        r = {"results": [{"target_tokens": 4096,
                          "prompt_tokens": {"median": 4019},
                          "decode_tps": {"median": 35, "min": 35, "max": 35}}]}
        xs, _ys, _lo, _hi = series(r, "decode")
        self.assertEqual(xs, [4019])


class TestPlotLabel(unittest.TestCase):
    """The legend is the label, the whole label, and nothing but the label."""

    def test_uses_only_the_label(self):
        r = {"label": "Strata UD-IQ4_XS",
             "framework": {"name": "Strata", "version": "0.1.44"},
             "device": {"accelerator": {"name": "AMD Radeon 8060S"}},
             "model": {"id": "qwen3.8-flash-next", "quantization": "UD-IQ4_XS"}}
        self.assertEqual(label_for(r, "file-stem"), "Strata UD-IQ4_XS")

    def test_no_label_falls_back_to_the_stem_not_the_device(self):
        r = {"framework": {"name": "Strata", "version": "0.1.44"},
             "device": {"accelerator": {"name": "AMD Radeon 8060S"}},
             "model": {"id": "qwen3.8-flash-next"}}
        self.assertEqual(label_for(r, "file-stem"), "file-stem")

    def test_report_warns_when_a_file_has_no_label(self):
        row = {"target_tokens": 1, "decode_tps": {"median": 1, "min": 1, "max": 1}}
        msgs = []
        _per, _dead, _gaps = _report([("a", Path("a.json"), {"results": [row]})],
                                     ["decode"], msgs.append)
        self.assertTrue(any("no label field" in m for m in msgs), msgs)

    def test_report_warns_when_labels_collide(self):
        row = {"target_tokens": 1, "decode_tps": {"median": 1, "min": 1, "max": 1}}
        r = {"label": "same", "results": [row]}
        msgs = []
        _per, _dead, _gaps = _report([("same", Path("a.json"), r), ("same", Path("b.json"), r)],
                                     ["decode"], msgs.append)
        self.assertTrue(any("share the label" in m for m in msgs), msgs)


class TestPlotFileSelection(unittest.TestCase):
    """Regex selection has to be predictable: include OR'd, exclude always wins."""

    files = [Path("results/2026-11-14-R9700-strata.json"),
             Path("results/2026-11-15-R9700-radiance.json"),
             Path("results/2026-10-16-gmktek-strata.json")]

    def _matched(self, **kw):
        return [fp.name for fp in filter_files(self.files, **kw)]

    def test_include_matches_filename_without_a_path_prefix(self):
        self.assertEqual(self._matched(include=[re.compile("R9700")]),
                         ["2026-11-14-R9700-strata.json",
                          "2026-11-15-R9700-radiance.json"])

    def test_include_matches_the_full_path_too(self):
        self.assertEqual(self._matched(include=[re.compile(r"^results/2026-11")]),
                         ["2026-11-14-R9700-strata.json",
                          "2026-11-15-R9700-radiance.json"])

    def test_repeated_includes_are_or_d(self):
        self.assertEqual(self._matched(include=[re.compile("strata"),
                                                re.compile("radiance")]),
                         [fp.name for fp in self.files])

    def test_exclude_overrides_include(self):
        self.assertEqual(self._matched(include=[re.compile("R9700")],
                                       exclude=[re.compile("radiance")]),
                         ["2026-11-14-R9700-strata.json"])

    def test_no_patterns_keeps_every_file(self):
        self.assertEqual(self._matched(), [fp.name for fp in self.files])

    def test_invalid_regex_is_a_usage_error(self):
        import argparse
        with self.assertRaises(argparse.ArgumentTypeError) as cm:
            regex_arg("[unclosed")
        self.assertIn("invalid regular expression", str(cm.exception))

    def test_collect_files_expands_a_directory_and_skips_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "a.json").write_text("{}")
            (root / "notes.txt").write_text("ignore me")
            msgs = []
            got = collect_files([str(root), str(root / "gone.json")], msgs.append)
            self.assertEqual(got, [root / "a.json"])
            self.assertTrue(any("no such file" in m for m in msgs), msgs)

    def test_cli_applies_regex_and_exclude_before_plotting(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "results"
            root.mkdir()
            for name in ("keep-one.json", "keep-two.json", "drop.json"):
                (root / name).write_text("{}")
            with mock.patch("llmbench.plot.plot", return_value=[]) as run:
                rc = plot_main([str(root), "--regex", "keep", "--exclude", "two",
                                "--quiet", "--out", str(Path(d) / "plots")])
            self.assertEqual(rc, 0)
            chosen = [fp.name for fp in run.call_args.args[0]]
            self.assertEqual(chosen, ["keep-one.json"])


class TestPlotDiagnostics(unittest.TestCase):
    """A series that is not drawn has to say why, or the plot just looks thin."""

    def test_audit_counts_rows_with_a_null_metric(self):
        r = {"results": [
            {"target_tokens": 4096, "decode_tps": {"median": 30, "min": 29, "max": 31}},
            {"target_tokens": 8192, "decode_tps": None},
        ]}
        a = audit(r, "decode")
        self.assertEqual((a["rows"], a["points"], a["no_value"], a["dropped"]), (2, 1, 1, 1))

    def test_audit_counts_rows_without_an_x(self):
        a = audit({"results": [{"decode_tps": {"median": 1, "min": 1, "max": 1}}]}, "decode")
        self.assertEqual((a["points"], a["no_x"]), (0, 1))

    def test_audit_notices_the_target_tokens_fallback(self):
        r = {"results": [{"target_tokens": 4096, "prompt_tokens": None,
                          "decode_tps": {"median": 30, "min": 30, "max": 30}}]}
        self.assertEqual(audit(r, "decode")["x_fallback"], 1)

    def test_audit_survives_junk_rows(self):
        row = {"target_tokens": 1, "decode_tps": {"median": 2, "min": 2, "max": 2}}
        a = audit({"results": ["nope", row]}, "decode")
        self.assertEqual((a["points"], a["bad_rows"]), (1, 1))

    def test_drop_reason_names_the_field(self):
        a = audit({"results": [{"target_tokens": 1, "prefill_tps": None}]}, "prefill")
        self.assertIn("prefill_tps is null on 1 of 1 rows", _drop_reason(a, ["prefill"]))

    def test_drop_reason_shares_one_line_across_metrics(self):
        rows = [{"target_tokens": 1, "prefill_tps": None, "ttft_s": None}]
        a = audit({"results": rows}, "prefill")
        self.assertIn("prefill_tps, ttft_s are null on 1 of 1 rows",
                      _drop_reason(a, ["prefill", "ttft"]))

    def test_shape_problem(self):
        self.assertIn("array", _shape_problem([1, 2]))
        self.assertIn("results[]", _shape_problem({"label": "x"}))
        self.assertIn("empty", _shape_problem({"results": []}))
        self.assertIsNone(_shape_problem({"results": [{"target_tokens": 1}]}))

    def test_load_problem_for_a_missing_file(self):
        self.assertEqual(_load_problem(Path("gone.json"), FileNotFoundError()), "no such file")

    def test_load_problem_distinguishes_empty_from_malformed(self):
        with tempfile.TemporaryDirectory() as d:
            empty = Path(d) / "empty.json"
            empty.write_text("")
            broken = Path(d) / "broken.json"
            broken.write_text('{"results": [')
            for fp, want in ((empty, "empty"), (broken, "not valid JSON")):
                try:
                    json.loads(fp.read_text())
                    self.fail("expected %s to be rejected" % fp)
                except json.JSONDecodeError as e:
                    self.assertIn(want, _load_problem(fp, e))

    def test_report_collapses_identical_outcomes_into_one_line(self):
        row = {"target_tokens": 8192,
               "prefill_tps": {"median": 700, "min": 690, "max": 710},
               "decode_tps": {"median": 40, "min": 39, "max": 41},
               "ttft_s": {"median": 9, "min": 8, "max": 10},
               "total_s": {"median": 11, "min": 10, "max": 12}}
        r = {"results": [{"target_tokens": 4096}, row]}
        msgs = []
        _per, _dead, _gaps = _report([("one", Path("one.json"), r)], list(METRICS), msgs.append)
        drops = [m for m in msgs if " of 2 lengths" in m]
        self.assertEqual(len(drops), 1, drops)  # four metrics, one line
        self.assertIn("prefill, decode, ttft, total show 1 of 2 lengths", drops[0])

    def test_report_explains_a_series_missing_from_one_metric(self):
        good = {"results": [{"prompt_tokens": {"median": 4019},
                             "prefill_tps": {"median": 640, "min": 630, "max": 650},
                             "decode_tps": {"median": 35, "min": 34, "max": 36}}]}
        no_prefill = {"results": [{"target_tokens": 4096, "prefill_tps": None,
                                   "decode_tps": {"median": 20, "min": 20, "max": 21}}]}
        msgs = []
        loaded = [("strata", Path("strata.json"), good),
                  ("vllm", Path("vllm.json"), no_prefill)]
        per_metric, dead, _problems = _report(loaded, ["prefill", "decode"], msgs.append)
        self.assertEqual(per_metric, {"prefill": 1, "decode": 2})
        self.assertEqual(dead, 0)  # it is still a decode series, so not a dead file
        self.assertTrue(any("prefill_tps is null" in m for m in msgs), msgs)
        self.assertTrue(any("plotted for decode only" in m for m in msgs), msgs)

    def test_report_flags_a_file_with_nothing_to_plot(self):
        r = {"results": [{"target_tokens": 4096, "decode_tps": None}]}
        msgs = []
        per_metric, dead, problems = _report([("dead", Path("dead.json"), r)],
                                             ["prefill", "decode"], msgs.append)
        self.assertEqual(per_metric, {"prefill": 0, "decode": 0})
        self.assertEqual(dead, 1)
        self.assertGreater(problems, 0)  # so --strict fails on it
        self.assertTrue(any("not in these plots" in m for m in msgs), msgs)
        self.assertTrue(any("no file has prefill data" in m for m in msgs), msgs)


class TestGridShape(unittest.TestCase):
    def test_square_ish(self):
        self.assertEqual(_grid_shape(4), (2, 2))   # the four default metrics
        self.assertEqual(_grid_shape(2), (1, 2))
        self.assertEqual(_grid_shape(1), (1, 1))

    def test_three_metrics_use_a_full_two_by_two(self):
        self.assertEqual(_grid_shape(3), (2, 2))


@unittest.skipUnless(HAVE_MPL, "matplotlib not installed")
class TestGridDraw(unittest.TestCase):
    """The combined figure shares one legend, and must not invent missing data."""

    def _draw(self, metric, rows):
        import matplotlib.pyplot as plt
        from llmbench.plot import _draw
        fig, ax = plt.subplots()
        _draw(ax, [("s", Path("s.json"), {"results": rows})], metric, True, legend=False)
        texts = [t.get_text() for t in ax.texts]
        legend = ax.get_legend()
        plt.close(fig)
        return texts, legend

    def test_draws_series_without_a_per_panel_legend(self):
        texts, legend = self._draw("decode", [
            {"prompt_tokens": {"median": 4096},
             "decode_tps": {"median": 30, "min": 29, "max": 31}}])
        self.assertEqual(texts, [])        # data was drawn, so no "no data" note
        self.assertIsNone(legend)          # the grid supplies one legend itself

    def test_still_says_so_when_a_metric_has_no_data(self):
        texts, _legend = self._draw("decode", [])
        self.assertTrue(any("no decode data" in t for t in texts), texts)


if __name__ == "__main__":
    unittest.main()
