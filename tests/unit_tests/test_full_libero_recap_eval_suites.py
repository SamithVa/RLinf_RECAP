# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

EVAL_DIR = Path(__file__).resolve().parents[2] / "examples/sft/full_libero_recap"


class FullLiberoRecapEvaluatorTest(unittest.TestCase):
    def setUp(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "full_libero_recap_eval_suites", EVAL_DIR / "eval_suites.py"
        )
        assert spec is not None and spec.loader is not None
        self.driver = importlib.util.module_from_spec(spec)
        previous_settings = sys.modules.pop("settings", None)
        try:
            with patch.object(sys, "path", [str(EVAL_DIR), *sys.path]):
                spec.loader.exec_module(self.driver)
        finally:
            sys.modules.pop("settings", None)
            if previous_settings is not None:
                sys.modules["settings"] = previous_settings
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.driver.DATA_ROOT = self.root
        self.enterContext(
            patch.object(
                self.driver, "_checkpoint", return_value=self.root / "weights.pt"
            )
        )
        self.launch = self.enterContext(patch.object(self.driver.subprocess, "run"))
        self.enterContext(patch.dict(os.environ, clear=True))

    def test_rollout_budget_and_socket_path(self) -> None:
        cases = (
            ("libero_spatial", 240, 32, 3840),
            ("libero_object", 280, 32, 4608),
            ("libero_goal", 320, 32, 5120),
            ("libero_10", 512, 32, 8192),
            ("libero_object", 280, 64, 2592),
        )
        for suite, horizon, environments, budget in cases:
            with self.subTest(suite=suite, environments=environments):
                self.driver._evaluate(22835, 195, suite, "0,1", str(environments))
                command = self.launch.call_args.args[0]
                self.assertIn(f"env.eval.max_episode_steps={horizon}", command)
                self.assertIn(f"env.eval.max_steps_per_rollout_epoch={budget}", command)
                prefix = self.launch.call_args.kwargs["env"]["RAY_TMPDIR"]
                self.assertTrue(prefix.endswith(suite.removeprefix("libero_")))
                socket = f"{prefix}/ray/session_2026-12-17_09-25-38_506183_1234567/sockets/plasma_store"
                self.assertLessEqual(len(socket.encode()), 107)

    def test_software_rendering_is_opt_in_for_goal_and_libero10(self) -> None:
        for libraries, suite, renderer in (
            (None, "libero_10", "egl"),
            ("/opt/osmesa", "libero_10", "osmesa"),
            ("/opt/osmesa", "libero_goal", "osmesa"),
            ("/opt/osmesa", "libero_spatial", "egl"),
            ("/opt/osmesa", "libero_object", "egl"),
        ):
            with (
                self.subTest(libraries=libraries, suite=suite),
                patch.dict(
                    os.environ, {"MUJOCO_GL": "egl", "LD_LIBRARY_PATH": "/opt/egl"}
                ),
            ):
                if libraries is not None:
                    os.environ["RECAP_OSMESA_LIBDIR"] = libraries
                self.driver._evaluate(22835, 195, suite, "0,1", "32")
                self.assertIn(
                    f"+experiment.renderer={renderer}", self.launch.call_args.args[0]
                )
                env = self.launch.call_args.kwargs["env"]
                self.assertEqual(env["MUJOCO_GL"], renderer)
                if renderer == "osmesa":
                    self.assertEqual(env["LD_LIBRARY_PATH"], "/opt/osmesa:/opt/egl")
                    self.assertEqual(env["PYOPENGL_PLATFORM"], "osmesa")
                    self.assertEqual(env["LP_NUM_THREADS"], "1")

    def test_remote_job_only_defers_its_assigned_suite(self) -> None:
        marker = self.root / "eval/.remote-seed-196"
        marker.parent.mkdir()
        log = self.root / "remote.log"
        log.write_text("running\n")
        marker.write_text(f"{log}\nlibero_10\n")

        with patch.object(self.driver.time, "sleep") as pause:
            self.driver._evaluate(22835, 196, "libero_goal", "2,3", "32")
        pause.assert_not_called()
        self.launch.assert_called_once()

        self.launch.reset_mock()
        with patch.object(
            self.driver.time,
            "sleep",
            side_effect=lambda _: log.write_text(
                "2026-12-17T03:00:00Z seed196_exit=1\n"
            ),
        ) as pause:
            self.driver._evaluate(22835, 196, "libero_10", "0,1", "32")
        pause.assert_called_once()
        self.launch.assert_called_once()

        self.launch.reset_mock()
        receipt = self.root / "eval/196/step22835/libero_10/eval_result.json"
        receipt.write_text('{"status": "passed"}\n')
        log.write_text("running\n")
        with patch.object(self.driver.time, "sleep") as pause:
            self.driver._evaluate(22835, 196, "libero_10", "0,1", "32")
        pause.assert_not_called()
        self.launch.assert_not_called()
