import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import yaml

if __package__:
    from .test_iluvatar_runner_ci import timeout_wrapper_unsupported
else:
    from test_iluvatar_runner_ci import timeout_wrapper_unsupported


REPO_ROOT = Path(__file__).resolve().parents[2]
MATRIX_SCRIPT = REPO_ROOT / ".github/scripts/ci/resolve_ci_matrix.rb"
TIMEOUT_SCRIPT = REPO_ROOT / ".github/scripts/ci/run_with_timeout.sh"
GATE_SCRIPT = REPO_ROOT / ".github/scripts/ci/check_ci_results.sh"
CONFIG_DIR = REPO_ROOT / ".github/configs"
PLATFORM_REGISTRY = yaml.safe_load(
    (CONFIG_DIR / "platforms.yml").read_text(encoding="utf-8")
)["platforms"]
ALL_ENABLED_PLATFORMS = [
    name
    for name, settings in PLATFORM_REGISTRY.items()
    if not isinstance(settings, dict) or settings.get("enabled", True)
]


def enabled_platform_or_matrix(platform):
    return [platform] if platform in ALL_ENABLED_PLATFORMS else []


class CiMatrixRoutingTest(unittest.TestCase):
    def test_musa_alias_routes_to_mthreads(self):
        for context in (
            {"event_name": "pull_request", "labels": ["platform:musa"]},
            {"event_name": "pull_request", "labels": ["platform:musa", "platform:mthreads"]},
            {"event_name": "workflow_dispatch", "selection": "musa,mthreads"},
            {"event_name": "issue_comment", "comment": "/test musa",
             "is_pull_request": True, "permission": "write"},
            {"event_name": "issue_comment", "comment": "/test",
             "labels": ["platform:musa"], "is_pull_request": True,
             "permission": "write"},
        ):
            with self.subTest(context=context):
                outputs, _ = self.resolve(context)
                self.assertEqual(outputs["platforms"], ["mthreads"])

    def resolve(self, context, config_dir=CONFIG_DIR):
        with tempfile.TemporaryDirectory() as temp_dir:
            context_path = Path(temp_dir) / "context.json"
            output_path = Path(temp_dir) / "github-output"
            context_path.write_text(json.dumps(context))
            env = os.environ.copy()
            env["GITHUB_OUTPUT"] = str(output_path)
            result = subprocess.run(
                ["ruby", str(MATRIX_SCRIPT), str(config_dir), str(context_path)],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
            outputs["matrix"] = json.loads(outputs["matrix"])
            outputs["platforms"] = json.loads(outputs["platforms"])
            return outputs, result.stdout

    def test_iluvatar_proxy_replaces_only_the_target_pr_suites(self):
        with tempfile.TemporaryDirectory() as directory:
            configs = shutil.copytree(CONFIG_DIR, Path(directory) / "configs")
            path = configs / "platforms.yml"
            registry = yaml.safe_load(path.read_text())
            registry["platforms"]["iluvatar"]["proxy_diagnostics_source"] = "test/FlagCX:proxy"
            path.write_text(yaml.safe_dump(registry, sort_keys=False))
            pr = dict(event_name="pull_request", repository="test/FlagCX", head_ref="proxy",
                      files=[".github/workflows/unit-test.yml"])
            others = [p for p in ALL_ENABLED_PLATFORMS if p != "iluvatar"]
            for overrides, diagnostic, regular in (
                ({}, True, others),
                ({"labels": ["platform:iluvatar"]}, True, []),
                ({"labels": ["platform:cuda"]}, False, ["cuda"]),
                ({"level": "L0"}, False, ALL_ENABLED_PLATFORMS),
                ({"level": "L3", "labels": ["platform:cuda"]}, True, others),
                ({"repository": "other/FlagCX"}, False, ALL_ENABLED_PLATFORMS),
                ({"head_ref": "other"}, False, ALL_ENABLED_PLATFORMS),
                ({"event_name": "schedule"}, False, ALL_ENABLED_PLATFORMS),
                (dict(event_name="issue_comment", comment="/test iluvatar",
                      is_pull_request=True, permission="write"), True, []),
                (dict(event_name="issue_comment", comment="/test iluvatar",
                      is_pull_request=True, permission="read"), False, []),
            ):
                with self.subTest(overrides=overrides):
                    out, _ = self.resolve(dict(pr, **overrides), configs)
                    self.assertEqual(out["iluvatar_proxy"], str(diagnostic).lower())
                    self.assertEqual(out["platforms"], regular)
                    self.assertEqual(out["has_platforms"], str(bool(regular)).lower())
                    self.assertEqual([m["platform"] for m in out["matrix"]["include"]], regular)

    def test_metax_full_coverage_includes_other_workloads(self):
        config = yaml.safe_load((CONFIG_DIR / "metax.yml").read_text())
        self.assertIn("symmem", config["unit_test_suites"])
        self.assertIn("core", config["unit_test_suites"])
        for context in (
            {"event_name": "pull_request", "labels": ["platform:metax"]},
            {"event_name": "workflow_dispatch", "selection": "metax", "level": "L2"},
            {"event_name": "workflow_dispatch", "selection": "metax", "level": "L3"},
            {"event_name": "pull_request", "labels": ["platform:cuda", "platform:metax"]},
            {"event_name": "push"},
        ):
            with self.subTest(context=context):
                outputs, _ = self.resolve(context)
                self.assertIn("metax", outputs["platforms"])
                self.assertIn("metax", [p["platform"] for p in outputs["matrix"]["include"]])
        workflow = yaml.safe_load((REPO_ROOT / '.github/workflows/unit-test.yml').read_text())
        for job in ('performance_tests', 'torch_api_tests'):
            self.assertEqual(workflow['jobs'][job]['with']['platforms'],
                             '${{ needs.prepare.outputs.platforms }}')

    def test_push_and_schedule_always_run_all_enabled_platforms(self):
        self.assertEqual(
            ALL_ENABLED_PLATFORMS,
            [
                "cuda",
                "hygon",
                "iluvatar",
                "metax",
                "kunlunxin",
                "mthreads",
                "ppu",
                "ascend",
                "enflame",
            ],
        )
        for event_name in ("push", "schedule"):
            with self.subTest(event=event_name):
                outputs, _ = self.resolve({"event_name": event_name})
                self.assertEqual(outputs["platforms"], ALL_ENABLED_PLATFORMS)

    def test_shared_gtest_and_perf_helpers_run_full_matrix(self):
        shared = yaml.safe_load((CONFIG_DIR / "platforms.yml").read_text())["shared_paths_watch"]
        iluvatar = yaml.safe_load((CONFIG_DIR / "iluvatar.yml").read_text())["paths_watch"]
        for name in ("run_gtest_rank_xml.sh", "check_required_gtests.py", "run_perf_modes.sh",
                     "perf_plan.py", "perf_execution.py", "perf_evidence.py", "run_perf_rank.py",
                     "run_runner_mpi.sh", "timeout_helper.py"):
            path = ".github/scripts/ci/" + name
            with self.subTest(path=path):
                outputs, _ = self.resolve({"event_name": "pull_request", "files": [path]})
                self.assertEqual(outputs["level"], "L2")
                self.assertEqual(outputs["platforms"], ALL_ENABLED_PLATFORMS)
                # Unmapped paths also select all platforms, so check ownership explicitly.
                self.assertIn(path, shared)
                self.assertNotIn(path, iluvatar)

    def test_common_changes_select_all_platforms(self):
        for path in ("flagcx/core/group.cc", "flagcx/adaptor/include/device_api/comm_traits.h",
                     "flagcx/adaptor/include/device_api/flagcx_device_core.h",
                     "test/kernel/include/device_barrier_probe.h",
                     "test/kernel/include/device_ir_barrier.cuh",
                     "test/kernel/include/flush_completion.h"):
            with self.subTest(path=path):
                outputs, _ = self.resolve({"event_name": "pull_request", "files": [path]})
                self.assertEqual(outputs["platforms"], ALL_ENABLED_PLATFORMS)

    def test_platform_specific_changes_select_only_matching_platform(self):
        for path, expected in (
            ("flagcx/adaptor/include/device_api/musa_proxy_sync.h", enabled_platform_or_matrix("mthreads")),
            ("flagcx/adaptor/include/device_api/ppu_platform_traits.h", enabled_platform_or_matrix("ppu")),
            ("flagcx/adaptor/include/device_api/nvidia_comm_traits.h", enabled_platform_or_matrix("cuda")),
            ("test/kernel/include/nvshmem_adaptor_kernel.h", enabled_platform_or_matrix("cuda")),
            (".github/docker/repair_cann_shmem.py", enabled_platform_or_matrix("ascend")),
            (
                "test/kernel/maca/device_api_host_helpers.cu",
                enabled_platform_or_matrix("metax"),
            ),
            (
                "flagcx/adaptor/device/cuda_adaptor.cc",
                enabled_platform_or_matrix("cuda"),
            ),
            (
                "flagcx/adaptor/device/ixcuda_adaptor.cc",
                enabled_platform_or_matrix("iluvatar"),
            ),
            (
                "docker/iluvatar-ci.Dockerfile",
                enabled_platform_or_matrix("iluvatar"),
            ),
            (
                "flagcx/adaptor/device/cann_adaptor.cc",
                enabled_platform_or_matrix("ascend"),
            ),
            (".github/scripts/set_env/enflame.sh", ["enflame"]),
            (
                ".github/scripts/ci/run_ppu_workload.sh",
                enabled_platform_or_matrix("ppu"),
            ),
            (
                "flagcx/adaptor/device/duhip_adaptor.cc",
                enabled_platform_or_matrix("hygon"),
            ),
            (
                "flagcx/adaptor/ccl/durccl_adaptor.cc",
                enabled_platform_or_matrix("hygon"),
            ),
            ("test/kernel/du/device_ir.hip", enabled_platform_or_matrix("hygon")),
            (
                "test/kernel/du/nested/device_ir.hip",
                enabled_platform_or_matrix("hygon"),
            ),
            (
                "flagcx/adaptor/kernel/du/nested/kernel.hip",
                enabled_platform_or_matrix("hygon"),
            ),
            (
                "test/kernel/maca/nested/foo.cu",
                enabled_platform_or_matrix("metax"),
            ),
            (
                "flagcx/adaptor/kernel/nvidia/nested/foo.cu",
                enabled_platform_or_matrix("cuda"),
            ),
            (
                "flagcx/adaptor/kernel/common/nested/foo.h",
                [p for p in ("cuda", "hygon", "mthreads", "ppu") if p in ALL_ENABLED_PLATFORMS]
                or ALL_ENABLED_PLATFORMS,
            ),
            (
                "test/kernel/nvidia/nested/foo.cu",
                enabled_platform_or_matrix("cuda"),
            ),
            (
                ".github/scripts/ci/run_iluvatar_workload.sh",
                enabled_platform_or_matrix("iluvatar"),
            ),
            (
                ".github/scripts/ci/run_cuda_workload.sh",
                enabled_platform_or_matrix("cuda"),
            ),
            (
                ".github/scripts/ci/run_cuda_perf_experimental.sh",
                enabled_platform_or_matrix("cuda"),
            ),
            (
                ".github/scripts/ci/run_hygon_perf_experimental.sh",
                enabled_platform_or_matrix("hygon"),
            ),
            (
                ".github/scripts/ci/run_mthreads_perf_experimental.sh",
                enabled_platform_or_matrix("mthreads"),
            ),
            (
                ".github/scripts/ci/check_musa_runtime.py",
                enabled_platform_or_matrix("mthreads"),
            ),
            (
                "flagcx/adaptor/kernel/musa/flagcx_reduce_kernel_device.mu",
                enabled_platform_or_matrix("mthreads"),
            ),
            (
                "test/kernel/musa/device_api.mu",
                enabled_platform_or_matrix("mthreads"),
            ),
            (
                ".github/scripts/ci/run_metax_workload.sh",
                enabled_platform_or_matrix("metax"),
            ),
            (
                ".github/scripts/ci/run_metax_perf_experimental.sh",
                enabled_platform_or_matrix("metax"),
            ),
        ):
            with self.subTest(path=path):
                outputs, _ = self.resolve(
                    {"event_name": "pull_request", "files": [path]}
                )
                self.assertEqual(outputs["platforms"], expected)

    def test_platform_labels_override_paths_for_enabled_platforms(self):
        for platform in ("enflame", "kunlunxin"):
            with self.subTest(platform=platform):
                outputs, _ = self.resolve(
                    {
                        "event_name": "pull_request",
                        "labels": [f"platform:{platform}"],
                        "files": ["README.md"],
                    }
                )
                self.assertEqual(outputs["platforms"], [platform])

    def test_all_label_forces_full_matrix(self):
        outputs, _ = self.resolve(
            {"event_name": "pull_request", "labels": ["platform:all"]}
        )
        self.assertEqual(outputs["platforms"], ALL_ENABLED_PLATFORMS)

    def test_empty_pr_changes_skip_hardware_matrix(self):
        outputs, _ = self.resolve(
            {"event_name": "pull_request", "files": []}
        )
        self.assertEqual(outputs["platforms"], [])
        self.assertEqual(outputs["has_platforms"], "false")

    def test_unclassified_pr_changes_use_full_matrix(self):
        outputs, _ = self.resolve(
            {"event_name": "pull_request", "files": ["README.md"]}
        )
        self.assertEqual(outputs["platforms"], ALL_ENABLED_PLATFORMS)

    def test_unmapped_ci_source_change_falls_back_to_all_platforms(self):
        outputs, _ = self.resolve(
            {
                "event_name": "pull_request",
                "files": [".github/scripts/ci/new_backend_ci.sh"],
            }
        )
        self.assertEqual(outputs["platforms"], ALL_ENABLED_PLATFORMS)

    def test_unmapped_path_fallback_is_visible_and_never_blocks_planning(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            context_path = Path(temp_dir) / "context.json"
            output_path = Path(temp_dir) / "github-output"
            plan_path = Path(temp_dir) / "plan.json"
            summary_path = Path(temp_dir) / "summary.md"
            context_path.write_text(json.dumps({
                "event_name": "pull_request", "files": ["new/unknown/path.cc"]
            }))
            env = dict(os.environ, GITHUB_OUTPUT=str(output_path),
                       FLAGCX_CI_PLAN_PATH=str(plan_path),
                       GITHUB_STEP_SUMMARY=str(summary_path))
            result = subprocess.run(
                ["ruby", str(MATRIX_SCRIPT), str(CONFIG_DIR), str(context_path)],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(plan_path.read_text())
            summary = summary_path.read_text()
            self.assertEqual(plan["platforms"], ALL_ENABLED_PLATFORMS)
            blocked = [(platform, mode + "/*") for platform in ("kunlunxin", "enflame")
                       for mode in ("hybrid", "unirunner")]
            self.assertCountEqual([(item["platform"], item["name"]) for item in plan["blocked"]], blocked)
            for platform, selector in blocked:
                self.assertIn(f"{platform}/perf/{selector}", summary.split("### Blocked work")[1])
            self.assertIn("Unmapped path", " ".join(plan["routing_reason"]))
            self.assertIn("Blocked work", summary)
            self.assertIn("full platform matrix", summary)

    def test_levels_select_the_expected_workloads(self):
        for level in ("L0", "L1", "L2", "L3"):
            with self.subTest(level=level):
                outputs, _ = self.resolve({
                    "event_name": "workflow_dispatch", "selection": "cuda", "level": level
                })
                self.assertEqual(outputs["level"], level)

    def test_level_labels_escalate_without_downgrading(self):
        outputs, _ = self.resolve({
            "event_name": "pull_request", "labels": ["level:L1", "level:L3"],
            "files": ["flagcx/adaptor/device/cuda_adaptor.cc"], "level": "L0",
        })
        self.assertEqual(outputs["level"], "L3")

    def test_l3_pr_level_selects_full_matrix_without_platform_override(self):
        outputs, _ = self.resolve({
            "event_name": "pull_request", "labels": ["level:L3"],
            "files": ["flagcx/adaptor/device/cuda_adaptor.cc"],
        })
        self.assertEqual(outputs["platforms"], ALL_ENABLED_PLATFORMS)

    def test_l3_selects_full_matrix_after_platform_routing(self):
        cases = (
            {"event_name": "pull_request", "labels": ["level:L3", "platform:cuda"]},
            {"event_name": "workflow_dispatch", "selection": "cuda", "level": "L3"},
            {"event_name": "issue_comment", "comment": "/test cuda", "level": "L3",
             "is_pull_request": True, "permission": "write"},
        )
        for context in cases:
            with self.subTest(context=context):
                outputs, _ = self.resolve(context)
                self.assertEqual(outputs["platforms"], ALL_ENABLED_PLATFORMS)

    def test_l3_ignore_test_projection_preserves_selectors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            context_path = Path(temp_dir) / "context.json"
            output_path = Path(temp_dir) / "github-output"
            plan_path = Path(temp_dir) / "plan.json"
            summary_path = Path(temp_dir) / "summary.md"
            context_path.write_text(json.dumps({
                "event_name": "workflow_dispatch", "selection": "metax", "level": "L2"
            }))
            env = dict(os.environ, GITHUB_OUTPUT=str(output_path),
                       FLAGCX_CI_PLAN_PATH=str(plan_path),
                       GITHUB_STEP_SUMMARY=str(summary_path))
            subprocess.run(
                ["ruby", str(MATRIX_SCRIPT), str(CONFIG_DIR), str(context_path)],
                check=True, capture_output=True, text=True, env=env,
            )
            entries = json.loads(plan_path.read_text())["ignore_test"]
            perf_entries = [
                entry for entry in entries
                if entry["platform"] == "metax" and entry["kind"] == "perf"
            ]
            self.assertEqual(len(perf_entries), 1)
            entry = perf_entries[0]
            self.assertEqual(entry["mode"], "homo")
            self.assertEqual(entry["status"], "TEMP_SKIP")
            self.assertEqual(entry["operations"], ["allreduce", "reducescatter"])
            summary = summary_path.read_text()
            self.assertIn('"mode":"homo"', summary)

            expected_gtest = yaml.safe_load(
                (CONFIG_DIR / "metax.yml").read_text()
            )["ignore_test"]["gtest"]
            gtest_entries = [
                entry for entry in entries
                if entry["platform"] == "metax" and entry["kind"] == "gtest"
            ]
            self.assertCountEqual(
                [entry["suite"] for entry in gtest_entries],
                [entry["suite"] for entry in expected_gtest],
            )
            for expected in expected_gtest:
                with self.subTest(suite=expected["suite"]):
                    entry = next(
                        entry for entry in gtest_entries
                        if entry["suite"] == expected["suite"]
                    )
                    self.assertEqual(entry["tests"], expected["tests"])
                    self.assertEqual(entry["reason"], expected["reason"])
                    summary_line = next(
                        line for line in summary.splitlines()
                        if line.startswith(f'- **metax/gtest/{expected["suite"]}:**')
                    )
                    self.assertIn(expected["reason"], summary_line)
                    self.assertIn(
                        json.dumps(expected["tests"], separators=(",", ":")),
                        summary_line,
                    )

    def test_mixed_platform_and_unknown_changes_run_all_platforms(self):
        outputs, _ = self.resolve(
            {"event_name": "pull_request", "files": [
                "flagcx/adaptor/device/cuda_adaptor.cc", "new/shared/file.cc"
            ]}
        )
        self.assertEqual(outputs["platforms"], ALL_ENABLED_PLATFORMS)

    def test_unregistered_vendor_paths_use_full_matrix(self):
        outputs, _ = self.resolve({
            "event_name": "pull_request",
            "files": ["flagcx/adaptor/device/mlu_adaptor.cc"],
        })
        self.assertEqual(outputs["platforms"], ALL_ENABLED_PLATFORMS)

    def test_fork_repository_and_immutable_ref_are_forwarded(self):
        outputs, _ = self.resolve({
            "event_name": "pull_request", "repository": "contributor/FlagCX",
            "ref": "a" * 40, "labels": ["platform:enflame"],
        })
        self.assertEqual(outputs["repository"], "contributor/FlagCX")
        self.assertEqual(outputs["ref"], "a" * 40)

    def test_comment_without_platform_respects_labels(self):
        outputs, _ = self.resolve({
            "event_name": "issue_comment", "comment": "/test", "permission": "admin",
            "is_pull_request": True, "labels": ["platform:enflame"],
            "files": ["flagcx/core/group.cc"],
        })
        self.assertEqual(outputs["platforms"], ["enflame"])

    def test_every_platform_config_has_watch_patterns(self):
        for platform in ALL_ENABLED_PLATFORMS:
            with self.subTest(platform=platform):
                config = (CONFIG_DIR / f"{platform}.yml").read_text()
                self.assertIn("paths_watch:", config)
                self.assertIn(f".github/configs/{platform}.yml", config)

    def test_dispatch_selection_and_comment_commands(self):
        for event_name, extra, expected in (
            ("workflow_dispatch", {"selection": "iluvatar"}, ["iluvatar"]),
            ("issue_comment", {"comment": "/test iluvatar", "permission": "write",
                               "is_pull_request": True}, ["iluvatar"]),
            ("workflow_dispatch", {"selection": "enflame"}, ["enflame"]),
            (
                "issue_comment",
                {
                    "comment": "/test enflame",
                    "permission": "write",
                    "is_pull_request": True,
                },
                ["enflame"],
            ),
            ("workflow_dispatch", {"selection": "kunlunxin"}, ["kunlunxin"]),
            (
                "issue_comment",
                {
                    "comment": "/test kunlunxin",
                    "permission": "write",
                    "is_pull_request": True,
                },
                ["kunlunxin"],
            ),
            (
                "issue_comment",
                {
                    "comment": "/test all",
                    "permission": "maintain",
                    "is_pull_request": True,
                },
                ALL_ENABLED_PLATFORMS,
            ),
            (
                "issue_comment",
                {
                    "comment": "/test",
                    "permission": "write",
                    "is_pull_request": True,
                    "files": ["flagcx/adaptor/device/cuda_adaptor.cc"],
                },
                enabled_platform_or_matrix("cuda"),
            ),
        ):
            with self.subTest(event=event_name, extra=extra):
                outputs, _ = self.resolve({"event_name": event_name, **extra})
                self.assertEqual(outputs["platforms"], expected)

    def test_comment_trigger_requires_pull_request_command_and_write_permission(self):
        cases = (
            {"comment": "/test", "permission": "read", "is_pull_request": True},
            {"comment": "/test", "permission": "write", "is_pull_request": False},
            {"comment": "please /test metax", "permission": "write", "is_pull_request": True},
        )
        for extra in cases:
            with self.subTest(extra=extra):
                outputs, _ = self.resolve({"event_name": "issue_comment", **extra})
                self.assertEqual(outputs["active"], "false")
                self.assertEqual(outputs["platforms"], [])

    def test_unknown_label_and_selection_fail_closed(self):
        for context in (
            {"event_name": "pull_request", "labels": ["platform:unknown"]},
            {"event_name": "workflow_dispatch", "selection": "unknown"},
        ):
            with self.subTest(context=context), tempfile.TemporaryDirectory() as temp_dir:
                context_path = Path(temp_dir) / "context.json"
                context_path.write_text(json.dumps(context))
                env = os.environ.copy()
                env["GITHUB_OUTPUT"] = str(Path(temp_dir) / "output")
                result = subprocess.run(
                    ["ruby", str(MATRIX_SCRIPT), str(CONFIG_DIR), str(context_path)],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertNotEqual(result.returncode, 0)


class CiRetryTest(unittest.TestCase):
    def test_suite_waits_for_slow_log_writers(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for status, writer_status in ((0, 0), (7, 0), (0, 9), (7, 9)):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(status=status, writer=writer_status):
                root = Path(tmp)
                config = root / "fixture.sh"
                config.write_text("flagcx_ci_configure_suite() { echo final-out; echo final-err >&2; "
                                  f"exit {status}; }}\n")
                tee = root / "tee"
                tee.write_text("""#!/bin/bash
if [[ "$*" != *suites/* ]]; then exec "$REAL_TEE" "$@"; fi
while IFS= read -r line; do
  sleep 0.3
  echo "$line" >> "$2"
done
exit "$WRITER_STATUS"
""")
                tee.chmod(0o755)
                env = dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}", GITHUB_WORKSPACE=str(REPO_ROOT),
                           REAL_TEE=shutil.which("tee"), WRITER_STATUS=str(writer_status),
                           FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off")
                proc = subprocess.run(["bash", TIMEOUT_SCRIPT.with_name("run_unit_test.sh"), config, "fixture"],
                                      env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(proc.returncode, status or int(bool(writer_status)), proc.stderr)
                self.assertCountEqual((root / "suites/fixture.log").read_text().splitlines(),
                                      ["final-out", "final-err"])

    @classmethod
    def setUpClass(cls):
        reason = timeout_wrapper_unsupported()
        if reason:
            raise unittest.SkipTest(reason)

    def run_wrapper(self, command, *, timeout="5s"):
        env = os.environ.copy()
        env.update(
            {
                "FLAGCX_CI_TEST_TIMEOUT": timeout,
                "FLAGCX_CI_TEST_KILL_AFTER": "1s",
                "FLAGCX_CI_TEST_LABEL": "retry-test",
            }
        )
        return subprocess.run(
            ["bash", str(TIMEOUT_SCRIPT), "bash", "-c", command],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
        )

    def test_explicit_retry_is_reported_as_flaky(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            marker = Path(temp_dir) / "first-attempt"
            summary = Path(temp_dir) / "summary.md"
            ready = Path(temp_dir) / "ready"
            ready.touch()
            command = ('[[ ! -e "$FLAGCX_CI_TEST_READY" ]] || exit 9; '
                       'if [[ ! -e "$MARKER" ]]; then touch "$MARKER"; exit 7; fi')
            env = dict(os.environ, FLAGCX_CI_SUITE_CONTROL=temp_dir, FLAGCX_CI_TEST_READY=str(ready))
            env["MARKER"] = str(marker)
            env["GITHUB_STEP_SUMMARY"] = str(summary)
            env["FLAGCX_CI_LOG_DIR"] = str(Path(temp_dir) / "attempt-logs")
            env.update(
                {
                    "FLAGCX_CI_TEST_MAX_ATTEMPTS": "2",
                    "FLAGCX_CI_TEST_TIMEOUT": "5s",
                    "FLAGCX_CI_TEST_KILL_AFTER": "1s",
                    "FLAGCX_CI_TEST_LABEL": "retry-test",
                }
            )
            result = subprocess.run(
                ["bash", str(TIMEOUT_SCRIPT), "bash", "-c", command],
                capture_output=True,
                text=True,
                env=env,
                timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("passed on retry 1", result.stdout)
            self.assertIn("::warning title=Flaky CI test::", result.stdout)
            self.assertIn("First attempt log", summary.read_text())
            self.assertTrue(ready.is_file())
            attempt_dirs = list((Path(temp_dir) / "attempt-logs").glob("retry-test.*"))
            self.assertEqual(len(attempt_dirs), 1)
            self.assertTrue((attempt_dirs[0] / "attempt-1.log").exists())
            self.assertTrue((attempt_dirs[0] / "attempt-2.log").exists())

    def test_persistent_failure_runs_once_then_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            count_file = Path(temp_dir) / "count"
            command = 'n=$(cat "$COUNT_FILE" 2>/dev/null || echo 0); echo $((n + 1)) > "$COUNT_FILE"; exit 9'
            env = os.environ.copy()
            env["COUNT_FILE"] = str(count_file)
            env.update(
                {
                    "FLAGCX_CI_TEST_TIMEOUT": "5s",
                    "FLAGCX_CI_TEST_KILL_AFTER": "1s",
                    "FLAGCX_CI_TEST_LABEL": "retry-test",
                }
            )
            result = subprocess.run(
                ["bash", str(TIMEOUT_SCRIPT), "bash", "-c", command],
                capture_output=True,
                text=True,
                env=env,
                timeout=15,
            )
            attempts = count_file.read_text().strip()
        self.assertEqual(result.returncode, 9)
        self.assertEqual(attempts, "1")

    def test_explicit_timeout_retry_can_recover(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            marker = Path(temp_dir) / "first-attempt"
            command = 'if [[ ! -e "$MARKER" ]]; then touch "$MARKER"; sleep 3; else exit 0; fi'
            env = os.environ.copy()
            env["MARKER"] = str(marker)
            env.update(
                {
                    "FLAGCX_CI_TEST_MAX_ATTEMPTS": "2",
                    "FLAGCX_CI_TEST_TIMEOUT": "1s",
                    "FLAGCX_CI_TEST_KILL_AFTER": "1s",
                    "FLAGCX_CI_TEST_LABEL": "timeout-test",
                }
            )
            result = subprocess.run(
                ["bash", str(TIMEOUT_SCRIPT), "bash", "-c", command],
                capture_output=True,
                text=True,
                env=env,
                timeout=15,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("passed on retry 1", result.stdout)
        self.assertIn("watchdog expired on attempt 1", result.stderr)
        self.assertIn("limit-source=invocation", result.stderr)

    def test_default_policy_does_not_retry(self):
        result = self.run_wrapper("exit 8")
        self.assertEqual(result.returncode, 8)
        self.assertEqual(result.stderr.count("retrying once"), 0)

    def test_identical_labels_keep_separate_invocation_logs(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = dict(os.environ, FLAGCX_CI_LOG_DIR=temporary,
                       FLAGCX_CI_TEST_LABEL="same-label")
            for message in ("first invocation", "second invocation"):
                result = subprocess.run(
                    ["bash", str(TIMEOUT_SCRIPT), "printf", "%s\\n", message],
                    capture_output=True, text=True, env=env, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            logs = list(Path(temporary).glob("same-label.*/attempt-1.log"))
            self.assertEqual(len(logs), 2)
            self.assertEqual({log.read_text().strip() for log in logs},
                             {"first invocation", "second invocation"})

    def test_setup_deadline_includes_ready_and_captured_output(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        script = """
set -eu
source "$1"
if [[ "$2" == handshake ]]; then
  flagcx_ci_wait_for_start() { exec sleep 2; }
fi
end=
flagcx_ci_start_budget end 0.5s
value=unchanged
rc=0
flagcx_ci_setup value "$end" bash -c "$2" || rc=$?
echo "$rc|$value"
"""
        for command, expected in (("echo ready", "0|ready"), ("true", "0|"),
                                  ("echo partial; exit 7", "7|unchanged"),
                                  ("sleep 2 & printf partial", "124|unchanged"),
                                  ("handshake", "124|unchanged")):
            with self.subTest(command=command):
                start = time.monotonic()
                p = subprocess.run(["bash", "-c", script, "bash", TIMEOUT_SCRIPT.with_name("timeouts.sh"),
                                    command], capture_output=True, text=True, timeout=4)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(p.stdout.strip(), expected, p.stderr)
                self.assertLess(time.monotonic() - start, 1.6)

    def test_cancel_unresponsive_child_is_bounded(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        script = """
source "$1"
trap 'flagcx_ci_cancel_child 143' TERM
trap 'flagcx_ci_cancel_child 130' INT
flagcx_ci_run_interruptible bash -c 'trap "" TERM; echo $$ > pid; exec sleep 3'
"""
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sig=sig), tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, FLAGCX_CI_TEST_KILL_AFTER="0.4s")
                with subprocess.Popen(["bash", "-c", script, "bash", TIMEOUT_SCRIPT.with_name("timeouts.sh")],
                                      cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
                    pid_file = Path(tmp) / "pid"
                    until = time.monotonic() + 3
                    while not pid_file.exists() and p.poll() is None and time.monotonic() < until:
                        time.sleep(0.01)
                    child = int(pid_file.read_text())
                    p.send_signal(sig)
                    _, err = p.communicate(timeout=2)
                    self.assertEqual(p.returncode, 128 + sig, err)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(child, 0)

    def test_cancellation_before_child_pid_registration(self):
        # Deliver signals to the parent in the fork-to-assignment window.
        # Capturing both pipes also checks that no writer keeps tee alive.
        # Inline DEBUG handlers keep BASH_SOURCE intact on Bash 4.3.
        inject = """
set -T
trap '
  if [[ "$BASHPID" == "$$" && "$BASH_COMMAND" == "$POINT" ]]; then
    trap - DEBUG
    echo "$!" > child.pid
    kill -"$FIRST" "$BASHPID"
    kill -"$SECOND" "$BASHPID"
  fi
' DEBUG
source "$@"
if [[ "$POINT" == flagcx_ci_child_pid* ]]; then
  trap 'flagcx_ci_cancel_child 130' INT
  trap 'flagcx_ci_cancel_child 143' TERM
  flagcx_ci_run_interruptible sleep 8
fi
"""
        for role in ("mode", "log", "active", "diagnostic", "flagcx_ci_child"):
            script = TIMEOUT_SCRIPT
            args = ["sleep", "8"]
            if role == "flagcx_ci_child":
                script = script.with_name("timeouts.sh")
            pid_name = "flagcx_ci_child" if role == "mode" else role
            if role == "mode":
                script = script.with_name("run_perf_modes.sh")
                args = ["unused"]
            for first, second, code in (("TERM", "INT", 143), ("INT", "TERM", 130)):
                with self.subTest(role=role, first=first), tempfile.TemporaryDirectory() as tmp:
                    env = dict(os.environ, POINT=pid_name + "_pid=$!", FIRST=first, SECOND=second,
                               FLAGCX_CI_PLATFORM="cuda", FLAGCX_CI_LOG_DIR=tmp,
                               FLAGCX_CI_TEST_TIMEOUT="12s", FLAGCX_CI_TEST_KILL_AFTER="0.3s",
                               FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="auto", FLAGCX_CI_TEST_MAX_ATTEMPTS="2")
                    proc = subprocess.Popen(["bash", "-c", inject, "bash", str(script), *args],
                                            cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                            text=True, start_new_session=True)
                    try:
                        out, err = proc.communicate(timeout=6)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.communicate(timeout=10)
                        raise
                    self.assertEqual(proc.returncode, code, out + err)
                    self.assertNotIn("retrying once", err)
                    self.assertNotIn("PERF PLAN ERROR", err)
                    pid = int((Path(tmp) / "child.pid").read_text())
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)

    def test_cancellation_during_launcher_startup(self):
        for sig, grace in ((signal.SIGTERM, "1s"), (signal.SIGINT, "0.3s"), (signal.SIGINT, "5s")):
            with self.subTest(sig=sig, grace=grace), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                # Pause before exec of GNU timeout, while the launcher still
                # shares the wrapper's group. Also exercise the KILL fallback.
                (root / "sitecustomize.py").write_text("""import os, signal, sys, time
if sys.argv[0].endswith("timeout_helper.py") and sys.argv[1:2] == ["launch"]:
    if os.path.exists("ignore-term"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open("ready", "w") as stream:
        print(os.getpid(), file=stream)
    time.sleep(1.5)
""")
                if sig == signal.SIGINT:
                    (root / "ignore-term").touch()
                env = dict(os.environ, PYTHONPATH=tmp, FLAGCX_CI_LOG_DIR=tmp,
                           FLAGCX_CI_TEST_TIMEOUT="10s", FLAGCX_CI_TEST_KILL_AFTER=grace,
                           FLAGCX_CI_TEST_MAX_ATTEMPTS="2")
                process = subprocess.Popen(
                    ["bash", str(TIMEOUT_SCRIPT), "touch", "ran"], cwd=tmp, env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
                try:
                    ready = root / "ready"
                    deadline = time.monotonic() + 5
                    while not (ready.exists() and ready.stat().st_size) and time.monotonic() < deadline:
                        if process.poll() is not None:
                            self.fail(process.communicate(timeout=5)[1])
                        time.sleep(0.01)
                    pid = int(ready.read_text())
                    process.send_signal(sig)
                    stdout, stderr = process.communicate(timeout=6)
                    self.assertEqual(process.returncode, 128 + sig, stdout + stderr)
                    self.assertNotIn("retrying once", stderr)
                    self.assertFalse((root / "ran").exists())
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate(timeout=5)

    def test_bounded_log_drain_with_detached_writer(self):
        # Double-fork and detach. Linux subreapers own the orphan, too.
        payload = """
import os, sys, time
if not os.fork():
    if os.fork():
        os._exit(0)
    os.setsid()
    os.closerange(2 if sys.argv[1] == "keep" else 1, 2048)
    with open("writer.pid", "w") as marker:
        print(os.getpid(), file=marker)
    time.sleep(15)
    os._exit(0)
os.wait()
print("logged before cancellation", flush=True)
if sys.argv[2] == "active":
    time.sleep(12)
"""
        # Observe the exact wait being interrupted, including after the
        # wrapper has already closed its own copy of the pipe writer.
        observe = """
set -T
trap '
  if [[ "$BASHPID" == "$$" && "$BASH_COMMAND" == "$POINT" &&
        ( "$POINT" != *flagcx_ci_child_pid* || ( -n "$log_pid" && -z "$log_fd" ) ) ]]; then
    trap - DEBUG
    echo "$log_pid" > tee.pid
  fi
' DEBUG
source "$@"
"""
        for phase, writer in (("active", "close"), ("active", "keep"), ("log", "keep")):
            # None lets the watchdog expire without an external signal.
            signals = [signal.SIGINT, signal.SIGTERM]
            if phase == "active" and writer == "keep":
                signals.append(None)
            for sig in signals:
                with self.subTest(phase=phase, writer=writer, sig=sig), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    point = ('flagcx_ci_read_completion "$command_deadline" "$grace_seconds"'
                             if phase == "active" else 'wait "$flagcx_ci_child_pid"')
                    env = dict(os.environ, POINT=point, FLAGCX_CI_LOG_DIR=tmp,
                               FLAGCX_CI_TEST_TIMEOUT="20s", FLAGCX_CI_TEST_MAX_ATTEMPTS="2",
                               FLAGCX_CI_TEST_KILL_AFTER="0.4s" if writer == "keep" else "8s",
                               FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off")
                    if phase == "log" and sys.platform.startswith("linux"):
                        # Linux collects the detached writer before the log wait.
                        # Hold the reader after EOF so cancellation still interrupts that wait.
                        tee_cmd = root / "tee"
                        tee_cmd.write_text(f'#!/bin/sh\n"{shutil.which("tee")}" "$@" || exit $?\nexec sleep 5\n')
                        tee_cmd.chmod(0o755)
                        env["PATH"] = tmp + os.pathsep + env["PATH"]
                    if sig is None:
                        env.update(FLAGCX_CI_TEST_TIMEOUT="2s", FLAGCX_CI_TEST_MAX_ATTEMPTS="1",
                                   FLAGCX_CI_ATTEMPT_CONTEXT="detached-writer")
                    proc = subprocess.Popen(
                        ["bash", "-c", observe, "bash", str(TIMEOUT_SCRIPT),
                         "python3", "-c", payload, writer, phase], cwd=tmp, env=env,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
                    detached, tee = root / "writer.pid", root / "tee.pid"
                    try:
                        deadline = time.monotonic() + 6
                        while time.monotonic() < deadline:
                            if (all(p.exists() and p.stat().st_size for p in (detached, tee))
                                    and any("logged before" in p.read_text() for p in root.glob("*/attempt-1.log"))):
                                break
                            time.sleep(0.02)
                        else:
                            self.fail("workload did not reach the expected wait")
                        if sig is not None:
                            proc.send_signal(sig)
                            if writer == "keep":
                                time.sleep(0.08)
                                proc.send_signal(signal.SIGINT if sig == signal.SIGTERM else signal.SIGTERM)
                        out, err = proc.communicate(timeout=6)
                        self.assertEqual(proc.returncode, 124 if sig is None else 128 + sig, out + err)
                        self.assertNotIn("retrying once", err)
                        logs = list(root.glob("*/attempt-*.log"))
                        self.assertEqual(len(logs), 1)
                        self.assertIn("logged before cancellation", logs[0].read_text())
                        marker = logs[0].with_name("timeout-expired-1.log")
                        if sig is None:
                            self.assertEqual(marker.read_text(), logs[0].with_name("timeout.log").read_text())
                        else:
                            self.assertFalse(marker.exists())
                        if sys.platform.startswith("linux"):
                            with self.assertRaises(ProcessLookupError):
                                os.kill(int(detached.read_text()), 0)
                        else:
                            os.kill(int(detached.read_text()), 0)
                        with self.assertRaises(ProcessLookupError):
                            os.kill(int(tee.read_text()), 0)
                    finally:
                        if detached.exists() and detached.stat().st_size:
                            try:
                                os.kill(int(detached.read_text()), signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                        if proc.poll() is None:
                            proc.kill()
                            proc.communicate(timeout=5)

    def test_log_writers_after_command_exit(self):
        payload = """
import os, sys, time
if not os.fork():
    if os.fork():
        os._exit(0)
    os.setsid()
    # Close only the standard streams. A leaked duplicate of stdout
    # would still prevent tee from receiving EOF.
    if sys.argv[1] == "closed":
        os.close(1)
    os.close(2)
    with open("writer.pid", "w") as f:
        print(os.getpid(), file=f)
    time.sleep(12)
    os._exit(0)
os.wait()
while not os.path.exists("writer.pid"):
    time.sleep(0.01)
print("before exit", flush=True)
sys.exit(int(sys.argv[2]))
"""
        for writer, code in (("closed", 0), ("open", 0), ("open", 7), ("open", 124), ("open", 137)):
            with self.subTest(writer=writer, code=code), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT="3s",
                           FLAGCX_CI_TEST_KILL_AFTER="0.4s", FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off")
                try:
                    proc = subprocess.run(["bash", str(TIMEOUT_SCRIPT), "python3", "-c", payload, writer, str(code)],
                                          env=env, cwd=tmp, capture_output=True, text=True, timeout=7)
                    if sys.platform.startswith("linux"):
                        with self.assertRaises(ProcessLookupError):
                            os.kill(int((root / "writer.pid").read_text()), 0)
                    held = writer == "open" and not sys.platform.startswith("linux")
                    self.assertEqual(proc.returncode, code or int(held), proc.stderr)
                    self.assertEqual("log drain failed" in proc.stderr, held)
                    self.assertIn("before exit", next(root.glob("*/attempt-1.log")).read_text())
                    self.assertFalse(list(root.rglob("timeout-expired-*.log")))
                finally:
                    pid = root / "writer.pid"
                    if pid.exists() and pid.stat().st_size:
                        try:
                            os.kill(int(pid.read_text()), signal.SIGTERM)
                        except ProcessLookupError:
                            pass

    def test_early_supervisor_eof_cannot_extend_cleanup(self):
        script = """
source "$1"
flagcx_ci_now() { echo 10.25; }
for deadline in 14.25 10.00; do
  for line in "" "invalid 99"; do
    exec {sample_fd}< <(if [[ -n "$line" ]]; then echo "$line"; fi)
    cleanup_started=
    if flagcx_ci_read_completion "$deadline" 0.4; then exit 1; fi
    echo "$cleanup_started"
    exec {sample_fd}<&-
  done
done
exec {sample_fd}<<<"stopping 10.12"
if flagcx_ci_read_completion 14.25 0.4; then exit 1; fi
echo "$cleanup_started"
"""
        result = subprocess.run(["bash", "-ec", script, "bash", TIMEOUT_SCRIPT.with_name("timeouts.sh")],
                                text=True, capture_output=True, timeout=3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(map(float, result.stdout.split())), [10.25, 10.25, 10, 10, 10.12])

    def test_failure_hook_reaps_term_ignoring_descendants(self):
        for action in ("cancel", "timeout", "exit"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                hook = root / "hook.sh"
                hook.write_text("""
( trap '' TERM; echo "$BASHPID" > worker; exec sleep 8 ) &
while [[ ! -s worker ]]; do sleep 0.01; done
case "$ACTION" in
  cancel) kill -TERM "$WRAPPER_PID" ;;
  exit) exit 0 ;;
esac
wait
""")
                env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT="1s",
                           FLAGCX_CI_TEST_MAX_ATTEMPTS="2" if action == "cancel" else "1",
                           FLAGCX_CI_TEST_KILL_AFTER="0.5s", FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off",
                           FLAGCX_CI_ATTEMPT_FAILURE_HOOK=str(hook), ACTION=action)
                result = subprocess.run(["bash", "-c", 'export WRAPPER_PID=$$; exec bash "$@"',
                                         "wrapper", TIMEOUT_SCRIPT, "bash", "-c", "exit 7"],
                                        env=env, cwd=tmp, capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 143 if action == "cancel" else 7, result.stderr)
                self.assertNotIn("retrying once", result.stderr)
                pid = int((root / "worker").read_text())
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    continue
                os.kill(pid, signal.SIGKILL)
                self.fail(f"diagnostic worker {pid} survived {action}")

    def test_failure_hook_cancellation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hook = root / "hook.sh"
            hook.write_text('kill -TERM "$WRAPPER_PID"\nsleep 2\ntouch finished\n')
            env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT="8s",
                       FLAGCX_CI_TEST_MAX_ATTEMPTS="2", FLAGCX_CI_TEST_KILL_AFTER="0.3s",
                       FLAGCX_CI_ATTEMPT_FAILURE_HOOK=str(hook))
            proc = subprocess.run(["bash", "-c", 'export WRAPPER_PID=$$; exec bash "$@"',
                                   "wrapper", str(TIMEOUT_SCRIPT), "bash", "-c", "exit 7"],
                                  env=env, cwd=tmp, capture_output=True, text=True, timeout=7)
            self.assertEqual(proc.returncode, 143, proc.stderr)
            self.assertFalse((root / "finished").exists())
            self.assertNotIn("retrying once", proc.stderr)

    def test_failure_hook_stops_retry_on_lost_rdma(self):
        with tempfile.TemporaryDirectory() as tmp:
            hook = Path(tmp) / "hook.sh"
            hook.write_text('echo "attempt=$2 status=$3"\nexit 86\n')
            env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_MAX_ATTEMPTS="2",
                       FLAGCX_CI_ATTEMPT_FAILURE_HOOK=str(hook))
            proc = subprocess.run(["bash", str(TIMEOUT_SCRIPT), "bash", "-c", "exit 7"],
                                  env=env, capture_output=True, text=True, timeout=7)
            self.assertEqual(proc.returncode, 7, proc.stderr)
            self.assertIn("attempt=1 status=7", proc.stdout)
            self.assertIn("RDMA devices disappeared", proc.stderr)
            self.assertNotIn("retrying once", proc.stderr)

    def test_normal_completion_drains_large_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT="10s",
                       FLAGCX_CI_TEST_KILL_AFTER="0.01s")
            result = subprocess.run(
                ["bash", str(TIMEOUT_SCRIPT), "python3", "-c", 'print("x" * 1048576)'],
                env=env, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(next(Path(tmp).glob("*/attempt-1.log")).read_bytes(), b"x" * 1048576 + b"\n")

    def test_cancellation_stops_workload_without_retrying(self):
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / "started"
            env = dict(os.environ, FLAGCX_CI_LOG_DIR=temporary,
                       FLAGCX_CI_TEST_TIMEOUT="30s", FLAGCX_CI_TEST_KILL_AFTER="1s",
                       MARKER=str(marker))
            process = subprocess.Popen(
                ["bash", str(TIMEOUT_SCRIPT), "bash", "-c",
                 'touch "$MARKER"; sleep 30'],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            try:
                deadline = time.monotonic() + 5
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(marker.exists(), "test workload did not start")
                process.terminate()
                stdout, stderr = process.communicate(timeout=8)
                self.assertEqual(process.returncode, 143, stdout + stderr)
                self.assertNotIn("retrying once", stderr)
                self.assertEqual(len(list(Path(temporary).glob("*/attempt-*.log"))), 1)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)


class CiWorkflowWiringTest(unittest.TestCase):
    def test_mpi_limits_preserve_overrides_and_aggregate_budgets(self):
        limits = {"FLAGCX_CI_MPI_TIMEOUT", "FLAGCX_CI_SUITE_TEST_BUDGET",
                  "FLAGCX_CI_RUNNER_STAGE_BUDGET", "FLAGCX_CI_PERF_TIMEOUT",
                  "FLAGCX_CI_PERF_MODE_BUDGET", "FLAGCX_CI_TORCH_MODE_TIMEOUT",
                  "FLAGCX_CI_TORCH_COVERAGE_TIMEOUT"}
        for coverage, override, expected in (("0", None, "8m"), ("1", None, "15m"),
                                              ("0", "2m", "2m"), ("1", "12m", "12m")):
            with self.subTest(coverage=coverage, override=override):
                env = {key: value for key, value in os.environ.items()
                       if key not in limits}
                env["FLAGCX_CI_COVERAGE"] = coverage
                if override is not None:
                    env["FLAGCX_CI_MPI_TIMEOUT"] = override
                result = subprocess.run(
                    ["bash", "-eu", "-c", '''source "$1"
flagcx_ci_now() { echo 1000; }
export FLAGCX_CI_WORKLOAD_DEADLINE=2000 FLAGCX_CI_TEST_DEADLINE=1030 FLAGCX_CI_MODE_DEADLINE=1060
printf '%s\\n' "$FLAGCX_CI_MPI_TIMEOUT" "$FLAGCX_CI_SUITE_TEST_BUDGET" \
  "$FLAGCX_CI_RUNNER_STAGE_BUDGET" "$FLAGCX_CI_PERF_TIMEOUT" \
  "$FLAGCX_CI_PERF_MODE_BUDGET" "$FLAGCX_CI_TORCH_MODE_TIMEOUT" \
  "$FLAGCX_CI_TORCH_COVERAGE_TIMEOUT"
flagcx_ci_start_budget FLAGCX_CI_TEST_DEADLINE "$FLAGCX_CI_SUITE_TEST_BUDGET"
flagcx_ci_limit_timeout "$FLAGCX_CI_MPI_TIMEOUT" details
''', "bash", str(TIMEOUT_SCRIPT.parent / "timeouts.sh")],
                    env=env, capture_output=True, text=True, check=True,
                )
                self.assertEqual(result.stdout.splitlines(), [
                    expected, "30m" if coverage == "1" else "20m",
                    "900" if coverage == "1" else "600",
                    "15m", "25m", "20m", "20m", "30.000000s suite"])

        workflows = REPO_ROOT / ".github/workflows"
        unit = yaml.safe_load((workflows / "unit_tests_common.yml").read_text())
        for job in ("unit_test", "unit_test_enflame", "kunlunxin_unit_test"):
            settings = unit["jobs"][job]
            environment = settings.get("env") or next(
                step["env"] for step in settings["steps"] if step.get("id") == "workload")
            self.assertEqual(environment["FLAGCX_CI_MPI_TIMEOUT"],
                             "${{ inputs.cpp_coverage && '15m' || '8m' }}")
            expected_timeout = (
                "${{ inputs.cpp_coverage && 65 || (inputs.platform == 'cuda' && "
                "matrix.suite == 'device_api_traits' && 170) || 50 }}"
                if job == "unit_test" else "${{ inputs.cpp_coverage && 65 || 50 }}"
            )
            self.assertEqual(settings["timeout-minutes"], expected_timeout)
        torch = yaml.safe_load((workflows / "torch-api-test.yml").read_text())
        self.assertEqual(torch["env"]["FLAGCX_CI_MPI_TIMEOUT"], "8m")
        for name, job in torch["jobs"].items():
            if name.startswith("torch-api-test-"):
                self.assertEqual(job["timeout-minutes"], 65)
        perf = yaml.safe_load((workflows / "test.yml").read_text())
        self.assertEqual(perf["env"]["FLAGCX_CI_MPI_TIMEOUT"], "15m")
        for name, job in perf["jobs"].items():
            if name.startswith("perf-test-experimental-"):
                self.assertEqual(job["timeout-minutes"], 65)
            elif name.startswith("perf-test-"):
                self.assertEqual(job["timeout-minutes"], 140 if name.endswith(("kunlunxin", "enflame")) else 190)
                self.assertIn("coverage", job["outputs"])

    def test_single_gate_calls_all_platform_workflows(self):
        workflow = (REPO_ROOT / ".github/workflows/unit-test.yml").read_text()
        self.assertIn("name: FlagCX CI", workflow)
        self.assertIn("  ci_complete:\n    name: ci-complete", workflow)
        self.assertIn(
            "needs: [prepare, unit_tests, performance_tests, torch_api_tests, iluvatar_proxy, format-check]",
            workflow,
        )
        for reusable in (
            "unit_tests_common.yml",
            "test.yml",
            "torch-api-test.yml",
            "iluvatar-proxy.yml",
            "format-check.yml",
        ):
            self.assertIn(reusable, workflow)

    def test_platform_specific_jobs_are_conditioned_on_matrix_selection(self):
        for path in (
            REPO_ROOT / ".github/workflows/test.yml",
            REPO_ROOT / ".github/workflows/torch-api-test.yml",
        ):
            source = path.read_text()
            self.assertIn("workflow_call:", source)
            for platform in ("cuda", "hygon", "metax", "ppu", "kunlunxin", "iluvatar"):
                self.assertIn(f"contains(fromJSON(inputs.platforms), '{platform}')", source)
            self.assertIn("if: always()", source)
            self.assertIn("check_perf_results.py gate" if path.name == "test.yml" else "check_platform_workflow.sh", source)

    def test_kunlunxin_performance_job_uses_platform_config_and_gate(self):
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github/workflows/test.yml").read_text()
        )
        jobs = workflow["jobs"]
        job = jobs["perf-test-kunlunxin"]
        self.assertEqual(
            job["if"], "contains(fromJSON(inputs.platforms), 'kunlunxin')"
        )
        self.assertIn(
            "outputs.kunlunxin_runs_on",
            job["runs-on"],
        )
        steps = {step.get("name"): step for step in job["steps"]}
        run_step = steps["Run perf-test (kunlunxin) in job container"]
        self.assertEqual(
            job["container"]["image"],
            "${{ needs.load-hardware-container-configs.outputs.kunlunxin_ci_image }}",
        )
        self.assertIn("kunlunxin perf", run_step["run"])
        self.assertIn("perf-test-kunlunxin", jobs["perf_complete"]["needs"])
        self.assertIn(
            "Validate selected performance jobs",
            [step.get("name") for step in jobs["perf_complete"]["steps"]],
        )

    def test_torch_ci_images_and_vendor_release_catalog(self):
        jobs = yaml.safe_load((REPO_ROOT / ".github/workflows/torch-api-test.yml").read_text())["jobs"]
        expected = {
            "cuda": ["2.13.0", "2.13.0"],
            "ascend": ["2.10.0", "2.13.0"],
            "hygon": ["2.10.0", "2.13.0"],
            "iluvatar": ["2.10.0", "2.13.0"],
            "kunlunxin": ["2.9.0"],
            "metax": ["2.10.0", "2.13.0"],
            "mthreads": ["2.9.1", "2.13.0.post1"],
            "ppu": ["2.10.0", "2.13.0"],
        }
        hardware = {job.removeprefix("torch-api-test-") for job in jobs if job.startswith("torch-api-test-")}
        self.assertEqual(hardware, set(expected))
        for platform, versions in expected.items():
            job_id = f"torch-api-test-{platform}"
            job = jobs[job_id]
            steps = {step["name"]: step for step in job["steps"]}
            logs = steps["Upload test attempt logs"]
            self.assertEqual(logs["if"], "always()")
            self.assertEqual(logs["with"]["name"],
                             "attempts-${{ github.job }}-${{ github.run_attempt }}")
            if platform != "kunlunxin":
                self.assertIn(f"flagcx-{platform}-torch_api-", job["env"]["FLAGCX_CI_CONTAINER_NAME"])
                self.assertIn("github.run_attempt", job["env"]["FLAGCX_CI_CONTAINER_NAME"])
                self.assertEqual(steps["Cleanup Torch container"]["if"], "always()")
                self.assertIn('docker rm --force "$FLAGCX_CI_CONTAINER_NAME"',
                              steps["Cleanup Torch container"]["run"])
                image = next(step["env"]["FLAGCX_CI_IMAGE"] for step in job["steps"]
                             if "FLAGCX_CI_IMAGE" in step.get("env", {}))
            else:
                image = job["container"]["image"]
            self.assertEqual(image, f"${{{{ needs.load-hardware-container-configs.outputs.{platform}_ci_image }}}}")
            self.assertNotIn("strategy", job)
            self.assertNotIn("FLAGCX_EXPECT_TORCH", job.get("env", {}))
            loader = ["ruby", ".github/scripts/ci/load_platform_config.rb", platform]
            env = {**os.environ, "GITHUB_OUTPUT": ""}
            default = json.loads(subprocess.check_output(loader, cwd=REPO_ROOT, env=env))
            self.assertNotIn("torch_matrix", default)
            config = json.loads(subprocess.check_output([*loader, "--torch-matrix"],
                                                        cwd=REPO_ROOT, env=env))
            rows = json.loads(config["torch_matrix"])["include"]
            for row in rows:
                prefix = f"harbor.baai.ac.cn/flagos-runtime/flagos-runtime-{row['runtime']}:2.3.0@sha256:"
                self.assertTrue(row["image"].startswith(prefix), row["image"])
                self.assertRegex(row["image"].removeprefix(prefix), r"^[0-9a-f]{64}$")
            if platform == "cuda":
                self.assertEqual([(row["runtime"], row["torch"]) for row in rows],
                                 [("nvidia-cuda13.0.3", "2.13.0+cu130"),
                                  ("nvidia-cuda13.3", "2.13.0+cu130")])
            self.assertEqual([row["torch"].split("+")[0] for row in rows], versions)
            self.assertTrue(all("+" in row["torch"] and row["runtime"] for row in rows))
            self.assertIn(job_id, jobs["torch_api_complete"]["needs"])

    def test_kunlunxin_torch_api_job_uses_platform_config_and_hardware_runner(self):
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github/workflows/torch-api-test.yml").read_text()
        )
        jobs = workflow["jobs"]
        job = jobs["torch-api-test-kunlunxin"]
        self.assertEqual(
            job["if"], "contains(fromJSON(inputs.platforms), 'kunlunxin')"
        )
        self.assertIn(
            "outputs.kunlunxin_runs_on",
            job["runs-on"],
        )
        steps = {step.get("name"): step for step in job["steps"]}
        run_step = steps["Run torch-api-test (kunlunxin) in job container"]
        self.assertEqual(
            job["container"]["image"],
            "${{ needs.load-hardware-container-configs.outputs.kunlunxin_ci_image }}",
        )
        self.assertEqual(jobs["load-hardware-container-configs"]["outputs"]["kunlunxin_container_options"],
                         "${{ steps.kunlunxin.outputs.mounted_container_options }}")
        self.assertIn("kunlunxin torch-api", run_step["run"])
        self.assertIn("torch-api-test-kunlunxin", jobs["torch_api_complete"]["needs"])
        self.assertIn(
            "Validate selected KunlunXin Torch API job",
            [step.get("name") for step in jobs["torch_api_complete"]["steps"]],
        )

        handler = (
            REPO_ROOT / ".github/scripts/ci/run_kunlunxin_workload.sh"
        ).read_text()
        self.assertIn("FLAGCX_ADAPTOR=klx", handler)
        self.assertNotIn("export XTDK_HOME=", handler)
        self.assertIn("torch.cuda.device_count() >= 4", handler)
        self.assertIn("test/script/torch_api_test.sh", handler)

    def test_torch_coverage_upload_is_optional_and_uses_flagcicd_contract(self):
        workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/torch-api-test.yml").read_text())
        caller = yaml.safe_load((REPO_ROOT / ".github/workflows/unit-test.yml").read_text())
        token = caller["jobs"]["torch_api_tests"]["secrets"]["FLAGCICD_API_TOKEN"]
        self.assertIn("needs.prepare.outputs.repository == github.repository", token)
        for platform in ("cuda", "hygon", "metax", "ppu", "iluvatar", "mthreads"):
            with self.subTest(platform=platform):
                job = workflow["jobs"][f"torch-api-test-{platform}"]
                steps = {step.get("name"): step for step in job["steps"]}
                report = f"coverage-{platform}-gpu-torch.json"
                upload = steps["Upload coverage report to FlagCICD"]
                self.assertTrue(upload["continue-on-error"])
                self.assertEqual(upload["with"]["file_type"], "coverage")
                artifact_name = report.removesuffix(".json")
                self.assertEqual(job["env"]["COVERAGE_REPORT"], report)
                self.assertEqual(job["env"]["COVERAGE_ARTIFACT"], artifact_name)
                self.assertEqual(upload["with"]["job_name"], "${{ env.COVERAGE_ARTIFACT }}")
                archive = steps["Archive Python coverage report"]["with"]
                self.assertEqual(archive["name"], upload["with"]["job_name"])
                self.assertEqual(upload["with"]["report_path"], "${{ env.COVERAGE_REPORT }}")
                self.assertEqual(upload["with"]["fail_on_error"], "false")
                self.assertIn("FLAGCICD_TOKEN_SET == 'true'", upload["if"])
                self.assertIn("hashFiles(env.COVERAGE_REPORT)", upload["if"])
                self.assertIn("github.event.issue.number", upload["with"]["pr_id"])
                self.assertNotIn("container", job)
                self.assertIn("Collect Python coverage report", steps)
                self.assertIn('cp "$FLAGCX_CI_LOG_DIR/$COVERAGE_REPORT" "$COVERAGE_REPORT"',
                              steps["Collect Python coverage report"]["run"])
                self.assertEqual(archive["path"], upload["with"]["report_path"])
                display = "musa" if platform == "mthreads" else platform
                workload = steps[f"Run torch-api-test ({display}) in configured container"]
                self.assertEqual(workload["env"]["FLAGCX_CI_TORCH_COVERAGE"], "1")
                runner = (REPO_ROOT / f".github/scripts/ci/run_{platform}_workload.sh").read_text()
                self.assertIn('bash "$project_root/.github/scripts/ci/run_torch_coverage.sh"', runner)

        container_runner = (REPO_ROOT / ".github/scripts/ci/run_hardware_container.sh").read_text()
        self.assertIn('coverage-${platform}-gpu-torch.json', container_runner)
        runner = (REPO_ROOT / ".github/scripts/ci/run_torch_coverage.sh").read_text()
        self.assertIn('-m coverage run -m unittest "${tests[@]}"', runner)

    def test_ordinary_comments_cannot_cancel_pr_ci(self):
        workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/unit-test.yml").read_text())
        self.assertIn("github.event_name == 'issue_comment' && github.run_id", workflow["concurrency"]["group"])
        self.assertIn("startsWith(github.event.comment.body, '/test')", workflow["jobs"]["prepare"]["if"])


class CiCompletionGateTest(unittest.TestCase):
    def check(self, *results, **extra):
        return subprocess.run(
            ["bash", str(GATE_SCRIPT), *results],
            env={**os.environ, **extra},
            capture_output=True,
            text=True,
        )

    def test_selected_proxy_diagnostics_must_succeed(self):
        for regular, result in (("true", "success"), ("false", "skipped")):
            for proxy in ("success", "failure", "cancelled", "skipped", ""):
                with self.subTest(regular=regular, proxy=proxy):
                    gate = self.check("true", regular, "success", result, result, result,
                                      "success", ILUVATAR_PROXY_REQUIRED="true",
                                      ILUVATAR_PROXY_RESULT=proxy)
                    self.assertEqual(gate.returncode, 0 if proxy == "success" else 1)

    def test_success_and_no_platform_matrix(self):
        self.assertEqual(
            self.check("true", "true", "success", "success", "success", "success", "success").returncode,
            0,
        )
        self.assertEqual(
            self.check("true", "false", "success", "skipped", "success", "skipped", "success").returncode,
            0,
        )
        self.assertEqual(
            self.check("false", "false", "success", "skipped", "skipped", "skipped", "skipped").returncode,
            0,
        )

    def test_selected_unit_skip_or_any_failure_cannot_pass_gate(self):
        for result in (
            ("true", "true", "success", "skipped", "success", "success", "success"),
            ("true", "true", "success", "success", "failure", "success", "success"),
            ("true", "true", "success", "success", "success", "cancelled", "success"),
            ("true", "true", "success", "success", "success", "success", "failure"),
            ("true", "true", "failure", "skipped", "skipped", "skipped", "success"),
        ):
            with self.subTest(results=result):
                self.assertNotEqual(self.check(*result).returncode, 0)

    def test_reduced_levels_allow_intentional_job_skips_but_keep_failures_visible(self):
        for level, unit in (("L0", "skipped"), ("L1", "success")):
            result = self.check(
                "true", "true", "success", unit, "skipped", "skipped", "success", level
            )
            self.assertEqual(result.returncode, 0, result.stderr)
        failed = self.check(
            "true", "true", "success", "skipped", "skipped", "skipped", "success", "L1"
        )
        self.assertNotEqual(failed.returncode, 0)
        cancelled = self.check(
            "true", "true", "success", "success", "cancelled", "skipped", "success", "L1"
        )
        self.assertNotEqual(cancelled.returncode, 0)


class PlatformWorkflowCompletionTest(unittest.TestCase):
    def check(self, platforms, config, cuda_base, cuda, hygon, metax, ppu, ascend="skipped"):
        return subprocess.run(
            [
                "bash",
                str(REPO_ROOT / ".github/scripts/ci/check_platform_workflow.sh"),
                platforms,
                config,
                cuda_base,
                cuda,
                hygon,
                metax,
                ppu,
                ascend,
            ],
            capture_output=True,
            text=True,
        )

    def test_iluvatar_requires_config_and_workload_success(self):
        for config in ("success", "failure", "cancelled", "skipped"):
            for result in (None, "", "success", "failure", "cancelled", "skipped"):
                with self.subTest(config=config, result=result):
                    env = os.environ.copy()
                    env.pop("ILUVATAR_RESULT", None)
                    if result is not None:
                        env["ILUVATAR_RESULT"] = result
                    checked = subprocess.run(
                        ["bash", str(REPO_ROOT / ".github/scripts/ci/check_platform_workflow.sh"), '["iluvatar"]', config]
                        + ["skipped"] * 6,
                        env=env, text=True, capture_output=True)
                    self.assertEqual(checked.returncode == 0,
                                     config == "success" and result == "success",
                                     checked.stdout + checked.stderr)

    def test_unselected_iluvatar_does_not_change_existing_gate(self):
        env = os.environ.copy()
        env["ILUVATAR_RESULT"] = "failure"
        checked = subprocess.run(
            ["bash", str(REPO_ROOT / ".github/scripts/ci/check_platform_workflow.sh"), '["cuda"]', "success", "success",
             "success", "skipped", "skipped", "skipped", "skipped"],
            env=env, text=True, capture_output=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_hygon_experimental_perf_is_required(self):
        script = str(REPO_ROOT / ".github/scripts/ci/check_platform_workflow.sh")
        args = ["bash", script, '["hygon"]', "success", "skipped",
                "skipped", "success", "failure", "skipped", "skipped",
                "skipped"]
        failed = subprocess.run(args, capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Hygon experimental workload", failed.stderr)
        args[7] = "success"
        passed = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(passed.returncode, 0, passed.stderr)

    def test_metax_experimental_perf_is_required(self):
        script = str(REPO_ROOT / ".github/scripts/ci/check_platform_workflow.sh")
        args = ["bash", script, '["metax"]', "success", "skipped",
                "skipped", "skipped", "skipped", "success", "skipped",
                "skipped", "skipped"]
        for result in (None, "", "success", "failure", "cancelled", "skipped"):
            with self.subTest(result=result):
                env = os.environ.copy()
                env.pop("METAX_EXPERIMENTAL_RESULT", None)
                if result is not None:
                    env["METAX_EXPERIMENTAL_RESULT"] = result
                checked = subprocess.run(args, env=env, capture_output=True, text=True)
                self.assertEqual(checked.returncode == 0, result == "success")
                if result != "success":
                    self.assertIn("MetaX experimental workload", checked.stderr)
        args[2] = '[]'
        env.pop("METAX_EXPERIMENTAL_RESULT", None)
        checked = subprocess.run(args, env=env, capture_output=True, text=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_metax_torch_does_not_require_experimental_perf(self):
        env = os.environ.copy()
        env.pop("METAX_EXPERIMENTAL_RESULT", None)
        args = ["bash", str(REPO_ROOT / ".github/scripts/ci/check_platform_workflow.sh"),
                '["metax"]', "success", "skipped", "skipped", "skipped",
                "success", "skipped", "skipped"]
        checked = subprocess.run(args, env=env, capture_output=True, text=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_ppu_experimental_perf_is_required(self):
        script = str(REPO_ROOT / ".github/scripts/ci/check_platform_workflow.sh")
        args = ["bash", script, '["ppu"]', "success", "skipped",
                "skipped", "skipped", "skipped", "skipped", "success",
                "failure", "skipped"]
        failed = subprocess.run(args, capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("PPU experimental workload", failed.stderr)
        args[10] = "success"
        passed = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(passed.returncode, 0, passed.stderr)

    def test_selected_platform_jobs_must_succeed(self):
        self.assertEqual(
            self.check('["cuda"]', "success", "success", "success", "skipped", "skipped", "skipped").returncode,
            0,
        )
        self.assertEqual(
            self.check('["hygon","ppu"]', "success", "skipped", "skipped", "success", "skipped", "success").returncode,
            0,
        )
        self.assertEqual(
            self.check('["ascend"]', "success", "skipped", "skipped", "skipped", "skipped", "skipped", "success").returncode,
            0,
        )
        for result in (
            ("[\"cuda\"]", "skipped", "success", "skipped", "skipped", "skipped", "skipped"),
            ("[\"hygon\"]", "skipped", "skipped", "skipped", "failure", "skipped", "skipped"),
            ("[\"ppu\"]", "success", "skipped", "skipped", "skipped", "skipped", "cancelled"),
            ("[\"ascend\"]", "success", "skipped", "skipped", "skipped", "skipped", "skipped", "failure"),
        ):
            with self.subTest(result=result):
                self.assertNotEqual(self.check(*result).returncode, 0)

    def test_empty_selection_and_invalid_json(self):
        self.assertEqual(
            self.check("[]", "skipped", "skipped", "skipped", "skipped", "skipped", "skipped").returncode,
            0,
        )
        self.assertNotEqual(
            self.check("invalid", "skipped", "skipped", "skipped", "skipped", "skipped", "skipped").returncode,
            0,
        )

    def test_cuda_and_metax_require_successful_platform_configuration(self):
        for platform in ("cuda", "metax"):
            with self.subTest(platform=platform):
                result = self.check(json.dumps([platform]), "failure", "success",
                                    "success", "success", "success", "success")
                self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
