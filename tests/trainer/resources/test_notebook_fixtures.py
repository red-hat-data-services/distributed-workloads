"""Run with: python3 -m unittest discover -s tests/trainer/resources -p 'test_*.py'."""

import ast
import contextlib
import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

RESOURCES = Path(__file__).parent


def code_cells(name):
    notebook = json.loads((RESOURCES / name).read_text())
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


def tree(source):
    return ast.parse(
        "\n".join(
            "pass" if line.lstrip().startswith(("%", "!")) else line
            for line in source.splitlines()
        )
    )


def notebook_config(name, profile):
    cells = code_cells(name)
    scope = {"os": os, "json": json, "cache_root": "/cache", "triton_cache": "/tmp"}
    with patch.dict(os.environ, {"TRAINER_TEST_PROFILE": profile}):
        # Run the actual profile selection and validation without cluster imports.
        for cell in cells:
            for node in tree(cell).body:
                if (
                    isinstance(node, ast.Assign)
                    and any(
                        isinstance(t, ast.Name) and t.id == "test_profile"
                        for t in node.targets
                    )
                ) or (
                    isinstance(node, ast.If)
                    and isinstance(node.test, ast.Compare)
                    and any(isinstance(op, ast.NotIn) for op in node.test.ops)
                    and isinstance(node.test.left, ast.Name)
                    and node.test.left.id == "test_profile"
                ):
                    exec(
                        compile(ast.Module(body=[node], type_ignores=[]), name, "exec"),
                        scope,
                    )
        source = next(
            c for c in cells if "training_parameters = {" in c or "params = {" in c
        )
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, name, "exec"), scope)
        call = next(
            node
            for cell in cells
            for node in ast.walk(tree(cell))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "TrainingHubTrainer"
        )
        kwargs = {
            kw.arg: eval(compile(ast.Expression(kw.value), name, "eval"), scope)
            for kw in call.keywords
            if kw.arg in ("env", "resources_per_node")
        }
        return scope.get("training_parameters", scope.get("params")), kwargs


class NotebookProfileTests(unittest.TestCase):
    def test_sft_profiles(self):
        for name in ("sft.ipynb", "callback/sft_with_callbacks.ipynb"):
            for profile in ("", "default", "t4"):
                with self.subTest(notebook=name, profile=profile):
                    params, kwargs = notebook_config(name, profile)
                    t4 = profile == "t4"
                    self.assertEqual(params["max_seq_len"], 1024 if t4 else 8192)
                    self.assertEqual(
                        params["max_tokens_per_gpu"], 1024 if t4 else 10000
                    )
                    self.assertEqual(params.get("disable_flash_attn", False), t4)
                    self.assertEqual(
                        params.get("fsdp_options", {}).get("cpu_offload_params", False),
                        t4,
                    )
                    self.assertEqual(
                        kwargs["resources_per_node"]["memory"], "64Gi" if t4 else "32Gi"
                    )

    def test_lora_profiles(self):
        for name in ("lora.ipynb", "callback/lora_sft_with_callbacks.ipynb"):
            for profile in ("", "default", "t4"):
                with self.subTest(notebook=name, profile=profile):
                    params, kwargs = notebook_config(name, profile)
                    if profile == "t4":
                        self.assertFalse(params["bf16"])
                        self.assertTrue(params["fp16"])
                    else:
                        self.assertNotIn("bf16", params)
                        self.assertNotIn("fp16", params)
                    self.assertEqual(
                        kwargs["env"].get("UNSLOTH_COMPILE_DISABLE"),
                        "1" if name == "lora.ipynb" and profile == "t4" else None,
                    )

    def test_invalid_profiles_fail(self):
        for name in (
            "sft.ipynb",
            "callback/sft_with_callbacks.ipynb",
            "lora.ipynb",
            "callback/lora_sft_with_callbacks.ipynb",
            "rhai_speculator.ipynb",
        ):
            with self.subTest(notebook=name), self.assertRaisesRegex(
                ValueError, "TRAINER_TEST_PROFILE"
            ):
                notebook_config(name, "typo")

    def test_speculator_sequence_profiles(self):
        cell = next(
            c for c in code_cells("rhai_speculator.ipynb") if "# TRAIN_ONLY mode" in c
        )
        kwargs = next(
            n.value
            for n in ast.walk(tree(cell))
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "trainer_kwargs" for t in n.targets
            )
        )
        value = next(
            v for k, v in zip(kwargs.keys, kwargs.values) if k.value == "total_seq_len"
        )
        for profile, expected in (("default", 2048), ("t4", 512)):
            self.assertEqual(
                eval(
                    compile(ast.Expression(value), "speculator", "eval"),
                    {"test_profile": profile},
                ),
                expected,
            )


if __name__ == "__main__":
    unittest.main()
