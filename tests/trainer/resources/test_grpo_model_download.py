"""Regression tests for S3 model discovery in the GRPO notebook."""

import contextlib
import gzip
import io
import json
import os
import socket
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class GrpoFixtureTests(unittest.TestCase):
    model_config = {"model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36}

    def download(self, objects, prefix="", existing_config=None):
        objects = {
            key: (
                json.dumps(value).encode() if isinstance(value, (dict, list)) else value
            )
            for key, value in objects.items()
        }
        calls = []

        class FS:
            def __init__(self, **kwargs):
                pass

            def find(self, path):
                return [key for key in objects if key.startswith(path)]

            def cat(self, key):
                return objects[key]

            def get(self, key, dest):
                Path(dest).write_bytes(objects[key])

        notebook = json.loads(Path(__file__).with_name("grpo.ipynb").read_text())
        cells = [
            "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
        ]
        source = next(c for c in cells if "HAS_S3FS =" in c)
        fallback = next(
            c for c in cells if "from huggingface_hub import snapshot_download" in c
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = source.replace(
                'PVC_NOTEBOOK_PATH = "/opt/app-root/src/"',
                f"PVC_NOTEBOOK_PATH = {tmp!r}",
            )
            env = {
                "AWS_DEFAULT_ENDPOINT": "https://s3.example.invalid",
                "AWS_STORAGE_BUCKET": "bucket",
                "AWS_STORAGE_BUCKET_GRPO_DIR": prefix,
            }
            modules = {
                "s3fs": types.SimpleNamespace(S3FileSystem=FS),
                "huggingface_hub": types.SimpleNamespace(
                    snapshot_download=lambda **kwargs: calls.append(kwargs)
                ),
            }
            scope = {"os": os, "time": time}
            with patch.dict(os.environ, env), patch.dict(
                sys.modules, modules
            ), patch.object(socket, "setdefaulttimeout"), contextlib.redirect_stdout(
                io.StringIO()
            ):
                exec(compile(source, "grpo:s3", "exec"), scope)
                model_dir = Path(scope["MODEL_DIR"])
                if existing_config is not None:
                    (model_dir / "config.json").write_text(json.dumps(existing_config))
                exec(compile(fallback, "grpo:fallback", "exec"), scope)
                files = {
                    str(p.relative_to(model_dir)): p.read_bytes()
                    for p in model_dir.rglob("*")
                    if p.is_file()
                }
                return files, calls

    def test_custom_flat_and_nested_prefixes(self):
        for prefix, directory in (
            ("", "models/Qwen3-4B"),
            ("custom", "custom"),
            ("custom", "custom/arbitrary-model-name"),
            ("", ""),
        ):
            with self.subTest(prefix=prefix, directory=directory):
                root = "bucket/" + (directory + "/" if directory else "")
                objects = {
                    root + "config.json": self.model_config,
                    root + "weights/shard.safetensors": b"correct",
                    root
                    + "model.safetensors.index.json": {
                        "weight_map": {"weight": "weights/shard.safetensors"}
                    },
                    "bucket/other/config.json": {"model_type": "qwen2"},
                    "bucket/other/model.safetensors": b"wrong",
                    "bucket/custom-sibling/config.json": self.model_config,
                }
                # A root lookup would deliberately see two valid candidates.
                if not prefix:
                    objects.pop("bucket/custom-sibling/config.json")
                files, calls = self.download(objects, prefix)
                self.assertEqual(files["weights/shard.safetensors"], b"correct")
                self.assertFalse(any(key.startswith("other/") for key in files))
                self.assertEqual(calls, [])

    def test_explicit_model_prefix_with_nested_checkpoint(self):
        files, calls = self.download(
            {
                "bucket/model/config.json": self.model_config,
                "bucket/model/model.safetensors": b"main",
                "bucket/model/checkpoint-100/config.json": self.model_config,
                "bucket/model/checkpoint-100/model.safetensors": b"checkpoint",
            },
            "model",
        )
        self.assertEqual(files["model.safetensors"], b"main")
        self.assertEqual(json.loads(files["config.json"]), self.model_config)
        self.assertEqual(calls, [])

    def test_gzip_model_files(self):
        root = "bucket/custom/renamed-model/"
        objects = {
            root
            + "config.json.gz": gzip.compress(json.dumps(self.model_config).encode()),
            root
            + "model.safetensors.index.json.gz": gzip.compress(
                json.dumps(
                    {"weight_map": {"weight": "weights/shard.safetensors"}}
                ).encode()
            ),
            root + "weights/shard.safetensors.gz": gzip.compress(b"correct"),
        }
        files, calls = self.download(objects, "custom")
        self.assertEqual(files["weights/shard.safetensors"], b"correct")
        self.assertEqual(json.loads(files["config.json"]), self.model_config)
        self.assertEqual(calls, [])

    def test_duplicate_config_formats_are_one_model(self):
        config = json.dumps(self.model_config).encode()
        files, calls = self.download(
            {
                "bucket/custom/config.json": config,
                "bucket/custom/config.json.gz": gzip.compress(config),
                "bucket/custom/model.safetensors": b"correct",
            },
            "custom",
        )
        self.assertEqual(files["model.safetensors"], b"correct")
        self.assertEqual(calls, [])

    def test_unused_weight_indexes_do_not_block_model(self):
        for prefix in ("", "model"):
            for weight_name in ("model.safetensors", "pytorch_model.bin"):
                for compressed in (False, True):
                    with self.subTest(
                        prefix=prefix, weight=weight_name, compressed=compressed
                    ):
                        root = "bucket/" + (prefix + "/" if prefix else "")
                        objects = {
                            root + "config.json": self.model_config,
                            root
                            + weight_name
                            + (".gz" if compressed else ""): (
                                gzip.compress(b"weights") if compressed else b"weights"
                            ),
                            root + weight_name + ".index.json": b"invalid-json",
                        }
                        if weight_name == "model.safetensors":
                            objects[root + "pytorch_model.bin.index.json"] = b"invalid"
                        files, calls = self.download(objects, prefix)
                        self.assertEqual(files[weight_name], b"weights")
                        self.assertEqual(calls, [])

    def test_only_selected_shard_index_is_read(self):
        files, calls = self.download(
            {
                "bucket/config.json": self.model_config,
                "bucket/model.safetensors.index.json": {
                    "weight_map": {"weight": "weights/shard.safetensors"}
                },
                "bucket/weights/shard.safetensors": b"weights",
                "bucket/pytorch_model.bin.index.json": b"invalid-json",
            }
        )
        self.assertEqual(files["weights/shard.safetensors"], b"weights")
        self.assertEqual(calls, [])

    def test_nested_auxiliary_assets_are_preserved(self):
        for directory in ("models/Qwen3-4B", "custom", ""):
            with self.subTest(directory=directory):
                root = "bucket/" + (directory + "/" if directory else "")
                objects = {
                    root + "config.json": self.model_config,
                    root + "model.safetensors": b"weights",
                    root + "additional_chat_templates/tool_use.jinja": b"tool template",
                    root
                    + "additional_chat_templates/custom.jinja.gz": gzip.compress(
                        b"custom template"
                    ),
                    "bucket/unrelated/large.bin": b"unrelated",
                }
                if directory:
                    objects[root + "tokenizer/tokenizer.json"] = b"tokenizer asset"
                files, calls = self.download(objects, directory)
                self.assertEqual(
                    files["additional_chat_templates/tool_use.jinja"], b"tool template"
                )
                self.assertEqual(
                    files["additional_chat_templates/custom.jinja"], b"custom template"
                )
                if directory:
                    self.assertEqual(
                        files["tokenizer/tokenizer.json"], b"tokenizer asset"
                    )
                self.assertFalse(any(name.startswith("unrelated/") for name in files))
                self.assertEqual(calls, [])

    def test_malformed_unrelated_configs_do_not_block_model(self):
        configs = {
            "config.json": (b"invalid-json", b"\xff\xfeinvalid"),
            "config.json.gz": (
                b"notgzip",
                gzip.compress(b"{}")[:-4],
                bytes.fromhex("1f8b0800000000000003060000000000000000"),
            ),
        }
        for filename, payloads in configs.items():
            for payload in payloads:
                with self.subTest(filename=filename, payload=payload):
                    files, calls = self.download(
                        {
                            "bucket/aaa/" + filename: payload,
                            "bucket/models/Qwen3-4B/config.json": self.model_config,
                            "bucket/models/Qwen3-4B/model.safetensors": b"correct",
                        }
                    )
                    self.assertEqual(files["model.safetensors"], b"correct")
                    self.assertEqual(calls, [])

    def test_wrong_model_directory_does_not_override_metadata(self):
        for config in (
            {"model_type": "qwen2"},
            {"model_type": "qwen3", "hidden_size": 1024, "num_hidden_layers": 28},
            [],
            b"invalid-json",
        ):
            files, calls = self.download(
                {
                    "bucket/models/Qwen3-4B/config.json": config,
                    "bucket/models/Qwen3-4B/model.safetensors": b"wrong",
                }
            )
            self.assertEqual(files, {})
            self.assertEqual(calls[0]["repo_id"], "Qwen/Qwen3-4B")

    def test_ambiguous_models_require_explicit_prefix(self):
        objects = {
            f"bucket/{name}/config.json": self.model_config for name in ("one", "two")
        }
        with self.assertRaisesRegex(ValueError, "Multiple Qwen3-4B"):
            self.download(objects)
        self.assertEqual(self.download(objects, "one")[1], [])

    def test_model_paths_cannot_escape_destination(self):
        with self.assertRaisesRegex(ValueError, "Unsafe model object path"):
            self.download(
                {
                    "bucket/custom/config.json": self.model_config,
                    "bucket/custom/../outside.safetensors": b"wrong",
                }
            )

    def test_invalid_cached_model_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected a Qwen3-4B"):
            self.download({}, existing_config={"model_type": "qwen2"})


if __name__ == "__main__":
    unittest.main()
