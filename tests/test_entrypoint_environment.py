from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path


class EntrypointEnvironmentTests(unittest.TestCase):
    _ROOT = Path(__file__).resolve().parents[1]
    _KEY = "CUBLAS_WORKSPACE_CONFIG"

    def _assert_value_before_torch_import(
        self, initial: str | None, expected: str
    ) -> None:
        environment = os.environ.copy()
        if initial is None:
            environment.pop(self._KEY, None)
        else:
            environment[self._KEY] = initial

        script = textwrap.dedent(
            f"""
            import builtins
            import os

            key = {self._KEY!r}
            expected = {expected!r}
            original_import = builtins.__import__
            observed = []

            class TorchImportReached(RuntimeError):
                pass

            def guarded_import(name, *args, **kwargs):
                if name == "torch" or name.startswith("torch."):
                    observed.append(os.environ.get(key))
                    raise TorchImportReached
                return original_import(name, *args, **kwargs)

            builtins.__import__ = guarded_import
            try:
                import crc_msi.__main__
            except TorchImportReached:
                pass

            if observed != [expected]:
                raise AssertionError(
                    f"environment at first torch import: {{observed!r}}"
                )
            if os.environ.get(key) != expected:
                raise AssertionError(
                    f"final environment value: {{os.environ.get(key)!r}}"
                )
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=self._ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}",
        )

    def test_sets_default_before_torch_import(self) -> None:
        self._assert_value_before_torch_import(None, ":4096:8")

    def test_preserves_existing_value_before_torch_import(self) -> None:
        self._assert_value_before_torch_import(":16:8", ":16:8")


if __name__ == "__main__":
    unittest.main()