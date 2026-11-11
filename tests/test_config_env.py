"""Environment overrides on the LLM settings.

Editing core/config.py on a server is a trap: the next `git pull` either
clobbers the edit or conflicts with it. That happened -- a pull restored
TinyLlama under a config tuned for Gemma, and the fallout (a 2048-token
window, a llama-2 chat template, prompts that no longer fitted) read as
three separate bugs.
"""
import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def config_with(**env):
    with patch.dict(os.environ, env, clear=False):
        import core.config
        return importlib.reload(core.config)


class EnvOverrideTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        config_with()   # leave the module holding the committed defaults

    def test_defaults_name_the_deployed_model(self):
        c = config_with()
        self.assertEqual(c.LLM_REPO_ID, "unsloth/gemma-4-31B-it-GGUF")
        self.assertEqual(c.LLM_GGUF_FILENAME, "gemma-4-31B-it-Q8_0.gguf")

    def test_the_model_can_be_swapped_without_editing_the_file(self):
        c = config_with(LLM_REPO_ID="other/repo-GGUF", LLM_GGUF_FILENAME="other.gguf")
        self.assertEqual(c.LLM_REPO_ID, "other/repo-GGUF")
        self.assertEqual(c.LLM_GGUF_FILENAME, "other.gguf")

    def test_context_size_is_an_int(self):
        self.assertEqual(config_with(LLM_CTX_SIZE="4096").LLM_CTX_SIZE, 4096)
        self.assertIsInstance(config_with().LLM_CTX_SIZE, int)

    def test_chat_format_defaults_to_the_files_own_template(self):
        """None means "use the template inside the GGUF", which is right for
        this model. An empty string must mean the same, not a format named ""."""
        self.assertIsNone(config_with().LLM_CHAT_FORMAT)
        self.assertIsNone(config_with(LLM_CHAT_FORMAT="").LLM_CHAT_FORMAT)
        self.assertEqual(config_with(LLM_CHAT_FORMAT="zephyr").LLM_CHAT_FORMAT, "zephyr")

    def test_the_clamp_can_be_turned_off_from_the_environment(self):
        self.assertTrue(config_with().LLM_CLAMP_CTX)
        for off in ("0", "false", "False"):
            self.assertFalse(config_with(LLM_CLAMP_CTX=off).LLM_CLAMP_CTX, off)
        self.assertTrue(config_with(LLM_CLAMP_CTX="1").LLM_CLAMP_CTX)


if __name__ == "__main__":
    unittest.main()
