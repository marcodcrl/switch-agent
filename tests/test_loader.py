"""Chat-template handling in llm/loader.py.

llama.cpp is not needed: the two functions under test are the ones that
decide whether the system turn -- persona plus the user's dietary group --
survives, and that decision is pure logic over the model's metadata.
"""
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# The module imports Llama at the top; it is never constructed here.
sys.modules.setdefault("llama_cpp", types.SimpleNamespace(Llama=object))


def _real_loader():
    """Load llm/loader.py from disk under its own name.

    tests/test_api.py replaces sys.modules["llm.loader"] with a stub that
    only carries LocalLLM, so a plain import resolves to that stub whenever
    it has run first -- which under discovery it has.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("_loader_under_test", ROOT / "llm" / "loader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_loader = _real_loader()
SYSTEMLESS_FORMATS = _loader.SYSTEMLESS_FORMATS
_supports_system = _loader._supports_system
fold_system_into_user = _loader.fold_system_into_user

GEMMA_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{{ '<start_of_turn>' + message['role'] + '\\n' + message['content'] + '<end_of_turn>\\n' }}"
    "{% endfor %}"
)
CHATML_TEMPLATE = (
    "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + "
    "message['content'] + '<|im_end|>'}}{% endfor %}"
    "{% if not loop.last %}{{ 'system' }}{% endif %}"
)


def model(template=None):
    return types.SimpleNamespace(metadata={"tokenizer.chat_template": template} if template else {})


class SupportsSystemTest(unittest.TestCase):
    def test_an_explicit_gemma_format_has_no_system_role(self):
        self.assertFalse(_supports_system(model(), "gemma"))
        self.assertFalse(_supports_system(model(), "Gemma"))

    def test_other_explicit_formats_do(self):
        for fmt in ("zephyr", "chatml", "llama-2"):
            self.assertTrue(_supports_system(model(), fmt), fmt)

    def test_gemmas_own_template_is_detected_as_systemless(self):
        """Gemma's template loops over roles and never names `system`."""
        self.assertFalse(_supports_system(model(GEMMA_TEMPLATE), None))

    def test_a_template_that_only_rejects_system_is_systemless(self):
        """Gemma names the system role solely to raise on it. Reading that as
        support would hand it a system turn and fail the render."""
        gemma4 = ("{% if messages[0]['role'] == 'system' %}"
                  "{{ raise_exception('System role not supported') }}{% endif %}"
                  "{% for message in messages %}<start_of_turn>{{ message['role'] }}")
        self.assertFalse(_supports_system(model(gemma4), None))

    def test_a_template_mentioning_system_is_trusted(self):
        self.assertTrue(_supports_system(model(CHATML_TEMPLATE), None))

    def test_unknown_metadata_assumes_a_system_role(self):
        """No template to inspect: assume the usual case rather than
        mangling a prompt that was fine."""
        self.assertTrue(_supports_system(model(), None))

    def test_the_systemless_set_is_lowercase(self):
        """_supports_system lowercases before lookup."""
        self.assertEqual(SYSTEMLESS_FORMATS, {f.lower() for f in SYSTEMLESS_FORMATS})


class TrainedContextTest(unittest.TestCase):
    """Detecting the model's real context window.

    Wrong in either direction is costly: too low and every request dies on a
    window that is not really that small, too high and the model degrades
    past its trained positions without saying so.
    """

    def setUp(self):
        self.trained = _loader._trained_ctx

    def model(self, metadata=None, n_ctx_train=None):
        m = types.SimpleNamespace(metadata=metadata or {})
        if n_ctx_train is not None:
            m._model = types.SimpleNamespace(n_ctx_train=lambda: n_ctx_train)
        return m

    def test_llama_cpps_own_value_wins(self):
        m = self.model({"general.architecture": "gemma3", "gemma3.context_length": 8192},
                       n_ctx_train=131072)
        self.assertEqual(self.trained(m), 131072)

    def test_falls_back_to_the_architectures_own_key(self):
        m = self.model({"general.architecture": "gemma3",
                        "gemma3.context_length": 131072,
                        "clip.vision.context_length": 2048})
        self.assertEqual(self.trained(m), 131072)

    def test_a_vision_towers_small_window_never_wins(self):
        """A multimodal GGUF carries a second, much smaller context_length.
        Taking the first match clamped the model to it."""
        m = self.model({"clip.vision.context_length": 2048, "gemma3.context_length": 131072})
        self.assertEqual(self.trained(m), 131072)

    def test_unparseable_values_are_skipped(self):
        m = self.model({"general.architecture": "x", "x.context_length": "not a number",
                        "y.context_length": 4096})
        self.assertEqual(self.trained(m), 4096)

    def test_nothing_to_go_on(self):
        self.assertIsNone(self.trained(self.model({})))

    def test_an_accessor_returning_zero_falls_through(self):
        """llama.cpp returns 0 from n_ctx_train() for architectures it does
        not know -- gemma4 among them -- so the metadata has to be read."""
        m = self.model({"general.architecture": "gemma4",
                        "gemma4.context_length": "262144"}, n_ctx_train=0)
        self.assertEqual(self.trained(m), 262144)

    def test_a_string_context_length_is_parsed(self):
        """GGUF metadata hands these back as strings."""
        m = self.model({"general.architecture": "gemma4", "gemma4.context_length": "262144"})
        self.assertEqual(self.trained(m), 262144)

    def test_a_broken_accessor_falls_through_to_metadata(self):
        m = types.SimpleNamespace(metadata={"a.context_length": 8192})
        m._model = types.SimpleNamespace(
            n_ctx_train=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        self.assertEqual(self.trained(m), 8192)


class FoldSystemTest(unittest.TestCase):
    def test_system_is_prepended_to_the_first_user_turn(self):
        out = fold_system_into_user([
            {"role": "system", "content": "PERSONA and GROUP"},
            {"role": "user", "content": "the question"},
        ])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["role"], "user")
        self.assertTrue(out[0]["content"].startswith("PERSONA and GROUP"))
        self.assertIn("the question", out[0]["content"])

    def test_history_is_preserved_in_order(self):
        out = fold_system_into_user([
            {"role": "system", "content": "S"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"},
        ])
        self.assertEqual([m["role"] for m in out], ["user", "assistant", "user"])
        self.assertIn("S", out[0]["content"])
        self.assertEqual(out[2]["content"], "second")   # only the first is merged

    def test_the_original_messages_are_not_mutated(self):
        messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "q"}]
        fold_system_into_user(messages)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["content"], "q")

    def test_no_system_message_is_a_no_op(self):
        messages = [{"role": "user", "content": "q"}]
        self.assertEqual(fold_system_into_user(messages), messages)

    def test_several_system_messages_are_joined(self):
        out = fold_system_into_user([
            {"role": "system", "content": "A"},
            {"role": "system", "content": "B"},
            {"role": "user", "content": "q"},
        ])
        self.assertEqual(len(out), 1)
        self.assertIn("A", out[0]["content"])
        self.assertIn("B", out[0]["content"])

    def test_a_system_only_conversation_becomes_a_user_turn(self):
        out = fold_system_into_user([{"role": "system", "content": "S"}])
        self.assertEqual(out, [{"role": "user", "content": "S"}])

    def test_the_group_block_survives_the_fold(self):
        """The point of the exercise: on Gemma the dietary group must still
        reach the model."""
        block = "Group: Low fruit and vegetable intake (cluster 2, probability 81%)"
        out = fold_system_into_user([
            {"role": "system", "content": f"You are an assistant.\n\n{block}"},
            {"role": "user", "content": "Context: ...\n\nQuestion: how do I eat better?"},
        ])
        self.assertIn(block, out[0]["content"])


if __name__ == "__main__":
    unittest.main()
