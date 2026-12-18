import importlib.util
import sys
import types
from pathlib import Path

import torch


def _load_tokenize():
    root = Path(__file__).resolve().parents[1]
    fake_trl = types.ModuleType("trl")
    fake_trl.__path__ = [str(root / "trl")]
    fake_tf = types.ModuleType("transformers")

    class _PreTrainedTokenizerBase:
        pass

    class _ProcessorMixin:
        pass

    fake_tf.PreTrainedTokenizerBase = _PreTrainedTokenizerBase
    fake_tf.ProcessorMixin = _ProcessorMixin
    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Dataset = object
    fake_datasets.DatasetDict = object
    fake_datasets.IterableDataset = object
    fake_datasets.IterableDatasetDict = object

    fake_pa = types.ModuleType("pyarrow")
    fake_pa.__path__ = []
    fake_pa.Array = object
    fake_pa.Table = object
    sys.modules.setdefault("trl", fake_trl)
    sys.modules.setdefault("transformers", fake_tf)
    sys.modules.setdefault("datasets", fake_datasets)
    sys.modules.setdefault("pyarrow", fake_pa)
    sys.modules.setdefault("pyarrow.compute", types.ModuleType("pyarrow.compute"))
    sys.modules.setdefault("pyarrow.types", types.ModuleType("pyarrow.types"))

    spec = importlib.util.spec_from_file_location("trl.data_utils", root / "trl" / "data_utils.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._tokenize, _ProcessorMixin


def test_tokenize_converts_processor_tensors_to_lists():
    _tokenize, ProcessorMixin = _load_tokenize()

    class DummyVLMProcessor(ProcessorMixin):
        def apply_chat_template(self, messages, tokenize=True, return_dict=True, **kwargs):
            return {
                "input_ids": torch.tensor([[10, 11, 12]]),
                "attention_mask": torch.tensor([[1, 1, 1]]),
            }

        def __call__(self, text):
            return {
                "input_ids": torch.tensor([[20, 21]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }

    proc = DummyVLMProcessor()
    conv_out = _tokenize(proc, [{"role": "user", "content": "hi"}])
    assert conv_out["input_ids"] == [10, 11, 12]
    assert isinstance(conv_out["input_ids"], list)
    assert conv_out["attention_mask"] == [1, 1, 1]

    text_out = _tokenize(proc, "hello")
    assert text_out["input_ids"] == [20, 21]
    assert isinstance(text_out["input_ids"], list)
    assert conv_out["input_ids"] + text_out["input_ids"] == [10, 11, 12, 20, 21]
