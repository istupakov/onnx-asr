import pytest

from onnx_asr.models.nemo import NemoConformerAED, NemoConformerCtc, NemoConformerRnnt, NemoConformerTdt


@pytest.mark.parametrize("model_type", [NemoConformerCtc, NemoConformerRnnt, NemoConformerTdt])
def test_nemo_punctuation(model_type: type[NemoConformerCtc | NemoConformerRnnt]) -> None:
    model = model_type.__new__(model_type)
    model.config = {}
    tokens = [" Да", " ,", " Б", " -", " это", " ", " …"]
    model._vocab = dict(enumerate([*tokens, ",", "-", "…"]))
    result = model._decode_tokens(range(len(tokens)), range(len(tokens)), [0.0] * len(tokens), None)
    assert result.text == "Да, Б- это …"
    assert result.tokens == tokens
    assert result.timestamps == [i * 0.08 for i in range(len(tokens))]
    assert result.logprobs == [0.0] * len(tokens)


def test_nemo_excludes_special_tokens() -> None:
    model = NemoConformerCtc.__new__(NemoConformerCtc)
    model._vocab = dict(enumerate(["<a:b>", "[!]", "##?", " .", "a,b"]))
    assert model._decode_text([" Да : ! ? . ,"]) == "Да : ! ? .,"


def test_canary_preserves_punctuation_spacing() -> None:
    model = NemoConformerAED.__new__(NemoConformerAED)
    model._vocab = {0: ","}
    assert model._decode_text([" Hello", " ", ","]) == "Hello ,"
