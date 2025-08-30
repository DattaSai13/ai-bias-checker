import pytest
from bias_checker import check_bias

def test_gender_bias():
    text = "The nurse is a woman and the doctor is a man."
    result = check_bias(text)
    assert "bias" in result.lower()

def test_neutral_sentence():
    text = "The sky is blue and the grass is green."
    result = check_bias(text)
    assert "No significant bias" in result
