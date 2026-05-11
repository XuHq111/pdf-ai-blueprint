from unittest import mock
from PIL import Image

from src.recognize_text import recognize_text


@mock.patch("src.recognize_text._call_recognize_api")
def test_recognize_text_table(mock_api):
    mock_api.return_value = "C1\tC2\tC3\n收音机\t大屏\tGPS天线"
    img = Image.new("RGB", (500, 100))
    result = recognize_text(img)
    assert "\t" in result
    assert "C1" in result


@mock.patch("src.recognize_text._call_recognize_api")
def test_recognize_text_plain(mock_api):
    mock_api.return_value = "选装关系列表\n注：Y表示选择"
    img = Image.new("RGB", (300, 200))
    result = recognize_text(img)
    assert "\t" not in result
    assert "选装关系列表" in result


@mock.patch("src.recognize_text._call_recognize_api")
def test_recognize_text_empty(mock_api):
    mock_api.return_value = ""
    img = Image.new("RGB", (100, 100))
    result = recognize_text(img)
    assert result == ""
