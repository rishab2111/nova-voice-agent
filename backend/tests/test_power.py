import sys

from app.power import disable_background_throttling


def test_opts_out_on_windows_and_is_a_no_op_elsewhere():
    assert disable_background_throttling() is (sys.platform == "win32")
