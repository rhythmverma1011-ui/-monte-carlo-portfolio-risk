"""Smoke tests for the Streamlit app (need internet for Yahoo Finance)."""
import pytest
from streamlit.testing.v1 import AppTest

from mcrisk.universe import CATEGORIES


def _start():
    return AppTest.from_file("app.py", default_timeout=240).run()


def _md(at):
    return " ".join(md.value for md in at.markdown)


def test_each_ticker_in_one_category_only():
    all_t = [t for c in CATEGORIES.values() for t in c]
    assert len(all_t) == len(set(all_t))


def test_asks_for_stocks_first():
    at = _start()
    assert not at.exception
    assert any("Tap a few stocks" in i.value for i in at.info)


@pytest.mark.network
@pytest.mark.parametrize("model", ["replay", "gbm", "compare"])
def test_full_flow_each_model(model):
    # Streamlit's AppTest can't change a segmented control after render, so set the model up front.
    at = AppTest.from_file("app.py", default_timeout=240)
    at.session_state["model"] = model
    at.session_state["pick_Technology"] = ["AAPL", "MSFT"]          # several in one category
    at.session_state["pick_Bonds & Gold (defensive)"] = ["TLT"]    # plus another category
    at.run()
    assert not at.exception, at.exception
    assert {"amt_AAPL", "amt_MSFT", "amt_TLT"} <= {n.key for n in at.number_input}

    at.number_input(key="amt_AAPL").set_value(30_000).run()
    assert "$50,000" in _md(at)                                     # 30k + 10k + 10k

    at.button(key="run_sim").click().run()
    assert not at.exception, at.exception
    text = _md(at)
    for phrase in ["Great year", "Typical year", "Bad year", "Really bad year", "Value at Risk", "Expected Shortfall"]:
        assert phrase in text
    if model == "compare":
        assert any("GBM" in df.value.columns for df in at.dataframe)


@pytest.mark.network
def test_bad_ticker_shows_friendly_error():
    at = AppTest.from_file("app.py", default_timeout=240)
    at.session_state["custom"] = "NOTAREALTICKERXYZ"
    at.run()
    assert not at.exception, at.exception
    assert any("Couldn't get price data" in e.value for e in at.error)
