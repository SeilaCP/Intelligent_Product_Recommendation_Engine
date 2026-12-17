from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_simple_search_does_not_require_a_listener() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not app.exception
    assert app.radio[0].value == "Simple search"
    assert not app.selectbox
    assert not app.slider

    app.text_input[0].set_value("Creep")
    app.run(timeout=30)

    assert not app.exception
    assert any(element.value == "Similar tracks" for element in app.subheader)
    assert len(app.dataframe) == 2
    assert "distance" in app.dataframe[1].value.columns

    app.radio[0].set_value("Hybrid (search + Last.fm listener)")
    app.run(timeout=30)

    assert not app.exception
    assert app.selectbox[0].label == "Last.fm listener"
    assert "Choose the correct track and artist" in [
        widget.label for widget in app.selectbox
    ]
    assert [widget.label for widget in app.slider] == ["Content-based influence"]
    assert any(element.value == "Hybrid recommendations" for element in app.subheader)
    assert len(app.dataframe) == 2
    assert any("no unseen Last.fm suggestions" in item.value for item in app.info)
    assert "—" in app.dataframe[1].value["collaborative_rank"].tolist()

    app.slider[0].set_value(0.8)
    app.run(timeout=30)

    assert not app.exception
    assert any(
        "80% content-based" in element.value
        for element in app.caption
    )
