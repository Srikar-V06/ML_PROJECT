from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_navigation_and_scoring():
    script = Path(__file__).resolve().parents[2] / "frontend" / "app.py"
    app = AppTest.from_file(script, default_timeout=120).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].label == "Default probability"
    app.radio[0].set_value("Compare models").run()
    assert not app.exception and app.metric
    app.radio[0].set_value("Explore analyses").run()
    for option in app.selectbox[0].options:
        app.selectbox[0].set_value(option).run()
        assert not app.exception
