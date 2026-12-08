from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = str(Path(__file__).resolve().parent.parent)
APP = str(Path(ROOT) / "streamlit_app.py")


def test_title_and_default_image_page():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.title[0].value == "Scene Counter"
    assert at.header[0].value == "Image"


def _page(name, root):
    import sys  # noqa: F811 - AppTest.from_function runs only this function's source
    sys.path.insert(0, root)
    import streamlit as st
    st.navigation = lambda pages: type('N', (), {'run': lambda self: None})()
    import streamlit_app as app
    getattr(app, name)()


@pytest.mark.parametrize("fn,header", [("page_image", "Image"), ("page_video", "Video"),
                                       ("page_webcam", "Webcam"), ("page_about", "About")])
def test_pages(fn, header):
    at = AppTest.from_function(_page, args=(fn, ROOT), default_timeout=120).run()
    assert not at.exception, at.exception
    assert header in at.header[0].value


def test_video_page_demo_clip_and_run():
    """Generate the demo clip, run tracking with the default zone, and check the result tabs render."""
    def app(root):
        import sys  # noqa: F811
        sys.path.insert(0, root)
        import streamlit as st
        st.navigation = lambda pages: type("N", (), {"run": lambda self: None})()
        import streamlit_app as a
        a.page_video()

    at = AppTest.from_function(app, args=(ROOT,), default_timeout=300).run()
    assert not at.exception, at.exception
    next(b for b in at.button if "demo clip" in b.label).click()
    at.run()
    assert not at.exception, at.exception
    assert next(s for s in at.sidebar.slider if s.label.startswith("Process every")).value == 1
    next(b for b in at.button if b.label == "Run tracking").click()
    at.run()
    assert not at.exception, at.exception
    assert [m.label for m in at.metric][:2] == ["Crossed down", "Crossed up"]
    assert at.metric[0].value == "2" and at.metric[1].value == "1"  # default settings
    assert len(at.tabs) == 5
