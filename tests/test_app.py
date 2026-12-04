import sys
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
    import sys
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
