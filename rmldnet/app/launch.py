"""Start the packaged Streamlit app."""

import sys
from pathlib import Path


def main():
    from streamlit.web.cli import main as streamlit_main

    sys.argv = ["streamlit", "run", str(Path(__file__).with_name("main.py")), *sys.argv[1:]]
    streamlit_main()
