"""Start the packaged Streamlit app."""

import sys
from pathlib import Path


def main(argv=None):
    from streamlit.web.cli import main as streamlit_main

    # Streamlit help contains Unicode that a redirected Windows console can lack.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    args = sys.argv[1:] if argv is None else argv
    sys.argv = [
        "streamlit",
        "run",
        str(Path(__file__).with_name("main.py")),
        "--theme.base=dark",
        "--theme.primaryColor=#4DD6BC",
        *args,
    ]
    streamlit_main()
