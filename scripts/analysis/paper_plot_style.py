"""Use the installed Times New Roman faces in publication vector figures."""

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager


def use_paper_font():
    # Fontconfig can see newly installed fonts before Matplotlib's cached list does.
    for path in font_manager.findSystemFonts():
        if "times" in Path(path).stem.lower():
            font_manager.fontManager.addfont(path)
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
