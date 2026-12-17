# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'hefty'
copyright = '2026, Will Hobbs & hefty contributors'
author = 'Will Hobbs & hefty contributors'
# import os
from pathlib import Path
import sys
# sys.path.insert(0, os.path.abspath('../../src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

github_org = "williamhobbs"
github_repo = "hefty"
# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "myst_nb",  # markdown and jupyter-notebook parsing
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.extlinks",
    "sphinx.ext.viewcode",
    "sphinx_favicon",
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

extlinks = {
    "issue": (f"https://github.com/{github_org}/{github_repo}/issues/%s", "GH%s"),
    "pull": (f"https://github.com/{github_org}/{github_repo}/pull/%s", "GH%s"),
    "ghuser": ("https://github.com/%s", "@%s"),
    "doi": ("http://dx.doi.org/%s", "DOI: %s"),
}

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# html_theme = 'alabaster'
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "github_url": f"https://github.com/{github_org}/{github_repo}",
    # "use_edit_page_button": True,
    "show_prev_next": False,  # disable next/previous links
    "show_nav_level": 1,       # Levels expanded by default (default is 1)
    "navigation_depth": 2,     # Max depth shown in sidebar (default is 4)
    "logo": {
        "image_light": "_images/hefty_logo_light_transparent.png",
        "image_dark": "_images/hefty_logo_dark_transparent.png",
    }
}

favicons = [
    {
        "rel": "icon",
        "sizes": "16x16 32x32",
        "href": "favicon_dark.ico",
        "media": "(prefers-color-scheme: dark)",
    },
    {
        "rel": "icon",
        "sizes": "32x32",
        "href": "favicon-32x32_dark.png",
        "media": "(prefers-color-scheme: dark)",
    },
    {
        "rel": "icon",
        "sizes": "16x16",
        "href": "favicon-16x16_dark.png",
        "media": "(prefers-color-scheme: dark)",
    },
    {
        "rel": "icon",
        "sizes": "16x16 32x32",
        "href": "favicon_light.ico",
        "media": "(prefers-color-scheme: light)",
    },
    {
        "rel": "icon",
        "sizes": "32x32",
        "href": "favicon-32x32_light.png",
        "media": "(prefers-color-scheme: light)",
    },
    {
        "rel": "icon",
        "sizes": "16x16",
        "href": "favicon-16x16_light.png",
        "media": "(prefers-color-scheme: light)",
    },
    # {
    #     "rel": "icon",
    #     "sizes": "32x32",
    #     "href": "favicon-dark.png",
    #     "media": "(prefers-color-scheme: dark)",
    # },
]
# html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']

# The name of an image file (relative to this directory) to place at the top
# of the sidebar.
# html_logo = '_images/hefty_logo_dark_transparent_rev2.png'

html_title = "hefty"

# html_theme = "sphinx_book_theme"
# html_theme_options = {
#     "repository_url": f"https://github.com/{github_org}/{github_repo}",
#     "path_to_docs": "docs/source/",
#     "use_issues_button": True,
#     "use_repository_button": True,
#     "use_download_button": False,
#     "use_edit_page_button": True,
# }

# Control the display of class members
autodoc_member_order = 'bysource'

# -- Options for EPUB output
epub_show_urls = 'footnote'