# -- Project information -----------------------------------------------------

project = "Mylo"
copyright = "2026, Ethan Warriner"
author = "Ethan Warriner"
release = "0.0.0"


# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
exclude_patterns = []


# -- Autodoc configuration ---------------------------------------------------

autodoc_member_order = "bysource"
autodoc_typehints = "description"


# -- Napoleon configuration --------------------------------------------------

napolean_google_docstring = False
napolean_numpy_docstring = True
napolean_include_init_with_doc = False
napolean_include_private_with_doc = False


# -- HTML output -------------------------------------------------------------

html_theme = "alabaster"
html_static_path = ["_static"]
