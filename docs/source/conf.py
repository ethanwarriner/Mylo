from importlib.metadata import version as get_version

# -- Project information -----------------------------------------------------

project = "Mylo"
copyright = "2026, Ethan Warriner"
author = "Ethan Warriner"
release = get_version("mylo-ml")
version = ".".join(release.split(".")[:2])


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

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False


# -- HTML output -------------------------------------------------------------

html_theme = "alabaster"
html_static_path = ["_static"]
