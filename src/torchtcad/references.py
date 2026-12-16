"""Release identifiers for human and machine citations. No network access."""

from importlib.resources import files

from . import __version__

REPOSITORY = "https://github.com/hyoseokp/TorchTCAD"


def reference_text(fmt="bibtex"):
    """Return the same BibTeX or Citation File Format entry as the public repository."""
    extensions = {"bibtex": "bib", "cff": "cff"}
    if fmt not in extensions:
        raise ValueError("Use bibtex or cff")
    return (
        files(__package__)
        .joinpath("data")
        .joinpath("CITATION." + extensions[fmt])
        .read_text(encoding="utf8")
        .rstrip()
    )


def links():
    tag = "v" + __version__
    return dict(
        repository=REPOSITORY,
        tag=tag,
        url=REPOSITORY + "/releases/tag/" + tag,
        citation_file=REPOSITORY + "/blob/" + tag + "/CITATION.cff",
        bibtex=REPOSITORY + "/blob/" + tag + "/CITATION.bib",
        year=2026,
    )
