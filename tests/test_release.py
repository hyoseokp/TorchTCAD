"""Keep the installed model identifiers, the reference data and citation entry aligned."""

import hashlib
from pathlib import Path

from torchtcad import __version__, capabilities, citation

ROOT = Path(__file__).resolve().parents[1]


def test_citation_identifies_the_build():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf8")
    bib = (ROOT / "CITATION.bib").read_text(encoding="utf8")
    assert citation()["version"] == __version__
    assert f'version: "{__version__}"' in text
    assert "version = {" + __version__ + "}" in bib
    assert "license: MIT" in text and (ROOT / "LICENSE").is_file()


def test_frozen_reference_checkpoints():
    for model, path in [("learned24", "dual24_150.npz"), ("learned32", "dual150.npz")]:
        recorded = (ROOT / "reproduce" / path).read_bytes()
        assert hashlib.sha256(recorded).hexdigest() == capabilities()["models"][model]["weights_sha256"]
