"""Unit and Streamlit smoke tests for Phase 9 knowledge base and UI."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.knowledge import DEFAULT_UNKNOWN_TREATMENT, load_treatments, lookup_treatment
from src.utils.config import load_config, resolve_path


def test_treatments_json_covers_all_ten_tomato_classes() -> None:
    """treatments.json contains all 10 tomato classes with required non-empty fields."""
    cfg = load_config()
    treatments_path = resolve_path(cfg["paths"]["treatments_path"])
    treatments = load_treatments(treatments_path)

    assert len(treatments) == 10
    required_keys = {"display_name", "pathogen", "severity", "symptoms", "treatment", "prevention"}
    for class_name, entry in treatments.items():
        assert required_keys.issubset(entry.keys()), f"Missing keys for {class_name}"
        assert entry["display_name"]
        assert len(entry["symptoms"]) >= 1
        assert len(entry["treatment"]) >= 1
        assert len(entry["prevention"]) >= 1


def test_lookup_treatment_handles_mirror_variants_and_unknown() -> None:
    """lookup_treatment resolves mirror punctuation differences and unknown labels."""
    cfg = load_config()
    treatments = load_treatments(resolve_path(cfg["paths"]["treatments_path"]))

    # Double-underscore / space variant seen in some Kaggle mirrors
    tylcv = lookup_treatment("Tomato__Tomato_Yellow_Leaf_Curl_Virus", treatments)
    assert "Yellow Leaf Curl" in tylcv["display_name"]

    spider = lookup_treatment("Tomato___Spider_mites_Two_spotted_spider_mite", treatments)
    assert "Spider Mite" in spider["display_name"]

    unknown = lookup_treatment("Unknown / Low Confidence", treatments)
    assert unknown == DEFAULT_UNKNOWN_TREATMENT


def test_streamlit_app_boots_cleanly_without_unhandled_exception() -> None:
    """AppTest runs app/app.py cleanly (shows friendly setup message if model absent)."""
    app_file = Path(__file__).resolve().parents[1] / "app" / "app.py"
    at = AppTest.from_file(str(app_file))
    at.run(timeout=15)

    assert not at.exception
    assert len(at.title) >= 1
