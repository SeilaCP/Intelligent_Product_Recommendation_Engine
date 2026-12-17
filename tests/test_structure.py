from pathlib import Path


def test_required_directories_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    required = [
        "data/raw",
        "data/interim",
        "data/processed",
        "notebooks",
        "src",
        "models",
        "api",
        "app",
        "configs",
        "tests",
        "reports",
        "docs",
    ]
    assert all((root / directory).exists() for directory in required)
