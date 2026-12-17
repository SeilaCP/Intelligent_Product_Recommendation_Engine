from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FOLDERS = [
    "data/raw", "data/interim", "data/processed", "notebooks", "src", "models/artifacts",
    "models/artifacts/popularity", "models/artifacts/implicit_als",
    "models/artifacts/content_knn", "models/artifacts/lightfm",
    "api", "app", "configs", "tests", "reports/figures", "docs", ".github/workflows",
]
FILES = [
    *[f"notebooks/{n}.ipynb" for n in (
        "01_eda", "02_preprocessing", "03_feature_engineering",
        "04_model_training", "05_model_evaluation")],
    *[f"src/{n}.py" for n in (
        "__init__", "config", "data_loader", "preprocessing", "integration", "features",
        "split", "train", "evaluate", "metrics", "predict", "utils")],
    *[f"models/{n}.py" for n in (
        "config", "popularity", "implicit_als", "content_knn", "lightfm_hybrid")],
    "api/main.py", "api/schemas.py", "app/streamlit_app.py", "configs/config.yaml",
    "reports/metrics.json", "reports/model_comparison.csv", ".github/workflows/ci.yaml",
    ".env.example", ".gitignore", ".dockerignore", "Dockerfile", "Makefile",
    "pyproject.toml", "uv.lock", "claude.md", "README.md",
]


def test_project_structure_exists() -> None:
    missing = [f for f in FOLDERS if not (ROOT / f).is_dir()]
    missing += [f for f in FILES if not (ROOT / f).is_file()]
    assert not missing, f"missing from the project structure: {missing}"
