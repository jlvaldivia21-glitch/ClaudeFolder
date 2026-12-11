"""Checks that keep the duplicated setup, beta pin, and sample vendor from returning."""

import ast
import subprocess
from pathlib import Path

from managed_agents import MANAGED_AGENTS

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = (
    "shopify_listing_generator.py",
    "etsy_listing_generator.py",
    "managed_agents_quickstart.py",
)
SKIP_DIRS = {
    ".git",
    ".github",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "tests",
}
FORBIDDEN_PREFIXES = ("claude-", "managed-agents-", "agent_toolset_")
PLACEHOLDER = "YourShopName"
SHIPPABLE_SUFFIXES = {".json", ".csv", ".md", ".txt"}
SAMPLE_NAME = "products.sample.json"


def python_files(root: Path) -> list[Path]:
    found = []
    for path in root.rglob("*.py"):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        found.append(path)
    return found


def hardcoded_prefixes(root: Path) -> list[str]:
    hits = []
    for path in python_files(root):
        if path.name == "managed_agents.py":
            continue
        text = path.read_text(encoding="utf-8")
        for prefix in FORBIDDEN_PREFIXES:
            if prefix in text:
                hits.append(f"{path.relative_to(root)}: {prefix}")
    return hits


def function_defs(root: Path, name: str) -> list[str]:
    found = []
    for path in python_files(root):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                found.append(str(path.relative_to(root)))
    return found


def call_sites(root: Path, snippet: str) -> list[str]:
    hits = []
    for path in python_files(root):
        if path.name == "managed_agents.py":
            continue
        if snippet in path.read_text(encoding="utf-8"):
            hits.append(str(path.relative_to(root)))
    return hits


def placeholder_hits(root: Path) -> list[str]:
    hits = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.name == SAMPLE_NAME:
            continue
        if path.suffix.lower() not in SHIPPABLE_SUFFIXES:
            continue
        if PLACEHOLDER in path.read_text(encoding="utf-8"):
            hits.append(str(rel))
    return sorted(hits)


def test_managed_agents_constant_holds_model_and_beta():
    assert set(MANAGED_AGENTS) == {"model", "beta_header", "toolset"}
    for value in MANAGED_AGENTS.values():
        assert isinstance(value, str) and value.strip()
    assert MANAGED_AGENTS["model"].startswith("claude-")
    assert MANAGED_AGENTS["beta_header"].startswith("managed-agents-")
    assert MANAGED_AGENTS["toolset"].startswith("agent_toolset_")


def test_scripts_do_not_hardcode_model_or_beta():
    assert hardcoded_prefixes(REPO) == []


def test_load_products_is_defined_once():
    assert function_defs(REPO, "load_products") == ["managed_agents.py"]


def test_session_setup_lives_in_one_module():
    for snippet in (
        "beta.agents.create",
        "beta.environments.create",
        "beta.sessions.create",
        "sessions.events.stream",
    ):
        assert call_sites(REPO, snippet) == []


def test_placeholder_check_flags_real_files_and_skips_the_sample(tmp_path: Path):
    (tmp_path / "products.sample.json").write_text('{"vendor": "YourShopName"}')
    (tmp_path / "products.json").write_text('{"vendor": "YourShopName"}')
    (tmp_path / "shopify_products.csv").write_text("Vendor,YourShopName\n")
    (tmp_path / "notes.txt").write_text("clean")
    assert placeholder_hits(tmp_path) == ["products.json", "shopify_products.csv"]


def test_sample_catalog_keeps_its_placeholder():
    sample = (REPO / SAMPLE_NAME).read_text(encoding="utf-8")
    assert PLACEHOLDER in sample
    assert SAMPLE_NAME not in placeholder_hits(REPO)


def test_shippable_files_omit_placeholder_vendor():
    """Fail while the committed catalog still uses the sample vendor name.

    products.sample.json is allowed to keep YourShopName. products.json and
    generated files such as shopify_products.csv are not.
    """
    hits = placeholder_hits(REPO)
    assert hits == [], (
        "YourShopName is in non-sample data or generated output: "
        + ", ".join(hits)
        + ". products.sample.json may keep the placeholder. "
        "Do not import this catalog to the store."
    )


def test_env_file_is_gitignored_and_example_is_not():
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", ".env"],
        cwd=REPO,
        check=False,
    )
    example = subprocess.run(
        ["git", "check-ignore", "-q", ".env.example"],
        cwd=REPO,
        check=False,
    )
    assert ignored.returncode == 0
    assert example.returncode == 1


def test_env_example_lists_names_without_values():
    keys = []
    for line in (REPO / ".env.example").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition("=")
        assert separator == "="
        assert key.strip()
        assert value.strip() == ""
        keys.append(key.strip())
    assert keys == ["ANTHROPIC_API_KEY"]
