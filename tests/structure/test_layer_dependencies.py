import ast
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "portfolio_optimizer"
PACKAGE_NAME = "portfolio_optimizer"


def _iter_python_files(directory: Path) -> list[Path]:
    return sorted(directory.rglob("*.py"))


def _extract_imports(file_path: Path) -> tuple[list[str], list[str]]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    absolute_imports: list[str] = []
    relative_imports: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                absolute_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                relative_imports.append(f"{'.' * node.level}{node.module or ''}")
            elif node.module is not None:
                absolute_imports.append(node.module)

    return absolute_imports, relative_imports


def test_all_hexagonal_layers_exist_and_have_python_files() -> None:
    domain_files = _iter_python_files(SRC_ROOT / "domain")
    application_files = _iter_python_files(SRC_ROOT / "application")
    infrastructure_files = _iter_python_files(SRC_ROOT / "infrastructure")
    presentation_files = _iter_python_files(SRC_ROOT / "presentation")

    assert len([p for p in domain_files if p.name != "__init__.py"]) >= 4
    assert len(application_files) >= 1
    assert len([p for p in infrastructure_files if p.name != "__init__.py"]) >= 1
    assert len([p for p in presentation_files if p.name != "__init__.py"]) >= 4


def test_no_relative_imports_anywhere_in_package() -> None:
    all_files = _iter_python_files(SRC_ROOT)
    assert all_files, "Expected Python source files under src/portfolio_optimizer"

    violations: list[str] = []
    for py_file in all_files:
        _, relative_imports = _extract_imports(py_file)
        for rel in relative_imports:
            violations.append(f"{py_file.relative_to(SRC_ROOT)}: relative import '{rel}'")

    assert not violations, "\n".join(violations)


def test_domain_layer_depends_only_on_stdlib_and_domain() -> None:
    domain_files = _iter_python_files(SRC_ROOT / "domain")
    assert domain_files, "Expected Python files in domain layer"

    violations: list[str] = []
    for py_file in domain_files:
        imports, _ = _extract_imports(py_file)
        for module_name in imports:
            top_level = module_name.split(".", 1)[0]
            is_stdlib = top_level in sys.stdlib_module_names
            is_domain = module_name == f"{PACKAGE_NAME}.domain" or module_name.startswith(
                f"{PACKAGE_NAME}.domain."
            )
            if not (is_stdlib or is_domain):
                violations.append(
                    f"{py_file.relative_to(SRC_ROOT)}: forbidden import '{module_name}'"
                )

    assert not violations, "\n".join(violations)


def test_application_layer_never_imports_infrastructure_or_presentation() -> None:
    application_files = _iter_python_files(SRC_ROOT / "application")
    assert application_files, "Expected Python files in application layer"

    forbidden_prefixes = (
        f"{PACKAGE_NAME}.infrastructure",
        f"{PACKAGE_NAME}.presentation",
    )
    violations: list[str] = []
    for py_file in application_files:
        imports, _ = _extract_imports(py_file)
        for module_name in imports:
            if any(
                module_name == prefix or module_name.startswith(f"{prefix}.")
                for prefix in forbidden_prefixes
            ):
                violations.append(
                    f"{py_file.relative_to(SRC_ROOT)}: forbidden import '{module_name}'"
                )

    assert not violations, "\n".join(violations)


def test_infrastructure_layer_never_imports_presentation() -> None:
    infrastructure_files = _iter_python_files(SRC_ROOT / "infrastructure")
    assert infrastructure_files, "Expected Python files in infrastructure layer"

    forbidden_prefix = f"{PACKAGE_NAME}.presentation"
    violations: list[str] = []
    for py_file in infrastructure_files:
        imports, _ = _extract_imports(py_file)
        for module_name in imports:
            if module_name == forbidden_prefix or module_name.startswith(f"{forbidden_prefix}."):
                violations.append(
                    f"{py_file.relative_to(SRC_ROOT)}: forbidden import '{module_name}'"
                )

    assert not violations, "\n".join(violations)
