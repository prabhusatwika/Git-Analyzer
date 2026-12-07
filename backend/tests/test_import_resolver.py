from app.services.architecture.import_resolver import ImportResolver
from app.services.architecture.python_extractor import ExtractedImport


def _py_import(
    source_file: str,
    module: str | None,
    symbol: str | None = None,
    level: int = 0,
) -> ExtractedImport:
    return ExtractedImport(
        source_file=source_file,
        start_line=1,
        end_line=1,
        raw_statement="",
        module_name=module,
        symbol_name=symbol,
        alias=None,
        import_kind="import_from" if symbol or level > 0 else "import",
        relative_level=level,
    )


def test_python_relative_and_absolute_internal_resolution():
    repo_files = {
        "backend/app/main.py",
        "backend/app/models/__init__.py",
        "backend/app/models/user.py",
        "backend/app/services/auth.py",
        "backend/app/utils.py",
    }
    resolver = ImportResolver(
        repository_files=repo_files,
        manifest_dependencies={"fastapi": "backend/requirements.txt"},
    )

    # Relative: from .models.user import User in backend/app/main.py
    rel_imp = _py_import("backend/app/main.py", "models.user", "User", level=1)
    res = resolver.resolve(rel_imp)
    assert res.resolution_status == "RESOLVED_INTERNAL"
    assert res.resolved_target_file == "backend/app/models/user.py"

    # Relative sibling: from . import utils in backend/app/main.py
    sib_imp = _py_import("backend/app/main.py", None, "utils", level=1)
    res_sib = resolver.resolve(sib_imp)
    assert res_sib.resolution_status == "RESOLVED_INTERNAL"
    assert res_sib.resolved_target_file == "backend/app/utils.py"

    # Absolute: from app.services.auth import AuthService in backend/app/main.py
    abs_imp = _py_import("backend/app/main.py", "app.services.auth", "AuthService", level=0)
    res_abs = resolver.resolve(abs_imp)
    assert res_abs.resolution_status == "RESOLVED_INTERNAL"
    assert res_abs.resolved_target_file == "backend/app/services/auth.py"

    # Missing relative
    miss_imp = _py_import("backend/app/main.py", "missing_mod", None, level=1)
    res_miss = resolver.resolve(miss_imp)
    assert res_miss.resolution_status == "UNRESOLVED"
    assert res_miss.resolved_target_file is None


def test_python_third_party_and_stdlib_corroboration():
    repo_files = {"backend/app/main.py"}
    resolver = ImportResolver(
        repository_files=repo_files,
        manifest_dependencies={
            "fastapi": "backend/requirements.txt",
            "pydantic": "backend/requirements.txt",
        },
    )

    # Standard library
    std_imp = _py_import("backend/app/main.py", "os", None, level=0)
    res_std = resolver.resolve(std_imp)
    assert res_std.resolution_status == "RESOLVED_THIRD_PARTY"
    assert res_std.is_standard_library is True

    # Declared in manifest
    fa_imp = _py_import("backend/app/main.py", "fastapi", "FastAPI", level=0)
    res_fa = resolver.resolve(fa_imp)
    assert res_fa.resolution_status == "RESOLVED_THIRD_PARTY"
    assert res_fa.manifest_source == "backend/requirements.txt"
    assert res_fa.is_standard_library is False

    # Unmanifested third-party
    stripe_imp = _py_import("backend/app/main.py", "stripe", None, level=0)
    res_stripe = resolver.resolve(stripe_imp)
    assert res_stripe.resolution_status == "UNMANIFESTED_THIRD_PARTY"
    assert res_stripe.manifest_source is None


def test_js_ts_relative_and_extension_resolution():
    repo_files = {
        "frontend/src/app/page.tsx",
        "frontend/src/components/button.tsx",
        "frontend/src/lib/utils.ts",
        "frontend/src/lib/api/index.ts",
        "frontend/src/styles/globals.css",
    }
    resolver = ImportResolver(
        repository_files=repo_files,
        manifest_dependencies={"react": "frontend/package.json"},
    )

    # Relative to component without extension: ../components/button
    btn_imp = ExtractedImport(
        source_file="frontend/src/app/page.tsx",
        start_line=1,
        end_line=1,
        raw_statement="",
        module_name="../components/button",
        symbol_name="Button",
        alias=None,
        import_kind="import",
        relative_level=2,
    )
    res_btn = resolver.resolve(btn_imp)
    assert res_btn.resolution_status == "RESOLVED_INTERNAL"
    assert res_btn.resolved_target_file == "frontend/src/components/button.tsx"

    # Index file resolution: ../lib/api
    api_imp = ExtractedImport(
        source_file="frontend/src/app/page.tsx",
        start_line=2,
        end_line=2,
        raw_statement="",
        module_name="../lib/api",
        symbol_name=None,
        alias=None,
        import_kind="import",
        relative_level=2,
    )
    res_api = resolver.resolve(api_imp)
    assert res_api.resolution_status == "RESOLVED_INTERNAL"
    assert res_api.resolved_target_file == "frontend/src/lib/api/index.ts"

    # Explicit extension: ../styles/globals.css
    css_imp = ExtractedImport(
        source_file="frontend/src/app/page.tsx",
        start_line=3,
        end_line=3,
        raw_statement="",
        module_name="../styles/globals.css",
        symbol_name=None,
        alias=None,
        import_kind="side_effect",
        relative_level=2,
    )
    res_css = resolver.resolve(css_imp)
    assert res_css.resolution_status == "RESOLVED_INTERNAL"
    assert res_css.resolved_target_file == "frontend/src/styles/globals.css"


def test_js_ts_tsconfig_alias_resolution():
    repo_files = {
        "frontend/src/app/page.tsx",
        "frontend/src/components/ui/card.tsx",
        "frontend/src/lib/utils.ts",
    }
    resolver = ImportResolver(
        repository_files=repo_files,
        tsconfig_paths={"@/*": ["src/*"]},
        tsconfig_base_url="frontend",
    )

    alias_imp = ExtractedImport(
        source_file="frontend/src/app/page.tsx",
        start_line=1,
        end_line=1,
        raw_statement="",
        module_name="@/components/ui/card",
        symbol_name="Card",
        alias=None,
        import_kind="import",
        relative_level=0,
    )
    res = resolver.resolve(alias_imp)
    assert res.resolution_status == "RESOLVED_INTERNAL"
    assert res.resolved_target_file == "frontend/src/components/ui/card.tsx"


def test_js_ts_node_builtins_and_packages():
    repo_files = {"frontend/src/app/api/route.ts"}
    resolver = ImportResolver(
        repository_files=repo_files,
        manifest_dependencies={
            "next": "frontend/package.json",
            "@auth/core": "frontend/package.json",
        },
    )

    # Node core module
    node_imp = ExtractedImport(
        source_file="frontend/src/app/api/route.ts",
        start_line=1,
        end_line=1,
        raw_statement="",
        module_name="path",
        symbol_name="join",
        alias=None,
        import_kind="import",
        relative_level=0,
    )
    res_node = resolver.resolve(node_imp)
    assert res_node.resolution_status == "RESOLVED_THIRD_PARTY"
    assert res_node.is_standard_library is True

    # Node protocol import node:crypto
    crypto_imp = ExtractedImport(
        source_file="frontend/src/app/api/route.ts",
        start_line=2,
        end_line=2,
        raw_statement="",
        module_name="node:crypto",
        symbol_name="randomUUID",
        alias=None,
        import_kind="import",
        relative_level=0,
    )
    res_crypto = resolver.resolve(crypto_imp)
    assert res_crypto.resolution_status == "RESOLVED_THIRD_PARTY"
    assert res_crypto.is_standard_library is True

    # Scoped package declared in package.json
    auth_imp = ExtractedImport(
        source_file="frontend/src/app/api/route.ts",
        start_line=3,
        end_line=3,
        raw_statement="",
        module_name="@auth/core/providers",
        symbol_name=None,
        alias=None,
        import_kind="import",
        relative_level=0,
    )
    res_auth = resolver.resolve(auth_imp)
    assert res_auth.resolution_status == "RESOLVED_THIRD_PARTY"
    assert res_auth.manifest_source == "frontend/package.json"

    # Unmanifested JS package
    unm_imp = ExtractedImport(
        source_file="frontend/src/app/api/route.ts",
        start_line=4,
        end_line=4,
        raw_statement="",
        module_name="leftpad",
        symbol_name=None,
        alias=None,
        import_kind="import",
        relative_level=0,
    )
    res_unm = resolver.resolve(unm_imp)
    assert res_unm.resolution_status == "UNMANIFESTED_THIRD_PARTY"
