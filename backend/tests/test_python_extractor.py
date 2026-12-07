from app.services.architecture.python_extractor import PythonImportExtractor


def test_python_absolute_imports_and_aliases():
    code = "import os\nimport sys as system\nimport json, math as m\n"
    extractor = PythonImportExtractor()
    result = extractor.extract(code, "app/main.py")

    assert result.syntax_error is None
    assert len(result.imports) == 4

    os_imp = result.imports[0]
    assert os_imp.module_name == "os"
    assert os_imp.symbol_name is None
    assert os_imp.alias is None
    assert os_imp.start_line == 1
    assert os_imp.end_line == 1
    assert os_imp.import_kind == "import"
    assert os_imp.enclosing_scope == "module"

    sys_imp = result.imports[1]
    assert sys_imp.module_name == "sys"
    assert sys_imp.alias == "system"
    assert sys_imp.start_line == 2

    # Multiple in one statement: json, math as m
    json_imp = result.imports[2]
    assert json_imp.module_name == "json"
    assert json_imp.alias is None
    assert json_imp.start_line == 3

    math_imp = result.imports[3]
    assert math_imp.module_name == "math"
    assert math_imp.alias == "m"
    assert math_imp.start_line == 3


def test_python_from_imports_and_relative():
    code = (
        "from typing import Optional, List as MyList\n"
        "from . import sibling\n"
        "from .models import User\n"
        "from ..services.auth import AuthService as Auth\n"
        "from ...core import config\n"
    )
    extractor = PythonImportExtractor()
    result = extractor.extract(code, "app/services/user_service.py")

    assert result.syntax_error is None
    assert len(result.imports) == 6

    # from typing import Optional, List as MyList
    opt = result.imports[0]
    assert opt.module_name == "typing"
    assert opt.symbol_name == "Optional"
    assert opt.relative_level == 0
    assert opt.import_kind == "import_from"

    ml = result.imports[1]
    assert ml.module_name == "typing"
    assert ml.symbol_name == "List"
    assert ml.alias == "MyList"
    assert ml.relative_level == 0

    # from . import sibling
    sib = result.imports[2]
    assert sib.module_name is None
    assert sib.symbol_name == "sibling"
    assert sib.relative_level == 1

    # from .models import User
    usr = result.imports[3]
    assert usr.module_name == "models"
    assert usr.symbol_name == "User"
    assert usr.relative_level == 1

    # from ..services.auth import AuthService as Auth
    auth = result.imports[4]
    assert auth.module_name == "services.auth"
    assert auth.symbol_name == "AuthService"
    assert auth.alias == "Auth"
    assert auth.relative_level == 2

    # from ...core import config
    cfg = result.imports[5]
    assert cfg.module_name == "core"
    assert cfg.symbol_name == "config"
    assert cfg.relative_level == 3


def test_python_multiline_parenthesized_imports():
    code = "from app.schemas.chat import (\n    ChatRequest,\n    ChatResponse as Resp,\n)\n"
    extractor = PythonImportExtractor()
    result = extractor.extract(code, "app/api/chat.py")

    assert len(result.imports) == 2
    req = result.imports[0]
    assert req.module_name == "app.schemas.chat"
    assert req.symbol_name == "ChatRequest"
    assert req.start_line == 1
    assert req.end_line == 4
    assert "ChatRequest" in req.raw_statement

    resp = result.imports[1]
    assert resp.symbol_name == "ChatResponse"
    assert resp.alias == "Resp"
    assert resp.start_line == 1
    assert resp.end_line == 4


def test_python_nested_and_scoped_imports():
    code = (
        "def compute():\n"
        "    import math\n"
        "    return math.sqrt(4)\n\n"
        "class Worker:\n"
        "    def run(self):\n"
        "        from ..worker import task\n\n"
        "if True:\n"
        "    import conditional_pkg\n\n"
        "try:\n"
        "    import optional_pkg\n"
        "except ImportError:\n"
        "    pass\n"
    )
    extractor = PythonImportExtractor()
    result = extractor.extract(code, "app/worker.py")

    assert len(result.imports) == 4
    scopes = {imp.symbol_name or imp.module_name: imp.enclosing_scope for imp in result.imports}
    assert scopes["math"] == "function"
    assert scopes["task"] == "function"
    assert scopes["conditional_pkg"] == "conditional"
    assert scopes["optional_pkg"] == "try_except"


def test_python_type_checking_and_future_imports():
    code = (
        "from __future__ import annotations\n\n"
        "from typing import TYPE_CHECKING\n\n"
        "if TYPE_CHECKING:\n"
        "    from app.models.heavy import HeavyModel\n"
    )
    extractor = PythonImportExtractor()
    result = extractor.extract(code, "app/service.py")

    assert len(result.imports) == 3

    future_imp = result.imports[0]
    assert future_imp.import_kind == "future"
    assert future_imp.module_name == "__future__"
    assert future_imp.symbol_name == "annotations"

    tc_imp = result.imports[1]
    assert tc_imp.symbol_name == "TYPE_CHECKING"
    assert not tc_imp.is_type_only

    heavy_imp = result.imports[2]
    assert heavy_imp.symbol_name == "HeavyModel"
    assert heavy_imp.is_type_only is True


def test_python_ignores_comments_and_strings():
    code = (
        "# import fake_comment\n"
        "# from fake import fake_comment2\n"
        "doc = '''\n"
        "import fake_multiline_doc\n"
        "from foo import bar\n"
        "'''\n"
        "normal_str = 'import fake_single'\n"
        "import real_module\n"
    )
    extractor = PythonImportExtractor()
    result = extractor.extract(code, "app/test.py")

    assert len(result.imports) == 1
    assert result.imports[0].module_name == "real_module"


def test_python_syntax_error_and_empty_file():
    extractor = PythonImportExtractor()

    # Empty and whitespace
    empty_res = extractor.extract("", "app/empty.py")
    assert len(empty_res.imports) == 0
    assert empty_res.syntax_error is None

    ws_res = extractor.extract("   \n\n\t  ", "app/ws.py")
    assert len(ws_res.imports) == 0
    assert ws_res.syntax_error is None

    # Syntax error
    bad_code = "def invalid_syntax(:::\n    import broken\n"
    bad_res = extractor.extract(bad_code, "app/bad.py")
    assert len(bad_res.imports) == 0
    assert bad_res.syntax_error is not None
    assert "SyntaxError" in bad_res.syntax_error
