
from app.services.architecture.declaration_extractor import (
    DeclarationExtractor,
    JsTsDeclarationExtractor,
    PythonDeclarationExtractor,
)

# ===========================================================================
# Python Declaration Extractor Tests
# ===========================================================================


def test_python_extract_functions_and_parameters():
    code = """
def simple_func():
    \"\"\"Docstring for simple_func.\"\"\"
    pass

async def fetch_data(url: str, timeout: int = 30, *args, **kwargs) -> dict[str, str]:
    return {}

def _helper(a, b=None):
    pass
"""
    extractor = PythonDeclarationExtractor()
    res = extractor.extract(code, "services/fetcher.py")

    assert res.syntax_error is None
    assert len(res.declarations) == 3

    # simple_func
    f1 = res.declarations[0]
    assert f1.name == "simple_func"
    assert f1.qualified_name == "simple_func"
    assert f1.declaration_type == "function"
    assert f1.visibility == "public"
    assert f1.docstring == "Docstring for simple_func."
    assert len(f1.parameters) == 0
    assert f1.return_type is None

    # fetch_data
    f2 = res.declarations[1]
    assert f2.name == "fetch_data"
    assert f2.declaration_type == "async_function"
    assert f2.visibility == "public"
    assert len(f2.parameters) == 4
    assert f2.parameters[0].name == "url"
    assert f2.parameters[0].type_annotation == "str"
    assert not f2.parameters[0].has_default

    assert f2.parameters[1].name == "timeout"
    assert f2.parameters[1].type_annotation == "int"
    assert f2.parameters[1].has_default

    assert f2.parameters[2].name == "*args"
    assert f2.parameters[3].name == "**kwargs"
    assert f2.return_type == "dict[str, str]"

    # _helper (protected visibility)
    f3 = res.declarations[2]
    assert f3.name == "_helper"
    assert f3.visibility == "protected"
    assert len(f3.parameters) == 2
    assert not f3.parameters[0].has_default
    assert f3.parameters[1].has_default


def test_python_extract_class_and_methods():
    code = """
class BaseService:
    \"\"\"Base service class.\"\"\"

    def __init__(self, name: str):
        self.name = name

    def process(self) -> bool:
        return True

    @classmethod
    def create_default(cls):
        return cls("default")

    @staticmethod
    def is_valid(data: str) -> bool:
        return True

    @property
    def service_name(self) -> str:
        return self.name

    def __internal_magic__(self):
        pass

    def __private_method(self):
        pass
"""
    extractor = PythonDeclarationExtractor()
    res = extractor.extract(code, "services/base.py")

    assert res.syntax_error is None
    names = [d.name for d in res.declarations]
    assert "BaseService" in names
    assert "__init__" in names
    assert "process" in names
    assert "create_default" in names
    assert "is_valid" in names
    assert "service_name" in names
    assert "__internal_magic__" in names
    assert "__private_method" in names

    by_name = {d.name: d for d in res.declarations}

    cls_decl = by_name["BaseService"]
    assert cls_decl.declaration_type == "class"
    assert cls_decl.qualified_name == "BaseService"
    assert cls_decl.parent_name is None
    assert cls_decl.visibility == "public"
    assert cls_decl.docstring == "Base service class."

    init_decl = by_name["__init__"]
    assert init_decl.declaration_type == "constructor"
    assert init_decl.qualified_name == "BaseService.__init__"
    assert init_decl.parent_name == "BaseService"
    assert init_decl.visibility == "dunder"

    cm_decl = by_name["create_default"]
    assert cm_decl.declaration_type == "class_method"
    assert "classmethod" in cm_decl.decorators

    sm_decl = by_name["is_valid"]
    assert sm_decl.declaration_type == "static_method"
    assert "staticmethod" in sm_decl.decorators

    prop_decl = by_name["service_name"]
    assert prop_decl.declaration_type == "property"
    assert "property" in prop_decl.decorators

    dunder_decl = by_name["__internal_magic__"]
    assert dunder_decl.visibility == "dunder"

    priv_decl = by_name["__private_method"]
    assert priv_decl.visibility == "private"


def test_python_extract_nested_classes_and_functions():
    code = """
class Outer:
    class Inner:
        def inner_method(self):
            def deeply_nested():
                pass
            return deeply_nested()
"""
    extractor = PythonDeclarationExtractor()
    res = extractor.extract(code, "nested.py")

    by_qname = {d.qualified_name: d for d in res.declarations}
    assert "Outer" in by_qname
    assert "Outer.Inner" in by_qname
    assert "Outer.Inner.inner_method" in by_qname
    assert "Outer.Inner.inner_method.deeply_nested" in by_qname

    inner_m = by_qname["Outer.Inner.inner_method"]
    assert inner_m.parent_name == "Inner"

    deep = by_qname["Outer.Inner.inner_method.deeply_nested"]
    assert deep.parent_name == "inner_method"


def test_python_syntax_error_fallback():
    code = "def invalid_syntax( broken : {{"
    extractor = PythonDeclarationExtractor()
    res = extractor.extract(code, "broken.py")

    assert res.syntax_error is not None
    assert len(res.declarations) == 0


# ===========================================================================
# JS/TS Declaration Extractor Tests
# ===========================================================================


def test_jsts_extract_functions_and_arrows():
    code = """
export function add(a: number, b: number = 0): number {
    return a + b;
}

export const multiply = async (x: number, y: number): Promise<number> => {
    return x * y;
};

const divide = function(n: number, d: number) {
    return n / d;
};
"""
    extractor = JsTsDeclarationExtractor()
    res = extractor.extract(code, "math.ts")

    assert res.syntax_error is None
    by_name = {d.name: d for d in res.declarations}

    assert "add" in by_name
    add_decl = by_name["add"]
    assert add_decl.declaration_type == "function"
    assert len(add_decl.parameters) == 2
    assert add_decl.parameters[0].name == "a"
    assert add_decl.parameters[0].type_annotation == "number"
    assert not add_decl.parameters[0].has_default
    assert add_decl.parameters[1].name == "b"
    assert add_decl.parameters[1].has_default
    assert add_decl.return_type == "number"

    assert "multiply" in by_name
    mult_decl = by_name["multiply"]
    assert mult_decl.declaration_type == "arrow_function"
    assert mult_decl.return_type == "Promise<number>"

    assert "divide" in by_name
    div_decl = by_name["divide"]
    assert div_decl.declaration_type == "function"


def test_jsts_extract_classes_methods_and_visibility():
    code = """
export class UserService {
    private cache: Map<string, any>;

    constructor(private logger: Logger) {
        this.cache = new Map();
    }

    public async getUser(id: string): Promise<User> {
        return this.fetch(id);
    }

    protected validateId(id: string): boolean {
        return id.length > 0;
    }

    private clearCache(): void {
        this.cache.clear();
    }

    get count(): number {
        return this.cache.size;
    }

    set count(v: number) {
    }

    static create(): UserService {
        return new UserService();
    }
}
"""
    extractor = JsTsDeclarationExtractor()
    res = extractor.extract(code, "user_service.ts")

    by_name = {d.name: d for d in res.declarations}

    assert "UserService" in by_name
    svc = by_name["UserService"]
    assert svc.declaration_type == "class"
    assert svc.visibility == "public"

    assert "constructor" in by_name
    ctor = by_name["constructor"]
    assert ctor.declaration_type == "constructor"
    assert ctor.parent_name == "UserService"

    assert "getUser" in by_name
    get_user = by_name["getUser"]
    assert get_user.declaration_type == "async_method"
    assert get_user.visibility == "public"
    assert get_user.parent_name == "UserService"
    assert get_user.return_type == "Promise<User>"

    assert "validateId" in by_name
    val_id = by_name["validateId"]
    assert val_id.visibility == "protected"

    assert "clearCache" in by_name
    clr = by_name["clearCache"]
    assert clr.visibility == "private"

    assert "count" in by_name
    cnt = by_name["count"]
    assert cnt.declaration_type in ("getter", "setter")


def test_jsts_extract_interfaces_types_and_enums():
    code = """
export interface UserProfile {
    id: string;
    username: string;
}

export type UserRole = "admin" | "editor" | "viewer";

export enum StatusEnum {
    Active = "ACTIVE",
    Inactive = "INACTIVE",
}
"""
    extractor = JsTsDeclarationExtractor()
    res = extractor.extract(code, "types.ts")

    by_name = {d.name: d for d in res.declarations}

    assert "UserProfile" in by_name
    assert by_name["UserProfile"].declaration_type == "interface"

    assert "UserRole" in by_name
    assert by_name["UserRole"].declaration_type == "type_alias"

    assert "StatusEnum" in by_name
    assert by_name["StatusEnum"].declaration_type == "enum"


def test_jsts_comments_and_strings_ignored():
    code = """
// class CommentedClass {
//     function commentedFunction() {}
// }

/*
interface CommentedInterface {
    type CommentedType = string;
}
*/

const message = "class FakeClass { function fakeMethod() {} }";
const template = `
interface FakeInterface {
    id: number;
}
`;

function realFunction(): void {
    const val = "enum FakeEnum { A, B }";
}
"""
    extractor = JsTsDeclarationExtractor()
    res = extractor.extract(code, "test_masking.ts")

    names = {d.name for d in res.declarations}
    assert "CommentedClass" not in names
    assert "commentedFunction" not in names
    assert "CommentedInterface" not in names
    assert "CommentedType" not in names
    assert "FakeClass" not in names
    assert "fakeMethod" not in names
    assert "FakeInterface" not in names
    assert "FakeEnum" not in names

    assert "realFunction" in names


# ===========================================================================
# Unified Extractor Dispatcher Tests
# ===========================================================================


def test_unified_dispatcher():
    dispatcher = DeclarationExtractor()

    py_res = dispatcher.extract("def hello(): pass", "hello.py")
    assert len(py_res.declarations) == 1
    assert py_res.declarations[0].name == "hello"

    ts_res = dispatcher.extract("export function hello() {}", "hello.ts")
    assert len(ts_res.declarations) == 1
    assert ts_res.declarations[0].name == "hello"

    unsupported_res = dispatcher.extract("SELECT * FROM users;", "query.sql")
    assert len(unsupported_res.declarations) == 0
