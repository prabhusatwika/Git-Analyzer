from app.services.architecture.js_ts_extractor import JsTsImportExtractor


def test_js_ts_es_imports_and_aliases():
    code = (
        "import React from 'react';\n"
        "import { useState, useEffect as useEff } from 'react';\n"
        "import * as Lucide from 'lucide-react';\n"
        "import './globals.css';\n"
        "import DefaultApp, { appConfig } from './app';\n"
    )
    extractor = JsTsImportExtractor()
    result = extractor.extract(code, "frontend/src/app/page.tsx")

    assert len(result.imports) == 7

    # import React from 'react'
    r = result.imports[0]
    assert r.module_name == "react"
    assert r.symbol_name == "default"
    assert r.alias == "React"
    assert r.start_line == 1
    assert r.end_line == 1
    assert not r.is_type_only
    assert r.import_kind == "import"

    # { useState, useEffect as useEff }
    s = result.imports[1]
    assert s.module_name == "react"
    assert s.symbol_name == "useState"
    assert s.alias is None

    eff = result.imports[2]
    assert eff.module_name == "react"
    assert eff.symbol_name == "useEffect"
    assert eff.alias == "useEff"

    # import * as Lucide from 'lucide-react'
    luc = result.imports[3]
    assert luc.module_name == "lucide-react"
    assert luc.symbol_name == "*"
    assert luc.alias == "Lucide"

    # side-effect import './globals.css'
    se = result.imports[4]
    assert se.module_name == "./globals.css"
    assert se.symbol_name is None
    assert se.import_kind == "side_effect"
    assert se.relative_level == 1

    # DefaultApp, { appConfig }
    d_app = result.imports[5]
    assert d_app.symbol_name == "default"
    assert d_app.alias == "DefaultApp"

    cfg = result.imports[6]
    assert cfg.symbol_name == "appConfig"


def test_js_ts_re_exports():
    code = (
        "export * from './components';\n"
        "export * as Nav from './navigation';\n"
        "export { Header, Footer as Foot } from './layout';\n"
        "export type { LayoutProps } from './layout';\n"
    )
    extractor = JsTsImportExtractor()
    result = extractor.extract(code, "frontend/src/index.ts")

    assert len(result.imports) == 5

    # export * from './components'
    c = result.imports[0]
    assert c.module_name == "./components"
    assert c.symbol_name == "*"
    assert c.alias is None
    assert c.import_kind == "re_export"

    # export * as Nav from './navigation'
    nav = result.imports[1]
    assert nav.symbol_name == "*"
    assert nav.alias == "Nav"
    assert nav.import_kind == "re_export"

    # Header, Footer as Foot
    hdr = result.imports[2]
    assert hdr.symbol_name == "Header"
    assert hdr.alias is None
    assert hdr.import_kind == "re_export"

    foot = result.imports[3]
    assert foot.symbol_name == "Footer"
    assert foot.alias == "Foot"

    # export type { LayoutProps }
    lp = result.imports[4]
    assert lp.symbol_name == "LayoutProps"
    assert lp.is_type_only is True


def test_js_ts_type_only_imports():
    code = (
        "import type { UserProfile } from './types';\n"
        "import { type UserConfig, loadConfig } from './config';\n"
        "import type DefaultService from './service';\n"
    )
    extractor = JsTsImportExtractor()
    result = extractor.extract(code, "frontend/src/user.ts")

    assert len(result.imports) == 4

    up = result.imports[0]
    assert up.module_name == "./types"
    assert up.symbol_name == "UserProfile"
    assert up.is_type_only is True

    uc = result.imports[1]
    assert uc.module_name == "./config"
    assert uc.symbol_name == "UserConfig"
    assert uc.is_type_only is True

    lc = result.imports[2]
    assert lc.module_name == "./config"
    assert lc.symbol_name == "loadConfig"
    assert lc.is_type_only is False

    ds = result.imports[3]
    assert ds.module_name == "./service"
    assert ds.symbol_name == "default"
    assert ds.alias == "DefaultService"
    assert ds.is_type_only is True


def test_js_ts_require_and_dynamic_imports():
    code = (
        "const fs = require('fs');\n"
        "require('dotenv/config');\n"
        "const lazyMod = await import('./heavy-module');\n"
        "const computed = await import(dynamicPath);\n"
        "const dynamicReq = require(modulePrefix + 'suffix');\n"
    )
    extractor = JsTsImportExtractor()
    result = extractor.extract(code, "frontend/src/server.js")

    assert len(result.imports) == 5

    # const fs = require('fs')
    fs_imp = result.imports[0]
    assert fs_imp.module_name == "fs"
    assert fs_imp.import_kind == "require"
    assert not fs_imp.is_type_only

    # require('dotenv/config')
    env_imp = result.imports[1]
    assert env_imp.module_name == "dotenv/config"
    assert env_imp.import_kind == "require"

    # await import('./heavy-module')
    lazy = result.imports[2]
    assert lazy.module_name == "./heavy-module"
    assert lazy.import_kind == "dynamic_import"
    assert lazy.relative_level == 1

    # dynamic import with computed var
    comp = result.imports[3]
    assert comp.module_name is None
    assert comp.import_kind == "dynamic_import"

    # dynamic require with computed var
    dyn_req = result.imports[4]
    assert dyn_req.module_name is None
    assert dyn_req.import_kind == "require"


def test_js_ts_multiline_imports():
    code = (
        "import {\n"
        "  Alpha,\n"
        "  Beta as RenamedBeta,\n"
        "  type GammaConfig\n"
        "} from './services/orchestrator';\n"
    )
    extractor = JsTsImportExtractor()
    result = extractor.extract(code, "frontend/src/main.ts")

    assert len(result.imports) == 3

    alpha = result.imports[0]
    assert alpha.module_name == "./services/orchestrator"
    assert alpha.symbol_name == "Alpha"
    assert alpha.start_line == 1
    assert alpha.end_line == 5
    assert not alpha.is_type_only
    assert "Beta as RenamedBeta" in alpha.raw_statement

    beta = result.imports[1]
    assert beta.symbol_name == "Beta"
    assert beta.alias == "RenamedBeta"
    assert beta.start_line == 1
    assert beta.end_line == 5

    gamma = result.imports[2]
    assert gamma.symbol_name == "GammaConfig"
    assert gamma.is_type_only is True


def test_js_ts_ignores_comments_and_strings():
    code = (
        "// import { Fake1 } from './fake1';\n"
        "/*\n"
        "  import { Fake2 } from './fake2';\n"
        "  const x = require('./fake3');\n"
        "*/\n"
        "const sql = \"SELECT * FROM users; -- import { Fake4 } from './fake4';\";\n"
        "const tmpl = `\n"
        "  import { Fake5 } from './fake5';\n"
        "`;\n"
        "const important = true;\n"
        "import { RealImport } from './real';\n"
    )
    extractor = JsTsImportExtractor()
    result = extractor.extract(code, "frontend/src/safe.ts")

    assert len(result.imports) == 1
    real = result.imports[0]
    assert real.module_name == "./real"
    assert real.symbol_name == "RealImport"
    assert real.start_line == 11
