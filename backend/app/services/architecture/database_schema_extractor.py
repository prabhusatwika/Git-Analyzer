from __future__ import annotations

import ast
import logging
import posixpath
import re
from dataclasses import dataclass, field, replace

logger = logging.getLogger(__name__)


def _extract_parenthesized_arg(text: str, prefix: str) -> str | None:
    """Extracts balanced parenthesized arguments for a given decorator or modifier."""
    idx = text.find(prefix)
    if idx == -1:
        return None
    start = idx + len(prefix)
    depth = 1
    chars: list[str] = []
    for ch in text[start:]:
        if ch == "(":
            depth += 1
            chars.append(ch)
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return "".join(chars).strip()
            chars.append(ch)
        else:
            chars.append(ch)
    return None


@dataclass(frozen=True)
class SchemaColumn:
    """Represents a database table column or ORM model field."""

    name: str
    data_type: str
    is_primary_key: bool = False
    is_nullable: bool = True
    is_unique: bool = False
    default_value: str | None = None
    foreign_key_target: str | None = None  # e.g. "users.id" or "User"
    check_constraint: str | None = None
    is_inferred: bool = False


@dataclass(frozen=True)
class SchemaIndex:
    """Represents a database index on a table or model."""

    name: str
    column_names: tuple[str, ...]
    is_unique: bool = False
    index_type: str = "btree"


@dataclass(frozen=True)
class SchemaConstraint:
    """Represents a table-level constraint (unique, check, foreign key)."""

    name: str
    constraint_type: str  # "unique" | "primary_key" | "foreign_key" | "check"
    columns: tuple[str, ...]
    details: str | None = None


@dataclass(frozen=True)
class ModelRelationship:
    """Represents an ORM relationship between two database models."""

    relationship_name: str
    source_model: str
    target_model: str
    relationship_type: str  # "one_to_one" | "one_to_many" | "many_to_many" | "many_to_one"
    foreign_key: str | None = None
    backref: str | None = None
    is_inferred: bool = False


@dataclass(frozen=True)
class DatabaseModel:
    """Represents a discovered database model or table schema."""

    model_id: str
    model_name: str
    table_name: str
    # Framework: sqlalchemy, django, prisma, typeorm, sequelize, drizzle, raw_sql
    orm_framework: str
    file_path: str
    start_line: int
    end_line: int
    columns: tuple[SchemaColumn, ...] = field(default_factory=tuple)
    indexes: tuple[SchemaIndex, ...] = field(default_factory=tuple)
    constraints: tuple[SchemaConstraint, ...] = field(default_factory=tuple)
    relationships: tuple[ModelRelationship, ...] = field(default_factory=tuple)
    declaration_id: str | None = None
    docstring: str | None = None
    is_duplicate: bool = False
    warning: str | None = None


@dataclass(frozen=True)
class MigrationFile:
    """Represents a detected database migration file and its sequence metadata."""

    migration_id: str
    file_path: str
    orm_framework: str
    version_or_name: str
    order_index: int = 0
    depends_on: tuple[str, ...] = field(default_factory=tuple)
    description: str | None = None


# ===========================================================================
# SQLAlchemy Schema Extractor
# ===========================================================================


class SqlAlchemyExtractor:
    """Extracts models defined using SQLAlchemy Declarative Base or mapped_column."""

    def extract(self, source_code: str, file_path: str) -> list[DatabaseModel]:
        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            return []

        models: list[DatabaseModel] = []

        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue

            # Check if class inherits from Base, DeclarativeBase, db.Model
            base_names = {ast.unparse(b) for b in node.bases}
            if any(b in {"models.Model", "django.db.models.Model"} for b in base_names):
                continue

            is_model = any(
                b in {"Base", "db.Model", "DeclarativeBase", "Model"}
                or b.endswith("Base")
                or (b.endswith(".Model") and b != "models.Model")
                for b in base_names
            )

            # Check for __tablename__ attribute
            table_name = None
            for item in node.body:
                if isinstance(item, ast.Assign):
                    for target in item.targets:
                        if isinstance(target, ast.Name) and target.id == "__tablename__":
                            if isinstance(item.value, ast.Constant) and isinstance(
                                item.value.value, str
                            ):
                                table_name = item.value.value

            if not is_model and not table_name:
                continue

            if node.name in {"Base", "DeclarativeBase"} and not table_name:
                continue

            model_name = node.name
            actual_table_name = table_name or model_name.lower() + "s"
            start_line = node.lineno
            end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
            docstring = ast.get_docstring(node)

            columns: list[SchemaColumn] = []
            indexes: list[SchemaIndex] = []
            constraints: list[SchemaConstraint] = []
            relationships: list[ModelRelationship] = []

            for item in node.body:
                # 1. Type-annotated mapped columns: col: Mapped[str] = mapped_column(...)
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    col_name = item.target.id
                    type_str = ast.unparse(item.annotation) if item.annotation else "unknown"

                    is_pk = False
                    is_null = True
                    is_uniq = False
                    default_v = None
                    fk_target = None

                    # If type is Mapped[T], unwrapping or inspecting inner type
                    if "mapped_column" in (ast.unparse(item.value) if item.value else ""):
                        val = item.value
                        if isinstance(val, ast.Call):
                            for arg in val.args:
                                arg_str = ast.unparse(arg)
                                if "ForeignKey(" in arg_str:
                                    fk_match = re.search(
                                        r"ForeignKey\(['\"]([^'\"]+)['\"]\)", arg_str
                                    )
                                    if fk_match:
                                        fk_target = fk_match.group(1)

                            for kw in val.keywords:
                                if kw.arg == "primary_key" and isinstance(kw.value, ast.Constant):
                                    is_pk = bool(kw.value.value)
                                elif kw.arg == "nullable" and isinstance(kw.value, ast.Constant):
                                    is_null = bool(kw.value.value)
                                elif kw.arg == "unique" and isinstance(kw.value, ast.Constant):
                                    is_uniq = bool(kw.value.value)
                                elif kw.arg == "default":
                                    default_v = ast.unparse(kw.value)

                    # Check for relationship(...)
                    if "relationship(" in (ast.unparse(item.value) if item.value else ""):
                        self._parse_sqlalchemy_relationship(
                            model_name=model_name,
                            rel_name=col_name,
                            call_node=item.value,  # type: ignore[arg-type]
                            relationships=relationships,
                        )
                        continue

                    if is_pk:
                        is_null = False

                    columns.append(
                        SchemaColumn(
                            name=col_name,
                            data_type=type_str,
                            is_primary_key=is_pk,
                            is_nullable=is_null,
                            is_unique=is_uniq,
                            default_value=default_v,
                            foreign_key_target=fk_target,
                        )
                    )

                # 2. Classic Column assignment: col = Column(Integer, primary_key=True, ...)
                elif isinstance(item, ast.Assign):
                    for target in item.targets:
                        if not isinstance(target, ast.Name):
                            continue
                        col_name = target.id

                        # Ignore special attributes
                        if col_name.startswith("__"):
                            # Check __table_args__ for constraints or indexes
                            if col_name == "__table_args__":
                                self._parse_sqlalchemy_table_args(item.value, indexes, constraints)
                            continue

                        val_str = ast.unparse(item.value)
                        if "relationship(" in val_str:
                            self._parse_sqlalchemy_relationship(
                                model_name=model_name,
                                rel_name=col_name,
                                call_node=item.value,  # type: ignore[arg-type]
                                relationships=relationships,
                            )
                        elif "Column(" in val_str and isinstance(item.value, ast.Call):
                            self._parse_sqlalchemy_column(col_name, item.value, columns)

            model_id = f"{file_path}::{model_name}::{start_line}"
            models.append(
                DatabaseModel(
                    model_id=model_id,
                    model_name=model_name,
                    table_name=actual_table_name,
                    orm_framework="sqlalchemy",
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    columns=tuple(columns),
                    indexes=tuple(indexes),
                    constraints=tuple(constraints),
                    relationships=tuple(relationships),
                    docstring=docstring,
                )
            )

        return models

    def _parse_sqlalchemy_column(
        self,
        col_name: str,
        call_node: ast.Call,
        columns: list[SchemaColumn],
    ) -> None:
        data_type = "unknown"
        is_pk = False
        is_null = True
        is_uniq = False
        default_v = None
        fk_target = None

        if call_node.args:
            data_type = ast.unparse(call_node.args[0])
            for arg in call_node.args[1:]:
                arg_str = ast.unparse(arg)
                if "ForeignKey(" in arg_str:
                    m = re.search(r"ForeignKey\(['\"]([^'\"]+)['\"]\)", arg_str)
                    if m:
                        fk_target = m.group(1)

        for kw in call_node.keywords:
            if kw.arg == "primary_key" and isinstance(kw.value, ast.Constant):
                is_pk = bool(kw.value.value)
            elif kw.arg == "nullable" and isinstance(kw.value, ast.Constant):
                is_null = bool(kw.value.value)
            elif kw.arg == "unique" and isinstance(kw.value, ast.Constant):
                is_uniq = bool(kw.value.value)
            elif kw.arg == "default":
                default_v = ast.unparse(kw.value)

        if is_pk:
            is_null = False

        columns.append(
            SchemaColumn(
                name=col_name,
                data_type=data_type,
                is_primary_key=is_pk,
                is_nullable=is_null,
                is_unique=is_uniq,
                default_value=default_v,
                foreign_key_target=fk_target,
            )
        )

    def _parse_sqlalchemy_relationship(
        self,
        model_name: str,
        rel_name: str,
        call_node: ast.AST,
        relationships: list[ModelRelationship],
    ) -> None:
        if not isinstance(call_node, ast.Call):
            return

        target_model = "unknown"
        if call_node.args:
            target_str = ast.unparse(call_node.args[0]).strip("'\"")
            target_model = target_str

        backref = None
        rel_type = "one_to_many"  # standard default for collection relationships

        for kw in call_node.keywords:
            if kw.arg in {"back_populates", "backref"} and isinstance(kw.value, ast.Constant):
                backref = str(kw.value.value)
            elif kw.arg == "uselist" and isinstance(kw.value, ast.Constant):
                if kw.value.value is False:
                    rel_type = "one_to_one"
            elif kw.arg == "secondary":
                rel_type = "many_to_many"

        relationships.append(
            ModelRelationship(
                relationship_name=rel_name,
                source_model=model_name,
                target_model=target_model,
                relationship_type=rel_type,
                backref=backref,
            )
        )

    def _parse_sqlalchemy_table_args(
        self,
        value_node: ast.AST,
        indexes: list[SchemaIndex],
        constraints: list[SchemaConstraint],
    ) -> None:
        elements: list[ast.AST] = []
        if isinstance(value_node, (ast.Tuple, ast.List)):
            elements = list(value_node.elts)

        for el in elements:
            if isinstance(el, ast.Call):
                fn_str = ast.unparse(el.func)
                # UniqueConstraint("col1", "col2", name="uq_name")
                if "UniqueConstraint" in fn_str:
                    cols = [
                        ast.unparse(a).strip("'\"")
                        for a in el.args
                        if isinstance(a, ast.Constant) and isinstance(a.value, str)
                    ]
                    name = "uq_" + "_".join(cols)
                    for kw in el.keywords:
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant):
                            name = str(kw.value.value)
                    constraints.append(
                        SchemaConstraint(
                            name=name,
                            constraint_type="unique",
                            columns=tuple(cols),
                        )
                    )
                # Index("idx_name", "col1", ...)
                elif "Index" in fn_str:
                    if el.args:
                        idx_name = ast.unparse(el.args[0]).strip("'\"")
                        cols = [
                            ast.unparse(a).strip("'\"")
                            for a in el.args[1:]
                            if isinstance(a, ast.Constant) and isinstance(a.value, str)
                        ]
                        is_uniq = any(
                            kw.arg == "unique" and getattr(kw.value, "value", False) is True
                            for kw in el.keywords
                        )
                        indexes.append(
                            SchemaIndex(
                                name=idx_name,
                                column_names=tuple(cols),
                                is_unique=is_uniq,
                            )
                        )


# ===========================================================================
# Django ORM Schema Extractor
# ===========================================================================


class DjangoOrmExtractor:
    """Extracts models defined using Django ORM (models.Model)."""

    def extract(self, source_code: str, file_path: str) -> list[DatabaseModel]:
        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            return []

        models: list[DatabaseModel] = []

        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue

            base_names = {ast.unparse(b) for b in node.bases}
            is_model = any(
                b in {"models.Model", "Model"} or b.endswith(".Model") for b in base_names
            )
            if not is_model:
                continue

            model_name = node.name
            start_line = node.lineno
            end_line = getattr(node, "end_lineno", node.lineno) or node.lineno
            docstring = ast.get_docstring(node)

            table_name = None
            columns: list[SchemaColumn] = []
            indexes: list[SchemaIndex] = []
            constraints: list[SchemaConstraint] = []
            relationships: list[ModelRelationship] = []

            # Check Meta class inside model
            for item in node.body:
                if isinstance(item, ast.ClassDef) and item.name == "Meta":
                    for meta_item in item.body:
                        if isinstance(meta_item, ast.Assign):
                            for target in meta_item.targets:
                                if isinstance(target, ast.Name):
                                    if (
                                        target.id == "db_table"
                                        and isinstance(meta_item.value, ast.Constant)
                                        and isinstance(meta_item.value.value, str)
                                    ):
                                        table_name = meta_item.value.value
                                    elif target.id == "unique_together":
                                        self._parse_django_unique_together(
                                            meta_item.value, constraints
                                        )

            actual_table_name = table_name or model_name.lower()

            # Parse fields
            for item in node.body:
                if isinstance(item, ast.Assign):
                    for target in item.targets:
                        if not isinstance(target, ast.Name):
                            continue
                        field_name = target.id
                        if field_name.startswith("__") or field_name == "Meta":
                            continue

                        val_str = ast.unparse(item.value)
                        if any(
                            val_str.startswith(p)
                            for p in (
                                "models.",
                                "ForeignKey(",
                                "ManyToManyField(",
                                "OneToOneField(",
                            )
                        ):
                            self._parse_django_field(
                                model_name=model_name,
                                field_name=field_name,
                                call_node=item.value,
                                columns=columns,
                                relationships=relationships,
                            )

            model_id = f"{file_path}::{model_name}::{start_line}"
            models.append(
                DatabaseModel(
                    model_id=model_id,
                    model_name=model_name,
                    table_name=actual_table_name,
                    orm_framework="django",
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    columns=tuple(columns),
                    indexes=tuple(indexes),
                    constraints=tuple(constraints),
                    relationships=tuple(relationships),
                    docstring=docstring,
                )
            )

        return models

    def _parse_django_field(
        self,
        model_name: str,
        field_name: str,
        call_node: ast.AST,
        columns: list[SchemaColumn],
        relationships: list[ModelRelationship],
    ) -> None:
        if not isinstance(call_node, ast.Call):
            return

        fn_name = ast.unparse(call_node.func)
        is_pk = False
        is_null = False
        is_uniq = False
        default_v = None

        for kw in call_node.keywords:
            if kw.arg == "primary_key" and isinstance(kw.value, ast.Constant):
                is_pk = bool(kw.value.value)
            elif kw.arg == "null" and isinstance(kw.value, ast.Constant):
                is_null = bool(kw.value.value)
            elif kw.arg == "unique" and isinstance(kw.value, ast.Constant):
                is_uniq = bool(kw.value.value)
            elif kw.arg == "default":
                default_v = ast.unparse(kw.value)

        # Handle relationships
        if any(rel in fn_name for rel in ("ForeignKey", "OneToOneField", "ManyToManyField")):
            target_model = "unknown"
            if call_node.args:
                target_model = ast.unparse(call_node.args[0]).strip("'\"")

            if "ForeignKey" in fn_name:
                rel_type = "many_to_one"
            elif "OneToOneField" in fn_name:
                rel_type = "one_to_one"
                is_uniq = True
            else:
                rel_type = "many_to_many"

            relationships.append(
                ModelRelationship(
                    relationship_name=field_name,
                    source_model=model_name,
                    target_model=target_model,
                    relationship_type=rel_type,
                    foreign_key=f"{field_name}_id" if rel_type != "many_to_many" else None,
                )
            )

            if rel_type != "many_to_many":
                columns.append(
                    SchemaColumn(
                        name=f"{field_name}_id",
                        data_type="ForeignKey",
                        is_primary_key=is_pk,
                        is_nullable=is_null,
                        is_unique=is_uniq,
                        foreign_key_target=target_model,
                    )
                )
            return

        clean_type = fn_name.replace("models.", "")
        columns.append(
            SchemaColumn(
                name=field_name,
                data_type=clean_type,
                is_primary_key=is_pk,
                is_nullable=is_null,
                is_unique=is_uniq,
                default_value=default_v,
            )
        )

    def _parse_django_unique_together(
        self,
        node: ast.AST,
        constraints: list[SchemaConstraint],
    ) -> None:
        if isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                if isinstance(elt, (ast.Tuple, ast.List)):
                    cols = [
                        ast.unparse(c).strip("'\"")
                        for c in elt.elts
                        if isinstance(c, ast.Constant) and isinstance(c.value, str)
                    ]
                    constraints.append(
                        SchemaConstraint(
                            name="uq_" + "_".join(cols),
                            constraint_type="unique",
                            columns=tuple(cols),
                        )
                    )


# ===========================================================================
# Prisma Schema Extractor
# ===========================================================================


class PrismaSchemaExtractor:
    """Extracts models, fields, and relations from schema.prisma files."""

    def extract(self, source_code: str, file_path: str) -> list[DatabaseModel]:
        models: list[DatabaseModel] = []
        lines = source_code.splitlines()

        model_start_re = re.compile(r"^model\s+([A-Za-z0-9_]+)\s*\{")
        current_model: str | None = None
        current_start = 0
        current_cols: list[SchemaColumn] = []
        current_idxs: list[SchemaIndex] = []
        current_constraints: list[SchemaConstraint] = []
        current_rels: list[ModelRelationship] = []
        custom_table_name: str | None = None

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()

            # Ignore comments
            if stripped.startswith("//"):
                continue

            if current_model is None:
                m = model_start_re.match(stripped)
                if m:
                    current_model = m.group(1)
                    current_start = idx
                    current_cols = []
                    current_idxs = []
                    current_constraints = []
                    current_rels = []
                    custom_table_name = None
            else:
                if stripped == "}":
                    actual_table = custom_table_name or current_model
                    model_id = f"{file_path}::{current_model}::{current_start}"
                    models.append(
                        DatabaseModel(
                            model_id=model_id,
                            model_name=current_model,
                            table_name=actual_table,
                            orm_framework="prisma",
                            file_path=file_path,
                            start_line=current_start,
                            end_line=idx,
                            columns=tuple(current_cols),
                            indexes=tuple(current_idxs),
                            constraints=tuple(current_constraints),
                            relationships=tuple(current_rels),
                        )
                    )
                    current_model = None
                elif stripped.startswith("@@map("):
                    map_m = re.search(r'@@map\(["\']([^"\']+)["\']\)', stripped)
                    if map_m:
                        custom_table_name = map_m.group(1)
                elif stripped.startswith("@@index("):
                    idx_m = re.search(r"@@index\(\[([^\]]+)\]", stripped)
                    if idx_m:
                        raw_cols = [c.strip() for c in idx_m.group(1).split(",")]
                        idx_name = f"idx_{current_model}_{'_'.join(raw_cols)}"
                        current_idxs.append(
                            SchemaIndex(
                                name=idx_name,
                                column_names=tuple(raw_cols),
                            )
                        )
                elif stripped.startswith("@@unique("):
                    uq_m = re.search(r"@@unique\(\[([^\]]+)\]", stripped)
                    if uq_m:
                        raw_cols = [c.strip() for c in uq_m.group(1).split(",")]
                        current_constraints.append(
                            SchemaConstraint(
                                name=f"uq_{current_model}_{'_'.join(raw_cols)}",
                                constraint_type="unique",
                                columns=tuple(raw_cols),
                            )
                        )
                else:
                    parts = stripped.split()
                    if len(parts) >= 2:
                        field_name = parts[0]
                        field_type = parts[1]

                        is_pk = "@id" in stripped
                        is_null = field_type.endswith("?")
                        is_uniq = "@unique" in stripped
                        clean_type = field_type.rstrip("?")

                        default_val = _extract_parenthesized_arg(stripped, "@default(")

                        if clean_type.endswith("[]"):
                            target_m = clean_type[:-2]
                            current_rels.append(
                                ModelRelationship(
                                    relationship_name=field_name,
                                    source_model=current_model,
                                    target_model=target_m,
                                    relationship_type="one_to_many",
                                )
                            )
                        elif "@relation(" in stripped:
                            fk_field = None
                            fk_m = re.search(r"fields:\s*\[([^\]]+)\]", stripped)
                            if fk_m:
                                fk_field = fk_m.group(1).strip()
                            current_rels.append(
                                ModelRelationship(
                                    relationship_name=field_name,
                                    source_model=current_model,
                                    target_model=clean_type,
                                    relationship_type="many_to_one",
                                    foreign_key=fk_field,
                                )
                            )
                        elif clean_type not in {
                            "String",
                            "Int",
                            "BigInt",
                            "Float",
                            "Decimal",
                            "Boolean",
                            "DateTime",
                            "Json",
                            "Bytes",
                        }:
                            # Model reference
                            rel_kind = "one_to_one" if not is_null else "many_to_one"
                            current_rels.append(
                                ModelRelationship(
                                    relationship_name=field_name,
                                    source_model=current_model,
                                    target_model=clean_type,
                                    relationship_type=rel_kind,
                                )
                            )
                        else:
                            current_cols.append(
                                SchemaColumn(
                                    name=field_name,
                                    data_type=clean_type,
                                    is_primary_key=is_pk,
                                    is_nullable=is_null,
                                    is_unique=is_uniq,
                                    default_value=default_val,
                                )
                            )

        return models


# ===========================================================================
# TypeORM Schema Extractor
# ===========================================================================


class TypeOrmExtractor:
    """Extracts entities defined using TypeORM decorators."""

    def extract(self, source_code: str, file_path: str) -> list[DatabaseModel]:
        models: list[DatabaseModel] = []

        # Find classes with @Entity()
        entity_re = re.compile(
            r"@Entity\s*\(\s*(?:['\"]([^'\"]+)['\"])?\s*\)"
            r"(?P<decorators>(?:(?!@Entity)[\s\S])*?)"
            r"(?:export\s+)?class\s+([A-Za-z0-9_]+)",
            re.MULTILINE,
        )

        for match in entity_re.finditer(source_code):
            table_name = match.group(1)
            decorators_str = match.group("decorators") or ""
            model_name = match.group(3)
            start_pos = match.start()
            start_line = source_code[:start_pos].count("\n") + 1

            indexes: list[SchemaIndex] = []
            constraints: list[SchemaConstraint] = []

            idx_re = re.compile(r"@Index\s*\(\s*['\"]([^'\"]+)['\"]\s*,\s*\[([^\]]+)\]")
            for im in idx_re.finditer(decorators_str):
                idx_name = im.group(1)
                idx_cols = [c.strip("'\" ") for c in im.group(2).split(",")]
                indexes.append(SchemaIndex(name=idx_name, column_names=tuple(idx_cols)))

            uq_re = re.compile(r"@Unique\s*\(\s*['\"]([^'\"]+)['\"]\s*,\s*\[([^\]]+)\]")
            for um in uq_re.finditer(decorators_str):
                uq_name = um.group(1)
                uq_cols = [c.strip("'\" ") for c in um.group(2).split(",")]
                constraints.append(
                    SchemaConstraint(
                        name=uq_name,
                        constraint_type="unique",
                        columns=tuple(uq_cols),
                    )
                )

            # Match closing brace of class
            brace_pos = source_code.find("{", match.end())
            if brace_pos == -1:
                continue

            end_line = start_line
            depth = 0
            for i in range(brace_pos, len(source_code)):
                if source_code[i] == "{":
                    depth += 1
                elif source_code[i] == "}":
                    depth -= 1
                    if depth == 0:
                        end_line = source_code[:i].count("\n") + 1
                        break

            class_body = source_code[brace_pos:i] if depth == 0 else ""

            columns: list[SchemaColumn] = []
            relationships: list[ModelRelationship] = []

            # Columns: @Column(), @PrimaryGeneratedColumn()
            col_pattern = re.compile(
                r"@(?P<dec>PrimaryGeneratedColumn|PrimaryColumn|Column)\s*\((?P<args>[^)]*)\)"
                r"\s*([A-Za-z0-9_]+)\s*:\s*([^;=]+);",
                re.MULTILINE,
            )
            for cm in col_pattern.finditer(class_body):
                c_dec = cm.group("dec")
                c_args = cm.group("args") or ""
                c_name = cm.group(3)
                c_type = cm.group(4).strip()
                is_pk = "Primary" in c_dec
                is_uniq = "unique: true" in c_args
                is_null = "nullable: true" in c_args or (
                    not is_pk and "nullable: false" not in c_args and not is_uniq
                )
                def_m = re.search(r"default:\s*([^,}]+)", c_args)
                default_val = def_m.group(1).strip() if def_m else None
                columns.append(
                    SchemaColumn(
                        name=c_name,
                        data_type=c_type,
                        is_primary_key=is_pk,
                        is_nullable=is_null,
                        is_unique=is_uniq,
                        default_value=default_val,
                    )
                )

            # Relations: @OneToMany, @ManyToOne
            rel_pattern = re.compile(
                r"@(OneToMany|ManyToOne|OneToOne|ManyToMany)\s*\((?:(?!=>)[\s\S])*=>\s*"
                r"([A-Za-z0-9_]+)[^;\n]*\)\s*(?:[\r\n\s]*)([A-Za-z0-9_]+)\s*:",
                re.MULTILINE,
            )
            for rm in rel_pattern.finditer(class_body):
                r_kind = rm.group(1)
                r_target = rm.group(2)
                r_name = rm.group(3)
                mapping = {
                    "OneToMany": "one_to_many",
                    "ManyToOne": "many_to_one",
                    "OneToOne": "one_to_one",
                    "ManyToMany": "many_to_many",
                }
                relationships.append(
                    ModelRelationship(
                        relationship_name=r_name,
                        source_model=model_name,
                        target_model=r_target,
                        relationship_type=mapping.get(r_kind, "one_to_many"),
                    )
                )

            actual_table = table_name or (
                model_name.lower() + "s"
                if not model_name.lower().endswith("s")
                else model_name.lower()
            )
            model_id = f"{file_path}::{model_name}::{start_line}"
            models.append(
                DatabaseModel(
                    model_id=model_id,
                    model_name=model_name,
                    table_name=actual_table,
                    orm_framework="typeorm",
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    columns=tuple(columns),
                    indexes=tuple(indexes),
                    constraints=tuple(constraints),
                    relationships=tuple(relationships),
                )
            )

        return models


# ===========================================================================
# Drizzle ORM Schema Extractor
# ===========================================================================


class DrizzleOrmExtractor:
    """Extracts tables defined using Drizzle ORM (pgTable, sqliteTable, mysqlTable)."""

    def extract(self, source_code: str, file_path: str) -> list[DatabaseModel]:
        models: list[DatabaseModel] = []

        table_re = re.compile(
            r"(?:export\s+)?const\s+([A-Za-z0-9_]+)\s*=\s*(pgTable|sqliteTable|mysqlTable)\s*\(\s*['\"]([^'\"]+)['\"]\s*,\s*\{",
            re.MULTILINE,
        )

        for match in table_re.finditer(source_code):
            model_name = match.group(1)
            table_name = match.group(3)
            start_pos = match.start()
            start_line = source_code[:start_pos].count("\n") + 1

            brace_idx = match.end() - 1
            depth = 0
            end_line = start_line

            for i in range(brace_idx, len(source_code)):
                if source_code[i] == "{":
                    depth += 1
                elif source_code[i] == "}":
                    depth -= 1
                    if depth == 0:
                        end_line = source_code[:i].count("\n") + 1
                        break

            body = source_code[brace_idx:i] if depth == 0 else ""
            columns: list[SchemaColumn] = []
            relationships: list[ModelRelationship] = []

            # Match column entries: colName: type('col_name').primaryKey().notNull()
            col_re = re.compile(
                r"([A-Za-z0-9_]+)\s*:\s*([A-Za-z0-9_]+)\s*\(\s*(?:['\"]([^'\"]+)['\"])?\s*\)([^,\n}]*)",
            )
            for cm in col_re.finditer(body):
                prop_name = cm.group(1)
                col_type = cm.group(2)
                db_col_name = cm.group(3) or prop_name
                modifiers = cm.group(4) or ""

                is_pk = ".primaryKey()" in modifiers
                is_null = ".notNull()" not in modifiers and not is_pk
                is_uniq = ".unique()" in modifiers
                fk_target = None
                if ".references(" in modifiers:
                    fk_m = re.search(r"\.references\(\s*\(\)\s*=>\s*([^)]+)\)", modifiers)
                    if fk_m:
                        fk_target = fk_m.group(1).strip()
                        target_parts = fk_target.split(".")
                        target_m = target_parts[0]
                        relationships.append(
                            ModelRelationship(
                                relationship_name=prop_name,
                                source_model=model_name,
                                target_model=target_m,
                                relationship_type="many_to_one",
                                foreign_key=db_col_name,
                            )
                        )

                default_val = None
                if ".defaultNow()" in modifiers:
                    default_val = "now()"
                elif ".default(" in modifiers:
                    def_m = re.search(r"\.default\(([^)]+)\)", modifiers)
                    if def_m:
                        default_val = def_m.group(1).strip().strip("'\"")

                columns.append(
                    SchemaColumn(
                        name=db_col_name,
                        data_type=col_type,
                        is_primary_key=is_pk,
                        is_nullable=is_null,
                        is_unique=is_uniq,
                        default_value=default_val,
                        foreign_key_target=fk_target,
                    )
                )

            model_id = f"{file_path}::{model_name}::{start_line}"
            models.append(
                DatabaseModel(
                    model_id=model_id,
                    model_name=model_name,
                    table_name=table_name,
                    orm_framework="drizzle",
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    columns=tuple(columns),
                    relationships=tuple(relationships),
                )
            )

        return models


# ===========================================================================
# Sequelize Schema Extractor
# ===========================================================================


class SequelizeExtractor:
    """Extracts models defined using Sequelize (sequelize.define)."""

    def extract(self, source_code: str, file_path: str) -> list[DatabaseModel]:
        models: list[DatabaseModel] = []

        define_re = re.compile(
            r"(?:const\s+([A-Za-z0-9_]+)\s*=\s*)?sequelize\.define\s*\(\s*['\"]([^'\"]+)['\"]\s*,\s*\{",
            re.MULTILINE,
        )

        for match in define_re.finditer(source_code):
            var_name = match.group(1)
            model_name = match.group(2)
            actual_name = var_name or model_name
            start_pos = match.start()
            start_line = source_code[:start_pos].count("\n") + 1

            brace_idx = match.end() - 1
            depth = 0
            end_line = start_line

            for i in range(brace_idx, len(source_code)):
                if source_code[i] == "{":
                    depth += 1
                elif source_code[i] == "}":
                    depth -= 1
                    if depth == 0:
                        end_line = source_code[:i].count("\n") + 1
                        break

            body = source_code[brace_idx:i] if depth == 0 else ""
            columns: list[SchemaColumn] = []
            relationships: list[ModelRelationship] = []

            # Basic column matching: col: { type: DataTypes.STRING, primaryKey: true, ... }
            col_block_re = re.compile(r"([A-Za-z0-9_]+)\s*:\s*\{([^}]+)\}")
            for cm in col_block_re.finditer(body):
                col_name = cm.group(1)
                col_spec = cm.group(2)
                type_m = re.search(r"type\s*:\s*DataTypes\.([A-Za-z0-9_]+)", col_spec)
                data_type = type_m.group(1) if type_m else "unknown"
                is_pk = "primaryKey: true" in col_spec
                is_null = "allowNull: false" not in col_spec and not is_pk
                is_uniq = "unique: true" in col_spec

                fk_target = None
                m_ref = re.search(
                    r"references\s*:\s*\{\s*model\s*:\s*['\"]([^'\"]+)['\"]\s*,\s*key\s*:\s*['\"]([^'\"]+)['\"]",
                    col_spec,
                )
                if m_ref:
                    t_model = m_ref.group(1)
                    t_key = m_ref.group(2)
                    fk_target = f"{t_model}.{t_key}"
                    relationships.append(
                        ModelRelationship(
                            relationship_name=col_name,
                            source_model=actual_name,
                            target_model=t_model,
                            relationship_type="many_to_one",
                            foreign_key=col_name,
                        )
                    )

                columns.append(
                    SchemaColumn(
                        name=col_name,
                        data_type=data_type,
                        is_primary_key=is_pk,
                        is_nullable=is_null,
                        is_unique=is_uniq,
                        foreign_key_target=fk_target,
                    )
                )

            table_n = (
                actual_name.lower() + "s"
                if not actual_name.lower().endswith("s")
                else actual_name.lower()
            )
            model_id = f"{file_path}::{actual_name}::{start_line}"
            models.append(
                DatabaseModel(
                    model_id=model_id,
                    model_name=actual_name,
                    table_name=table_n,
                    orm_framework="sequelize",
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    columns=tuple(columns),
                    relationships=tuple(relationships),
                )
            )

        return models


# ===========================================================================
# Raw SQL CREATE TABLE Extractor
# ===========================================================================


class RawSqlExtractor:
    """Extracts tables, columns, constraints, and indexes from SQL DDL scripts."""

    def extract(self, source_code: str, file_path: str) -> list[DatabaseModel]:
        models: list[DatabaseModel] = []

        create_re = re.compile(
            r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:[\"`]?(\w+)[\"`]?\.)?[\"`]?(\w+)[\"`]?\s*\(([\s\S]*?)\);",
            re.IGNORECASE,
        )

        for match in create_re.finditer(source_code):
            table_name = match.group(2)
            body = match.group(3)
            start_pos = match.start()
            start_line = source_code[:start_pos].count("\n") + 1
            end_line = source_code[: match.end()].count("\n") + 1

            columns: list[SchemaColumn] = []
            constraints: list[SchemaConstraint] = []
            indexes: list[SchemaIndex] = []
            relationships: list[ModelRelationship] = []

            # Split statements inside CREATE TABLE by commas not inside parentheses
            raw_definitions: list[str] = []
            curr: list[str] = []
            depth = 0
            for ch in body:
                if ch == "(":
                    depth += 1
                    curr.append(ch)
                elif ch == ")":
                    depth -= 1
                    curr.append(ch)
                elif ch == "," and depth == 0:
                    raw_definitions.append("".join(curr).strip())
                    curr = []
                else:
                    curr.append(ch)
            if curr:
                raw_definitions.append("".join(curr).strip())

            for line in raw_definitions:
                line_clean = " ".join(line.split())
                if not line_clean:
                    continue

                line_upper = line_clean.upper()

                # 1. PRIMARY KEY (col1, col2)
                if line_upper.startswith("PRIMARY KEY"):
                    m_pk = re.search(r"PRIMARY\s+KEY\s*\(([^)]+)\)", line_clean, re.I)
                    if m_pk:
                        cols = [c.strip().strip('"`') for c in m_pk.group(1).split(",")]
                        constraints.append(
                            SchemaConstraint(
                                name=f"pk_{table_name}",
                                constraint_type="primary_key",
                                columns=tuple(cols),
                            )
                        )
                # 2. FOREIGN KEY (col) REFERENCES target (target_col)
                elif line_upper.startswith("FOREIGN KEY") or "REFERENCES" in line_upper:
                    m_fk = re.search(
                        r"FOREIGN\s+KEY\s*\(([^)]+)\)\s+REFERENCES\s+(\w+)\s*\(([^)]+)\)",
                        line_clean,
                        re.I,
                    )
                    if m_fk:
                        c_from = m_fk.group(1).strip().strip('"`')
                        t_to = m_fk.group(2).strip()
                        c_to = m_fk.group(3).strip().strip('"`')
                        constraints.append(
                            SchemaConstraint(
                                name=f"fk_{table_name}_{c_from}",
                                constraint_type="foreign_key",
                                columns=(c_from,),
                                details=f"{t_to}.{c_to}",
                            )
                        )
                        relationships.append(
                            ModelRelationship(
                                relationship_name=f"{table_name}_{c_from}",
                                source_model=table_name,
                                target_model=t_to,
                                relationship_type="many_to_one",
                                foreign_key=c_from,
                            )
                        )
                # 3. UNIQUE (col1, col2)
                elif line_upper.startswith("UNIQUE"):
                    m_uq = re.search(
                        r"UNIQUE\s*(?:KEY)?\s*(?:\w+\s*)?\(([^)]+)\)", line_clean, re.I
                    )
                    if m_uq:
                        cols = [c.strip().strip('"`') for c in m_uq.group(1).split(",")]
                        constraints.append(
                            SchemaConstraint(
                                name=f"uq_{table_name}_{'_'.join(cols)}",
                                constraint_type="unique",
                                columns=tuple(cols),
                            )
                        )
                else:
                    # Column definition: name TYPE [MODIFIERS]
                    tokens = line_clean.split()
                    if len(tokens) >= 2:
                        col_name = tokens[0].strip('"`')
                        col_type = tokens[1]
                        is_pk = "PRIMARY KEY" in line_upper
                        is_null = "NOT NULL" not in line_upper and not is_pk
                        is_uniq = "UNIQUE" in line_upper

                        default_val = None
                        m_def = re.search(r"DEFAULT\s+([^,\s]+)", line_clean, re.I)
                        if m_def:
                            default_val = m_def.group(1)

                        fk_target = None
                        m_inline_fk = re.search(
                            r"REFERENCES\s+(\w+)\s*\(([^)]+)\)", line_clean, re.I
                        )
                        if m_inline_fk:
                            t_to = m_inline_fk.group(1).strip()
                            c_to = m_inline_fk.group(2).strip()
                            fk_target = f"{t_to}.{c_to}"
                            relationships.append(
                                ModelRelationship(
                                    relationship_name=f"{table_name}_{col_name}",
                                    source_model=table_name,
                                    target_model=t_to,
                                    relationship_type="many_to_one",
                                    foreign_key=col_name,
                                )
                            )

                        columns.append(
                            SchemaColumn(
                                name=col_name,
                                data_type=col_type,
                                is_primary_key=is_pk,
                                is_nullable=is_null,
                                is_unique=is_uniq,
                                default_value=default_val,
                                foreign_key_target=fk_target,
                            )
                        )

            model_id = f"{file_path}::{table_name}::{start_line}"
            models.append(
                DatabaseModel(
                    model_id=model_id,
                    model_name=table_name,
                    table_name=table_name,
                    orm_framework="raw_sql",
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    columns=tuple(columns),
                    indexes=tuple(indexes),
                    constraints=tuple(constraints),
                    relationships=tuple(relationships),
                )
            )

        # Match standalone CREATE INDEX statements
        idx_re = re.compile(
            r"CREATE\s+(?:UNIQUE\s+)?INDEX\s+(\w+)\s+ON\s+(\w+)\s*\(([^)]+)\);",
            re.IGNORECASE,
        )
        for m in idx_re.finditer(source_code):
            idx_name = m.group(1)
            on_table = m.group(2)
            cols = [c.strip().strip('"`') for c in m.group(3).split(",")]
            for i, model in enumerate(models):
                if model.table_name.lower() == on_table.lower():
                    new_indexes = list(model.indexes) + [
                        SchemaIndex(name=idx_name, column_names=tuple(cols))
                    ]
                    models[i] = replace(model, indexes=tuple(new_indexes))

        return models


# ===========================================================================
# Migration Detector
# ===========================================================================


class MigrationDetector:
    """Detects database migration files across Alembic, Django, Prisma, and SQL scripts."""

    def detect(self, source_code: str, file_path: str) -> MigrationFile | None:
        norm = file_path.replace("\\", "/")

        # 1. Alembic: versions/*.py
        if "/versions/" in norm and norm.endswith(".py"):
            rev_match = re.search(r"revision\s*(?::\s*str)?\s*=\s*['\"]([^'\"]+)['\"]", source_code)
            revises_match = re.search(
                r"down_revision\s*(?::\s*(?:str|None))?\s*=\s*(?:['\"]([^'\"]+)['\"]|None)",
                source_code,
            )
            rev_id = rev_match.group(1) if rev_match else posixpath.basename(norm)
            depends = (revises_match.group(1),) if revises_match and revises_match.group(1) else ()
            return MigrationFile(
                migration_id=f"alembic::{rev_id}",
                file_path=norm,
                orm_framework="alembic",
                version_or_name=rev_id,
                depends_on=depends,
            )

        # 2. Django: */migrations/0001_initial.py
        if "/migrations/" in norm and norm.endswith(".py") and not norm.endswith("__init__.py"):
            base = posixpath.splitext(posixpath.basename(norm))[0]
            deps: list[str] = []
            for m in re.finditer(
                r"\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"]([^'\"]+)['\"]\s*\)", source_code
            ):
                deps.append(f"{m.group(1)}.{m.group(2)}")
            return MigrationFile(
                migration_id=f"django::{base}",
                file_path=norm,
                orm_framework="django",
                version_or_name=base,
                depends_on=tuple(deps),
            )

        # 3. Prisma: prisma/migrations/*/*.sql
        if "prisma/migrations/" in norm and norm.endswith(".sql"):
            parts = norm.split("/")
            folder_name = parts[-2] if len(parts) >= 2 else "migration"
            return MigrationFile(
                migration_id=f"prisma::{folder_name}",
                file_path=norm,
                orm_framework="prisma",
                version_or_name=folder_name,
            )

        # 4. Raw SQL migrations: migrations/*.sql or db/migrate/*.sql
        if ("migrations/" in norm or "migrate/" in norm) and norm.endswith(".sql"):
            base = posixpath.splitext(posixpath.basename(norm))[0]
            order_idx = 0
            m_ord = re.match(r"^(\d+)", base)
            if m_ord:
                order_idx = int(m_ord.group(1))
            return MigrationFile(
                migration_id=f"sql::{base}",
                file_path=norm,
                orm_framework="raw_sql",
                version_or_name=base,
                order_index=order_idx,
            )

        return None


# ===========================================================================
# Unified Database Schema Extractor Dispatcher
# ===========================================================================


class DatabaseSchemaExtractor:
    """Unified multi-framework database schema and migration extractor."""

    def __init__(self) -> None:
        self.sqlalchemy_extractor = SqlAlchemyExtractor()
        self.django_extractor = DjangoOrmExtractor()
        self.prisma_extractor = PrismaSchemaExtractor()
        self.typeorm_extractor = TypeOrmExtractor()
        self.drizzle_extractor = DrizzleOrmExtractor()
        self.sequelize_extractor = SequelizeExtractor()
        self.raw_sql_extractor = RawSqlExtractor()
        self.migration_detector = MigrationDetector()

    def extract(
        self,
        source_code: str,
        file_path: str,
    ) -> tuple[list[DatabaseModel], list[MigrationFile]]:
        if not source_code or not file_path:
            return [], []

        norm_path = file_path.replace("\\", "/").lower()
        _, ext = posixpath.splitext(norm_path)

        models: list[DatabaseModel] = []
        migration = self.migration_detector.detect(source_code, file_path)
        migrations = [migration] if migration else []

        if ext == ".py":
            # Python models: Try SQLAlchemy then Django
            models.extend(self.sqlalchemy_extractor.extract(source_code, file_path))
            models.extend(self.django_extractor.extract(source_code, file_path))
        elif ext == ".prisma":
            models.extend(self.prisma_extractor.extract(source_code, file_path))
        elif ext in {".ts", ".tsx", ".js", ".jsx"}:
            models.extend(self.typeorm_extractor.extract(source_code, file_path))
            models.extend(self.drizzle_extractor.extract(source_code, file_path))
            models.extend(self.sequelize_extractor.extract(source_code, file_path))
        elif ext == ".sql":
            models.extend(self.raw_sql_extractor.extract(source_code, file_path))

        return models, migrations

        if ext == ".py":
            # Python models: Try SQLAlchemy then Django
            models.extend(self.sqlalchemy_extractor.extract(source_code, file_path))
            models.extend(self.django_extractor.extract(source_code, file_path))
        elif ext == ".prisma":
            models.extend(self.prisma_extractor.extract(source_code, file_path))
        elif ext in {".ts", ".tsx", ".js", ".jsx"}:
            models.extend(self.typeorm_extractor.extract(source_code, file_path))
            models.extend(self.drizzle_extractor.extract(source_code, file_path))
            models.extend(self.sequelize_extractor.extract(source_code, file_path))
        elif ext == ".sql":
            models.extend(self.raw_sql_extractor.extract(source_code, file_path))

        return models, migration
