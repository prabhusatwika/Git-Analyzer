from __future__ import annotations

from app.services.architecture.database_schema_extractor import (
    DatabaseSchemaExtractor,
    DjangoOrmExtractor,
    DrizzleOrmExtractor,
    MigrationDetector,
    PrismaSchemaExtractor,
    RawSqlExtractor,
    SequelizeExtractor,
    SqlAlchemyExtractor,
    TypeOrmExtractor,
)


def test_sqlalchemy_extraction():
    code = """
from sqlalchemy import Column, Integer, String, ForeignKey, UniqueConstraint, Index
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass

class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("email", "username", name="uq_email_username"),
        Index("idx_users_email", "email"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    email: Mapped[str] = mapped_column(String(120), nullable=False)
    role_id: Mapped[int] = mapped_column(ForeignKey("roles.id"))

    role: Mapped["Role"] = relationship("Role", back_populates="users")
    posts: Mapped[list["Post"]] = relationship("Post", back_populates="author")

class Role(Base):
    id = Column(Integer, primary_key=True)
    name = Column(String(50), nullable=False, unique=True)
"""
    extractor = SqlAlchemyExtractor()
    models = extractor.extract(code, "app/models/user.py")

    assert len(models) == 2
    by_name = {m.model_name: m for m in models}

    # 1. User Model
    user_m = by_name["User"]
    assert user_m.table_name == "users"
    assert user_m.orm_framework == "sqlalchemy"
    assert len(user_m.columns) == 4

    col_map = {c.name: c for c in user_m.columns}
    assert col_map["id"].is_primary_key
    assert col_map["username"].is_unique
    assert not col_map["username"].is_nullable
    assert col_map["role_id"].foreign_key_target == "roles.id"

    assert len(user_m.indexes) == 1
    assert user_m.indexes[0].name == "idx_users_email"
    assert user_m.indexes[0].column_names == ("email",)

    assert len(user_m.constraints) == 1
    assert user_m.constraints[0].name == "uq_email_username"
    assert user_m.constraints[0].columns == ("email", "username")

    assert len(user_m.relationships) == 2
    rel_map = {r.relationship_name: r for r in user_m.relationships}
    assert rel_map["role"].target_model == "Role"
    assert rel_map["posts"].relationship_type == "one_to_many"

    # 2. Role Model
    role_m = by_name["Role"]
    assert role_m.table_name == "roles"
    r_cols = {c.name: c for c in role_m.columns}
    assert r_cols["id"].is_primary_key
    assert r_cols["name"].is_unique


def test_django_orm_extraction():
    code = """
from django.db import models

class Article(models.Model):
    title = models.CharField(max_length=200)
    slug = models.SlugField(unique=True)
    content = models.TextField(null=True)
    author = models.ForeignKey("Author", on_delete=models.CASCADE)
    tags = models.ManyToManyField("Tag")
    metadata = models.OneToOneField("ArticleMetadata", on_delete=models.CASCADE)

    class Meta:
        db_table = "blog_articles"
        unique_together = (("title", "slug"),)
"""
    extractor = DjangoOrmExtractor()
    models = extractor.extract(code, "blog/models.py")

    assert len(models) == 1
    art = models[0]
    assert art.model_name == "Article"
    assert art.table_name == "blog_articles"
    assert art.orm_framework == "django"

    col_map = {c.name: c for c in art.columns}
    assert "title" in col_map
    assert col_map["slug"].is_unique
    assert col_map["content"].is_nullable
    assert col_map["author_id"].foreign_key_target == "Author"

    rel_map = {r.relationship_name: r for r in art.relationships}
    assert rel_map["author"].relationship_type == "many_to_one"
    assert rel_map["author"].target_model == "Author"
    assert rel_map["tags"].relationship_type == "many_to_many"
    assert rel_map["metadata"].relationship_type == "one_to_one"

    assert len(art.constraints) == 1
    assert art.constraints[0].constraint_type == "unique"
    assert art.constraints[0].columns == ("title", "slug")


def test_prisma_schema_extraction():
    schema = """
datasource db {
  provider = "postgresql"
  url      = env("DATABASE_URL")
}

model Account {
  id        Int      @id @default(autoincrement())
  email     String   @unique
  username  String?
  createdAt DateTime @default(now())
  profile   Profile?
  posts     Post[]

  @@unique([username, email])
  @@index([createdAt])
  @@map("accounts")
}

model Post {
  id        Int     @id @default(autoincrement())
  title     String
  authorId  Int
  author    Account @relation(fields: [authorId], references: [id])
}
"""
    extractor = PrismaSchemaExtractor()
    models = extractor.extract(schema, "prisma/schema.prisma")

    assert len(models) == 2
    by_name = {m.model_name: m for m in models}

    acc = by_name["Account"]
    assert acc.table_name == "accounts"
    assert acc.orm_framework == "prisma"

    col_map = {c.name: c for c in acc.columns}
    assert col_map["id"].is_primary_key
    assert col_map["id"].default_value == "autoincrement()"
    assert col_map["email"].is_unique
    assert col_map["username"].is_nullable
    assert col_map["createdAt"].default_value == "now()"

    assert len(acc.indexes) == 1
    assert acc.indexes[0].column_names == ("createdAt",)

    assert len(acc.constraints) == 1
    assert acc.constraints[0].columns == ("username", "email")

    rel_map = {r.relationship_name: r for r in acc.relationships}
    assert rel_map["posts"].relationship_type == "one_to_many"
    assert rel_map["profile"].target_model == "Profile"

    post = by_name["Post"]
    p_rels = {r.relationship_name: r for r in post.relationships}
    assert p_rels["author"].target_model == "Account"


def test_typeorm_extraction():
    code = """
import {
    Entity, PrimaryGeneratedColumn, Column, ManyToOne, OneToMany, Index, Unique
} from 'typeorm';
import { Photo } from './Photo';

@Entity('users')
@Index('idx_user_email', ['email'])
@Unique('uq_user_username', ['username'])
export class User {
    @PrimaryGeneratedColumn()
    id: number;

    @Column({ unique: true })
    email: string;

    @Column({ nullable: true, default: 'active' })
    status: string;

    @OneToMany(() => Photo, (photo) => photo.user)
    photos: Photo[];
}

@Entity()
export class Photo {
    @PrimaryGeneratedColumn('uuid')
    id: string;

    @Column()
    url: string;

    @ManyToOne(() => User, (user) => user.photos)
    user: User;
}
"""
    extractor = TypeOrmExtractor()
    models = extractor.extract(code, "src/entity/User.ts")

    assert len(models) == 2
    by_name = {m.model_name: m for m in models}

    u = by_name["User"]
    assert u.table_name == "users"
    assert u.orm_framework == "typeorm"

    col_map = {c.name: c for c in u.columns}
    assert col_map["id"].is_primary_key
    assert col_map["email"].is_unique
    assert col_map["status"].is_nullable
    assert col_map["status"].default_value == "'active'"

    assert len(u.indexes) == 1
    assert u.indexes[0].name == "idx_user_email"
    assert u.indexes[0].column_names == ("email",)

    assert len(u.constraints) == 1
    assert u.constraints[0].name == "uq_user_username"
    assert u.constraints[0].columns == ("username",)

    rel_map = {r.relationship_name: r for r in u.relationships}
    assert rel_map["photos"].relationship_type == "one_to_many"
    assert rel_map["photos"].target_model == "Photo"

    ph = by_name["Photo"]
    assert ph.table_name == "photos"
    p_rels = {r.relationship_name: r for r in ph.relationships}
    assert p_rels["user"].relationship_type == "many_to_one"
    assert p_rels["user"].target_model == "User"


def test_drizzle_orm_extraction():
    code = """
import { pgTable, serial, text, integer, timestamp, uniqueIndex } from 'drizzle-orm/pg-core';

export const tenants = pgTable('tenants', {
    id: serial('id').primaryKey(),
    name: text('name').notNull(),
});

export const members = pgTable('members', {
    id: serial('id').primaryKey(),
    tenantId: integer('tenant_id').references(() => tenants.id),
    email: text('email').unique().notNull(),
    joinedAt: timestamp('joined_at').defaultNow(),
});
"""
    extractor = DrizzleOrmExtractor()
    models = extractor.extract(code, "src/db/schema.ts")

    assert len(models) == 2
    by_name = {m.model_name: m for m in models}

    t = by_name["tenants"]
    assert t.table_name == "tenants"
    assert t.orm_framework == "drizzle"
    t_cols = {c.name: c for c in t.columns}
    assert t_cols["id"].is_primary_key
    assert not t_cols["name"].is_nullable

    m = by_name["members"]
    assert m.table_name == "members"
    m_cols = {c.name: c for c in m.columns}
    assert m_cols["id"].is_primary_key
    assert m_cols["email"].is_unique
    assert not m_cols["email"].is_nullable
    assert m_cols["tenant_id"].foreign_key_target == "tenants.id"
    assert m_cols["joined_at"].default_value == "now()"

    assert len(m.relationships) == 1
    assert m.relationships[0].target_model == "tenants"
    assert m.relationships[0].foreign_key == "tenant_id"


def test_sequelize_extraction():
    code = """
const { DataTypes } = require('sequelize');

const Project = sequelize.define('Project', {
    id: {
        type: DataTypes.INTEGER,
        primaryKey: true,
        autoIncrement: true,
    },
    title: {
        type: DataTypes.STRING,
        allowNull: false,
    },
    code: {
        type: DataTypes.STRING,
        unique: true,
    },
    clientId: {
        type: DataTypes.INTEGER,
        references: {
            model: 'Clients',
            key: 'id',
        },
    },
});
"""
    extractor = SequelizeExtractor()
    models = extractor.extract(code, "models/project.js")

    assert len(models) == 1
    p = models[0]
    assert p.model_name == "Project"
    assert p.table_name == "projects"
    assert p.orm_framework == "sequelize"

    col_map = {c.name: c for c in p.columns}
    assert col_map["id"].is_primary_key
    assert not col_map["title"].is_nullable
    assert col_map["code"].is_unique
    assert col_map["clientId"].foreign_key_target == "Clients.id"

    assert len(p.relationships) == 1
    assert p.relationships[0].target_model == "Clients"


def test_raw_sql_extraction():
    sql = """
CREATE TABLE departments (
    id INT PRIMARY KEY,
    name VARCHAR(100) NOT NULL UNIQUE
);

CREATE TABLE employees (
    id INT PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(150) NOT NULL,
    salary NUMERIC(10, 2) DEFAULT 0.00,
    dept_id INT,
    CONSTRAINT fk_dept FOREIGN KEY (dept_id) REFERENCES departments(id),
    UNIQUE (email)
);

CREATE INDEX idx_emp_name ON employees(name);
"""
    extractor = RawSqlExtractor()
    models = extractor.extract(sql, "migrations/001_initial.sql")

    assert len(models) == 2
    by_table = {m.table_name: m for m in models}

    dept = by_table["departments"]
    assert dept.orm_framework == "raw_sql"
    assert dept.columns[0].name == "id"
    assert dept.columns[0].is_primary_key
    assert dept.columns[1].name == "name"
    assert dept.columns[1].is_unique

    emp = by_table["employees"]
    col_map = {c.name: c for c in emp.columns}
    assert col_map["id"].is_primary_key
    assert not col_map["name"].is_nullable
    assert col_map["salary"].default_value == "0.00"

    assert len(emp.constraints) >= 2
    c_types = {c.constraint_type for c in emp.constraints}
    assert "foreign_key" in c_types
    assert "unique" in c_types

    assert len(emp.relationships) == 1
    assert emp.relationships[0].target_model == "departments"

    assert len(emp.indexes) == 1
    assert emp.indexes[0].name == "idx_emp_name"
    assert emp.indexes[0].column_names == ("name",)


def test_migration_detector():
    detector = MigrationDetector()

    # 1. Alembic
    alembic_code = """
\"\"\"add users table\"\"\"
revision = 'a1b2c3d4'
down_revision = 'e5f6g7h8'
branch_labels = None
depends_on = None
"""
    mig1 = detector.detect(alembic_code, "alembic/versions/a1b2c3d4_add_users.py")
    assert mig1 is not None
    assert mig1.orm_framework == "alembic"
    assert mig1.version_or_name == "a1b2c3d4"
    assert mig1.depends_on == ("e5f6g7h8",)

    # 2. Django
    django_code = """
from django.db import migrations, models

class Migration(migrations.Migration):
    dependencies = [
        ('auth', '0012_alter_user_first_name_max_length'),
    ]
    operations = []
"""
    mig2 = detector.detect(django_code, "users/migrations/0002_custom_fields.py")
    assert mig2 is not None
    assert mig2.orm_framework == "django"
    assert mig2.version_or_name == "0002_custom_fields"
    assert "auth.0012_alter_user_first_name_max_length" in mig2.depends_on

    # 3. Prisma
    prisma_sql = "-- AlterTable\nALTER TABLE \"User\" ADD COLUMN \"role\" TEXT;"
    mig3 = detector.detect(prisma_sql, "prisma/migrations/20231010120000_add_role/migration.sql")
    assert mig3 is not None
    assert mig3.orm_framework == "prisma"
    assert mig3.version_or_name == "20231010120000_add_role"

    # 4. Raw SQL
    mig4 = detector.detect(prisma_sql, "db/migrations/003_add_index.sql")
    assert mig4 is not None
    assert mig4.orm_framework == "raw_sql"
    assert mig4.order_index == 3


def test_unified_dispatcher():
    dispatcher = DatabaseSchemaExtractor()
    py_code = """
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    pass

class Customer(Base):
    __tablename__ = "customers"
    id: Mapped[int] = mapped_column(primary_key=True)
"""
    models, migrations = dispatcher.extract(py_code, "app/models/customer.py")
    assert len(models) == 1
    assert models[0].model_name == "Customer"
    assert len(migrations) == 0
