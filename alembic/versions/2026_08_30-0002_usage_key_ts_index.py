"""Índice compuesto (key_id, ts) para las consultas de gasto mensual.

Revision ID: 0002
Revises: 0001
Create Date: 2026-08-30

"""
from __future__ import annotations

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_usage_key_ts", "usage", ["key_id", "ts"])


def downgrade() -> None:
    op.drop_index("ix_usage_key_ts", table_name="usage")
