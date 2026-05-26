"""
models.py — CultiKure Database Models
======================================
SQLAlchemy ORM models for PostgreSQL.
Tables: users, contact_messages
"""

from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt

db     = SQLAlchemy()
bcrypt = Bcrypt()


class User(db.Model):
    __tablename__ = "users"

    id              = db.Column(db.Integer, primary_key=True)
    username        = db.Column(db.String(80),  unique=True,  nullable=False)
    email           = db.Column(db.String(150), unique=True,  nullable=False)
    password_hash   = db.Column(db.String(255), nullable=False)
    is_admin        = db.Column(db.Boolean, default=False, nullable=False)
    created_at      = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationship: one user → many messages
    messages        = db.relationship("ContactMessage", backref="sender", lazy=True)

    # ── Password helpers ──────────────────────────────────────────────────────
    def set_password(self, raw_password: str) -> None:
        """Hash and store the password."""
        self.password_hash = bcrypt.generate_password_hash(raw_password).decode("utf-8")

    def check_password(self, raw_password: str) -> bool:
        """Return True if raw_password matches the stored hash."""
        return bcrypt.check_password_hash(self.password_hash, raw_password)

    # ── Flask-Login interface ─────────────────────────────────────────────────
    @property
    def is_active(self):
        return True

    @property
    def is_authenticated(self):
        return True

    @property
    def is_anonymous(self):
        return False

    def get_id(self):
        return str(self.id)

    def __repr__(self):
        return f"<User {self.username!r}>"


class ContactMessage(db.Model):
    __tablename__ = "contact_messages"

    id          = db.Column(db.Integer, primary_key=True)
    name        = db.Column(db.String(120), nullable=False)
    email       = db.Column(db.String(150), nullable=False)
    subject     = db.Column(db.String(200), nullable=False)
    message     = db.Column(db.Text,        nullable=False)
    is_read     = db.Column(db.Boolean, default=False, nullable=False)
    sent_at     = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    # Optional: link to a registered user (NULL for guests)
    user_id     = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)

    def __repr__(self):
        return f"<ContactMessage from={self.email!r} subject={self.subject!r}>"
