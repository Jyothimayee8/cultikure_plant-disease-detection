"""
create_admin.py — One-time script to create an admin user
==========================================================
Run once after setting up the database:

    python create_admin.py

The script prompts for username, email, and password,
then creates a user with is_admin=True.
"""

import getpass
from app import app, db
from models import User


def main():
    print("=== CultiKure — Create Admin User ===\n")
    username = input("Admin username: ").strip()
    email    = input("Admin email:    ").strip().lower()
    password = getpass.getpass("Admin password (min 8 chars): ")

    if not username or not email or not password:
        print("ERROR: All fields are required.")
        return

    if len(password) < 8:
        print("ERROR: Password must be at least 8 characters.")
        return

    with app.app_context():
        if User.query.filter_by(email=email).first():
            print(f"ERROR: A user with email '{email}' already exists.")
            return
        if User.query.filter_by(username=username).first():
            print(f"ERROR: Username '{username}' is already taken.")
            return

        admin = User(username=username, email=email, is_admin=True)
        admin.set_password(password)
        db.session.add(admin)
        db.session.commit()
        print(f"\n✅ Admin user '{username}' created successfully!")
        print("   Visit /admin/messages after logging in.")


if __name__ == "__main__":
    main()
