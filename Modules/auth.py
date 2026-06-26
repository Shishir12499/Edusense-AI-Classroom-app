"""Small CSV-backed authentication layer for the EduSense prototype."""

from __future__ import annotations

import csv
import hashlib
import hmac
import secrets
from datetime import datetime
from pathlib import Path

import pandas as pd

from Modules.attendence import DATABASE_DIR, load_students, register_student


USERS_FILE = DATABASE_DIR / "Users.csv"
USER_COLUMNS = [
    "user_id", "name", "email", "role", "password_hash", "student_id", "created_at"
]
DEMO_USERS = [
    ("teacher-demo", "Dr. Meera Sharma", "teacher@edusense.edu", "Teacher", "teach123", ""),
    ("parent-demo", "Rajesh Kumar", "parent@edusense.edu", "Parent", "parent123", ""),
]


def _password_hash(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 210_000)
    return f"{salt}${digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt, expected = stored.split("$", 1)
    except ValueError:
        return False
    actual = _password_hash(password, salt).split("$", 1)[1]
    return hmac.compare_digest(actual, expected)


def _append_user(path: Path, row: dict[str, str]) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=USER_COLUMNS).writerow(row)


def initialize_auth(database_dir: Path | str = DATABASE_DIR) -> None:
    """Create user storage and keep the labelled demo credentials usable."""
    database_dir = Path(database_dir)
    path = database_dir / "Users.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        with path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(USER_COLUMNS)

    users = load_users(database_dir)
    changed = False
    for user_id, name, email, role, password, student_id in DEMO_USERS:
        matches = users["email"].str.casefold().eq(email.casefold())
        if not matches.any():
            users.loc[len(users)] = {
                "user_id": user_id,
                "name": name,
                "email": email,
                "role": role,
                "password_hash": _password_hash(password),
                "student_id": student_id,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            changed = True
            continue

        # Demo credentials are printed on the login screen, so repair an old or
        # partially edited seed row instead of leaving the advertised login stale.
        index = users.index[matches][0]
        stored_hash = str(users.at[index, "password_hash"])
        expected_values = {
            "user_id": user_id,
            "name": name,
            "email": email,
            "role": role,
            "student_id": student_id,
        }
        for column, value in expected_values.items():
            if str(users.at[index, column]) != value:
                users.at[index, column] = value
                changed = True
        if not _verify_password(password, stored_hash):
            users.at[index, "password_hash"] = _password_hash(password)
            changed = True

    if changed:
        users.to_csv(path, index=False, columns=USER_COLUMNS)


def load_users(database_dir: Path | str = DATABASE_DIR) -> pd.DataFrame:
    path = Path(database_dir) / "Users.csv"
    if not path.exists() or path.stat().st_size == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(USER_COLUMNS)
    return pd.read_csv(path, dtype=str).fillna("")[USER_COLUMNS]


def authenticate(
    email: str,
    password: str,
    role: str,
    database_dir: Path | str = DATABASE_DIR,
) -> dict[str, str] | None:
    users = load_users(database_dir)
    match = users[
        users["email"].str.casefold().eq(email.strip().casefold())
        & users["role"].str.casefold().eq(role.strip().casefold())
    ]
    if match.empty or not _verify_password(password, str(match.iloc[0]["password_hash"])):
        return None
    return {key: str(value) for key, value in match.iloc[0].items() if key != "password_hash"}


def register_account(
    name: str,
    email: str,
    password: str,
    role: str,
    student_id: str = "",
    class_name: str = "",
    database_dir: Path | str = DATABASE_DIR,
) -> dict[str, str]:
    """Register a student, teacher, or parent with role-specific validation."""
    name, email, role, student_id, class_name = (
        name.strip(),
        email.strip().lower(),
        role.strip().title(),
        student_id.strip(),
        class_name.strip(),
    )
    if role not in {"Student", "Teacher", "Parent"}:
        raise ValueError("Choose a valid account type.")
    if not all((name, email, password)):
        raise ValueError("Please complete every required field.")
    if "@" not in email:
        raise ValueError("Enter a valid email address.")
    if len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")
    users = load_users(database_dir)
    if email.casefold() in users["email"].str.casefold().values:
        raise ValueError("An account with this email already exists.")

    students = load_students(database_dir)
    if role == "Student":
        if not student_id or not class_name:
            raise ValueError("Enter your Student ID and class / section.")
        existing_student = students[
            students["student_id"].str.casefold().eq(student_id.casefold())
        ]
        student_users = users[users["role"].str.casefold().eq("student")]
        if student_id.casefold() in student_users["student_id"].str.casefold().values:
            raise ValueError("This Student ID already has a student account.")
        if existing_student.empty:
            register_student(student_id, name, class_name, database_dir)
    elif role == "Parent":
        if not student_id:
            raise ValueError("Enter the Student ID of the learner you want to link.")
        if not students["student_id"].str.casefold().eq(student_id.casefold()).any():
            raise ValueError(
                "We couldn't find that Student ID. Ask the institution to add the learner first."
            )
    else:
        student_id = ""

    row = {
        "user_id": f"{role.lower()}-{secrets.token_hex(5)}",
        "name": name,
        "email": email,
        "role": role,
        "password_hash": _password_hash(password),
        "student_id": student_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    _append_user(Path(database_dir) / "Users.csv", row)
    return {key: value for key, value in row.items() if key != "password_hash"}


def register_student_account(
    name: str, email: str, password: str, student_id: str, class_name: str
) -> dict[str, str]:
    """Backward-compatible student registration helper."""
    return register_account(name, email, password, "Student", student_id, class_name)
