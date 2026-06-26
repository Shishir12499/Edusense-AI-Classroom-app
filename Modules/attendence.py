import os
from datetime import datetime
from pathlib import Path

import pandas as pd

DATABASE_DIR = Path("Database")
STUDENT_FILE = DATABASE_DIR / "Students.csv"
ATTENDANCE_FILE = DATABASE_DIR / "Attendence.csv"
ATTENDANCE_COLUMNS = ["student_id", "name", "status", "date", "time"]

STUDENT_COLUMNS = [
    "student_id",
    "name",
    "roll",
    "course",
    "branch",
    "semester",
    "date_of_birth",
    "gender",
    "email",
    "phone",
    "father_name",
    "mother_name",
    "parent_phone",
    "address",
    "blood_group",
    "admission_date",
]


def load_students(database_dir=DATABASE_DIR):
    student_file = Path(database_dir) / "Students.csv"

    if not student_file.exists():
        return pd.DataFrame(columns=STUDENT_COLUMNS)

    students = pd.read_csv(student_file, dtype=str).fillna("")

    for column in STUDENT_COLUMNS:
        if column not in students.columns:
            students[column] = ""

    return students[STUDENT_COLUMNS]


def next_student_id():
    students = load_students()

    if students.empty:
        return "1"

    ids = pd.to_numeric(students["student_id"], errors="coerce").dropna()
    if ids.empty:
        return "1"

    return str(int(ids.max()) + 1)


def register_student(student_details, name=None, class_name=None, database_dir=DATABASE_DIR):
    if not isinstance(student_details, dict):
        student_details = {
            "student_id": str(student_details).strip(),
            "name": str(name or "").strip(),
            "roll": str(student_details).strip(),
            "course": str(class_name or "").strip(),
            "branch": "",
            "semester": "",
            "date_of_birth": "",
            "gender": "",
            "email": "",
            "phone": "",
            "father_name": "",
            "mother_name": "",
            "parent_phone": "",
            "address": "",
            "blood_group": "",
            "admission_date": datetime.now().strftime("%Y-%m-%d"),
        }

    students = load_students(database_dir)

    roll = str(student_details["roll"]).strip()
    phone = str(student_details["phone"]).strip()
    parent_phone = str(student_details["parent_phone"]).strip()

    if not student_details["name"].strip():
        return False, "Student name is required"

    if not roll:
        return False, "Roll number is required"

    if roll in students["roll"].astype(str).str.strip().tolist():
        return False, "This roll number is already registered"

    if phone and (not phone.isdigit() or len(phone) < 10):
        return False, "Student phone number must contain at least 10 digits"

    if parent_phone and (not parent_phone.isdigit() or len(parent_phone) < 10):
        return False, "Parent phone number must contain at least 10 digits"

    new_student = {column: "" for column in STUDENT_COLUMNS}
    new_student.update(student_details)
    if not new_student["student_id"]:
        new_student["student_id"] = next_student_id()

    final = pd.concat([students, pd.DataFrame([new_student])], ignore_index=True)
    student_file = Path(database_dir) / "Students.csv"
    student_file.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(student_file, index=False)

    return True, f"{new_student['name']} registered successfully with Student ID {new_student['student_id']}"


def remove_student(student_id, database_dir=DATABASE_DIR):
    students = load_students(database_dir)
    student_id = str(student_id).strip()

    if students.empty:
        return False, "No students are registered"

    matching_students = students[students["student_id"].astype(str) == student_id]
    if matching_students.empty:
        return False, "Student not found"

    student_name = matching_students.iloc[0]["name"]
    updated_students = students[students["student_id"].astype(str) != student_id]
    student_file = Path(database_dir) / "Students.csv"
    updated_students.to_csv(student_file, index=False)

    return True, f"{student_name} removed successfully"


def mark_attendance(student_id, database_dir=DATABASE_DIR, allow_duplicate=False):
    students = load_students(database_dir)
    student = students[students["student_id"].astype(str) == str(student_id)]

    if student.empty:
        return False, "Student not found"

    name = student.iloc[0]["name"]
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    attendance_file = Path(database_dir) / "Attendence.csv"

    new_row = pd.DataFrame([{
        "student_id": student_id,
        "name": name,
        "status": "Present",
        "date": today,
        "time": now.strftime("%H:%M:%S")
    }])

    if attendance_file.exists():
        old = pd.read_csv(attendance_file, dtype=str).fillna("")
        for column in ATTENDANCE_COLUMNS:
            if column not in old.columns:
                old[column] = ""

        already_marked = old[
            (old["student_id"].astype(str) == str(student_id))
            & (old["date"].astype(str) == today)
            & (old["status"].astype(str).str.casefold() == "present")
        ]
        if not allow_duplicate and not already_marked.empty:
            return False, f"{name} is already marked Present today"

        final = pd.concat([old, new_row], ignore_index=True)
    else:
        final = new_row

    attendance_file.parent.mkdir(parents=True, exist_ok=True)
    final[ATTENDANCE_COLUMNS].to_csv(attendance_file, index=False)
    return True, f"{name} marked Present successfully"
