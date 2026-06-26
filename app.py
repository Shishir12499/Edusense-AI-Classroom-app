import streamlit as st
import cv2
import pandas as pd
import plotly.express as px
from datetime import date
from urllib.parse import quote

from Modules.attendance import load_students, mark_attendance, register_student, remove_student
from Modules.Detection import detect_frame
from Modules.face_recognition_attendance import (
    ENCODINGS_FILE,
    STUDENT_IMAGES_DIR,
    build_face_encodings,
    has_student_encoding,
    mark_recognized_attendance,
    recognize_faces,
    save_student_image,
    uploaded_image_has_face,
)
from Modules.analytics import attendance_data, alert_data, total_attendance, total_alerts

st.set_page_config(
    page_title="EduSense AI",
    page_icon="🎓",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@500;600;700;800&display=swap');

.stApp {
    background: #080b10;
    color: #f8fafc;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 4.8rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: #10151f;
    border-right: 1px solid #252b38;
}

section[data-testid="stSidebar"] > div {
    padding-top: 5.2rem;
}

div[data-testid="stSidebarContent"] {
    padding-left: 1.4rem;
    padding-right: 1.4rem;
}

.sidebar-eyebrow {
    color: #91b5ff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: .06em;
    text-transform: uppercase;
    margin-bottom: .35rem;
}

.sidebar-title {
    font-size: 28px;
    line-height: 1.05;
    font-weight: 900;
    background: linear-gradient(90deg, #5d91ff, #c65cff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 1.35rem;
}

.side-action {
    height: 52px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    margin: 12px 0;
    text-decoration: none !important;
    transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
}

.side-action:hover {
    transform: translateY(-1px);
    text-decoration: none !important;
    box-shadow: 0 14px 30px rgba(0, 0, 0, .28);
}

.side-action.primary {
    color: #ffffff;
    background: linear-gradient(90deg, #5590ff, #bd42f5);
}

.side-action.warning {
    color: #101010;
    background: #ffd437;
}

.side-action.dark {
    color: #f8fafc;
    background: #222632;
    border: 1px solid #41485a;
}

.sidebar-divider {
    height: 1px;
    background: #2a3140;
    margin: 24px 0 16px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    display: flex;
    flex-direction: column;
    gap: 4px;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"] {
    min-height: 30px;
    padding: 3px 0;
    border-radius: 8px;
    transition: background .16s ease;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {
    background: rgba(255, 255, 255, .04);
}

section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {
    border-color: #3c4354 !important;
    background: #262b37 !important;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child div {
    background: #ff4d55 !important;
}

.nav-link {
    min-height: 44px;
    border-radius: 8px;
    display: flex;
    align-items: center;
    padding: 0 14px;
    margin: 8px 0;
    font-size: 15px;
    font-weight: 800;
    color: #f8fafc !important;
    text-decoration: none !important;
    border: 1px solid #343b4b;
    background: #222632;
    transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
}

.nav-link:hover {
    transform: translateY(-1px);
    border-color: #59657d;
    box-shadow: 0 12px 26px rgba(0, 0, 0, .25);
    text-decoration: none !important;
}

.nav-link.primary {
    border: 0;
    background: linear-gradient(90deg, #5590ff, #bd42f5);
}

.nav-link.warning {
    border: 0;
    color: #101010 !important;
    background: #ffd437;
}

.nav-link.active {
    outline: 2px solid rgba(255, 255, 255, .22);
    box-shadow: 0 0 0 4px rgba(88, 144, 255, .12);
}

.nav-icon {
    width: 26px;
    margin-right: 10px;
    text-align: center;
}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
    color: #eef2ff !important;
    font-weight: 650;
}

.main-title {
    font-size: 54px;
    line-height: 1;
    font-weight: 900;
    background: linear-gradient(90deg, #38bdf8, #22d3ee, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 2.2rem;
}

.page-title {
    font-size: 42px;
    font-weight: 900;
    color: #ffffff;
    margin: .4rem 0 1.35rem;
}

.page-title .icon {
    display: inline-flex;
    width: 52px;
    height: 52px;
    border-radius: 8px;
    align-items: center;
    justify-content: center;
    margin-right: 14px;
    background: linear-gradient(135deg, #66a6ff, #c857ff);
    box-shadow: 0 12px 28px rgba(88, 112, 255, .28);
}

h1, h2, h3 {
    color: #ffffff !important;
    letter-spacing: 0;
}

.card {
    min-height: 170px;
    background: linear-gradient(180deg, #17243a, #111c2e);
    padding: 32px 22px;
    border-radius: 8px;
    border: 1px solid #22314a;
    box-shadow: 0 18px 42px rgba(0, 0, 0, .28);
    text-align: center;
}

.card h3 {
    font-size: 26px;
    margin: 0 0 24px;
}

.metric-text {
    font-size: 42px;
    line-height: 1;
    font-weight: 900;
    color: #22d3ee;
}

div[data-testid="stForm"] {
    background: #0b182b;
    border: 1px solid #24344f;
    border-radius: 8px;
    padding: 20px 20px 8px;
}

div[data-testid="stDataFrame"] {
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid #273449;
}

.stButton > button,
div[data-testid="stDownloadButton"] button {
    min-height: 48px;
    border-radius: 8px;
    font-weight: 800;
    border: 0;
    color: #0b0f16;
    background: #ffd437;
}

.stButton > button:hover,
div[data-testid="stDownloadButton"] button:hover {
    color: #0b0f16;
    background: #ffdf5c;
    border: 0;
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
textarea {
    background: #252a35 !important;
    border-radius: 8px !important;
    border-color: #343b4b !important;
}

.stAlert {
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-title'>🎓 EduSense AI</div>", unsafe_allow_html=True)

menu_options = [
    "Dashboard",
    "Register Student",
    "Mark Attendance",
    "Live AI Detection",
    "Student Profiles",
    "Attendance Report",
    "Alert Report",
    "About Project"
]

requested_menu = st.query_params.get("nav", "Dashboard")

if requested_menu not in menu_options:
    requested_menu = "Dashboard"

nav_icons = {
    "Dashboard": "●",
    "Register Student": "➕",
    "Mark Attendance": "✓",
    "Live AI Detection": "🎥",
    "Student Profiles": "👤",
    "Attendance Report": "📈",
    "Alert Report": "!",
    "About Project": "i",
}

nav_styles = {
    "Register Student": "primary",
    "Student Profiles": "warning",
    "Attendance Report": "dark",
    "Alert Report": "dark",
}

st.sidebar.markdown("""
<div class="sidebar-eyebrow">Dashboard</div>
<div class="sidebar-title">EduSense<br>Portal</div>
<div class="sidebar-divider"></div>
""", unsafe_allow_html=True)

nav_html = "<div class='sidebar-eyebrow'>Navigation</div>"

for option in menu_options:
    style = nav_styles.get(option, "dark")
    active = " active" if option == requested_menu else ""
    nav_html += (
        f"<a class='nav-link {style}{active}' href='?nav={quote(option)}' target='_self'>"
        f"<span class='nav-icon'>{nav_icons[option]}</span>{option}</a>"
    )

st.sidebar.markdown(nav_html, unsafe_allow_html=True)

menu = requested_menu

if menu == "Dashboard":
    st.markdown("<div class='page-title'><span class='icon'>📊</span>Smart Dashboard</div>", unsafe_allow_html=True)

    students = load_students()
    attendance = attendance_data()
    alerts = alert_data()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class='card'>
            <h3>Total Students</h3>
            <div class='metric-text'>{len(students)}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class='card'>
            <h3>Total Attendance</h3>
            <div class='metric-text'>{total_attendance()}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class='card'>
            <h3>Total Alerts</h3>
            <div class='metric-text'>{total_alerts()}</div>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("📌 Registered Students")
    st.dataframe(students, use_container_width=True)

    if not attendance.empty:
        st.subheader("📈 Attendance Chart")
        fig = px.histogram(attendance, x="name", color="status", title="Student Attendance Count")
        fig.update_layout(
            paper_bgcolor="#080b10",
            plot_bgcolor="#080b10",
            font_color="#f8fafc",
            title_font_color="#f8fafc",
            bargap=0.25,
        )
        st.plotly_chart(fig, use_container_width=True)

    if not alerts.empty:
        st.subheader("🚨 Alert Chart")
        fig2 = px.histogram(alerts, x="alert_type", title="Classroom Alert Count")
        fig2.update_layout(
            paper_bgcolor="#080b10",
            plot_bgcolor="#080b10",
            font_color="#f8fafc",
            title_font_color="#f8fafc",
            bargap=0.25,
        )
        st.plotly_chart(fig2, use_container_width=True)

elif menu == "Register Student":
    st.header("Student Registration Portal")

    with st.form("student_registration_form", clear_on_submit=True):
        st.subheader("Academic Details")
        col1, col2, col3 = st.columns(3)

        with col1:
            name = st.text_input("Student Full Name")
            roll = st.text_input("Roll / Admission Number")
            course = st.text_input("Course / Class", placeholder="Example: B.Tech, Class 10")

        with col2:
            branch = st.text_input("Branch / Section", placeholder="Example: CSE, Section A")
            semester = st.text_input("Semester / Year", placeholder="Example: 1st Semester")
            admission_date = st.date_input(
                "Admission Date",
                value=date.today(),
                min_value=date(1990, 1, 1),
                max_value=date.today(),
            )

        with col3:
            date_of_birth = st.date_input(
                "Date of Birth",
                value=date(2005, 1, 1),
                min_value=date(1950, 1, 1),
                max_value=date.today(),
            )
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            blood_group = st.selectbox(
                "Blood Group",
                ["", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
            )

        st.subheader("Contact Details")
        col4, col5 = st.columns(2)

        with col4:
            email = st.text_input("Student Email")
            phone = st.text_input("Student Phone Number")

        with col5:
            parent_phone = st.text_input("Parent / Guardian Phone Number")
            address = st.text_area("Address")

        st.subheader("Parent / Guardian Details")
        col6, col7 = st.columns(2)

        with col6:
            father_name = st.text_input("Father's Name")

        with col7:
            mother_name = st.text_input("Mother's Name")

        st.subheader("Face Image")
        student_image = st.file_uploader(
            "Upload Student Face Image",
            type=["jpg", "jpeg", "png"]
        )

        submitted = st.form_submit_button("Register Student")

    if submitted:
        if student_image is None:
            st.error("Please upload a clear student face image before registration.")
            st.stop()

        if not uploaded_image_has_face(student_image):
            st.error("No face detected in the uploaded image. Please upload a clear front-facing photo.")
            st.stop()

        status, msg = register_student({
            "name": name.strip(),
            "roll": roll.strip(),
            "course": course.strip(),
            "branch": branch.strip(),
            "semester": semester.strip(),
            "date_of_birth": date_of_birth.strftime("%Y-%m-%d"),
            "gender": gender,
            "email": email.strip(),
            "phone": phone.strip(),
            "father_name": father_name.strip(),
            "mother_name": mother_name.strip(),
            "parent_phone": parent_phone.strip(),
            "address": address.strip(),
            "blood_group": blood_group,
            "admission_date": admission_date.strftime("%Y-%m-%d"),
        })

        if status:
            st.success(msg)
            registered_students = load_students()
            registered_student = registered_students[
                registered_students["roll"].astype(str).str.strip() == roll.strip()
            ]

            if registered_student.empty:
                st.warning("Student registered, but image could not be linked to the new record.")
            else:
                row = registered_student.iloc[0]
                try:
                    image_path = save_student_image(
                        student_image,
                        row["student_id"],
                        row["name"],
                    )
                    face_data = build_face_encodings(force_rebuild=True)

                    if has_student_encoding(face_data, row["student_id"]):
                        st.success(
                            f"Image saved to {image_path}. This student is ready for automatic attendance."
                        )
                    else:
                        st.warning(
                            "Image saved, but a face encoding was not created. "
                            "Upload a clearer front-facing photo and rebuild face encodings."
                        )
                except Exception as exc:
                    st.warning(f"Student registered, but image upload failed: {exc}")
        else:
            st.error(msg)

elif menu == "Mark Attendance":
    st.header("✅ Student Attendance System")

    students = load_students()
    st.dataframe(
        students[["student_id", "name", "roll", "course", "branch", "phone"]],
        use_container_width=True
    )

    if students.empty:
        st.warning("No students registered yet")
        st.stop()

    auto_tab, manual_tab = st.tabs(["Automatic Face Attendance", "Manual Attendance"])

    with auto_tab:
        st.subheader("Automatic Attendance From Registered Photo")
        st.write(
            "Step 1: Register the student with a clear face photo. "
            "Step 2: Start the camera. "
            "Step 3: When the face matches, attendance is marked automatically."
        )

        face_data = build_face_encodings()
        ready_ids = {str(face["student_id"]) for face in face_data.get("faces", [])}
        ready_students = students[students["student_id"].astype(str).isin(ready_ids)]
        missing_students = students[~students["student_id"].astype(str).isin(ready_ids)]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Registered Students", len(students))
        with col2:
            st.metric("Face Ready", len(ready_students))
        with col3:
            st.metric("Need Clear Photo", len(missing_students))

        if missing_students.empty:
            st.success("All registered students have a face encoding.")
        else:
            st.warning(
                "Some students do not have a usable face encoding yet. "
                "Upload a clearer front-facing photo during registration, then rebuild encodings."
            )
            st.dataframe(
                missing_students[["student_id", "name", "roll"]],
                use_container_width=True
            )

        if st.button("Rebuild Face Encodings", key="attendance_rebuild_faces"):
            face_data = build_face_encodings(force_rebuild=True)
            st.success(f"Prepared {len(face_data['faces'])} registered face(s) for automatic attendance.")

        start_auto_attendance = st.checkbox("Start Camera for Automatic Attendance")
        frame_window = st.image([])
        attendance_box = st.empty()
        metric_col1, metric_col2 = st.columns(2)
        marked_this_session = set()

        if start_auto_attendance:
            cap = cv2.VideoCapture(0)

            if not cap.isOpened():
                st.error("Camera not detected. Please connect or allow camera access.")
            else:
                while start_auto_attendance:
                    success, frame = cap.read()

                    if not success:
                        st.error("Camera frame could not be read.")
                        break

                    frame = cv2.flip(frame, 1)

                    try:
                        detected_frame, recognized_students, unknown_faces = recognize_faces(frame)
                    except Exception as exc:
                        st.error(f"Automatic attendance is not ready: {exc}")
                        break

                    new_students = [
                        student for student in recognized_students
                        if str(student["student_id"]) not in marked_this_session
                    ]
                    new_messages = mark_recognized_attendance(new_students) if new_students else []
                    marked_this_session.update(str(student["student_id"]) for student in new_students)

                    detected_frame = cv2.cvtColor(detected_frame, cv2.COLOR_BGR2RGB)
                    frame_window.image(detected_frame)

                    with metric_col1:
                        st.metric("Known Faces", len(recognized_students))

                    with metric_col2:
                        st.metric("Unknown Faces", unknown_faces)

                    if new_messages:
                        message_text = " | ".join(message for _, message in new_messages)
                        if any(status for status, _ in new_messages):
                            attendance_box.success(message_text)
                        else:
                            attendance_box.info(message_text)
                    elif recognized_students:
                        attendance_box.info("Recognized face already processed in this camera session.")
                    else:
                        attendance_box.info("Waiting for a registered face.")

            cap.release()

    with manual_tab:
        student_id = st.selectbox(
            "Select Student ID",
            students["student_id"].tolist()
        )

        if st.button("Mark Present"):
            status, msg = mark_attendance(student_id)

            if status:
                st.success(msg)
            else:
                st.error(msg)

elif menu == "Live AI Detection":
    st.header("🎥 Live AI Classroom Detection")

    st.info(
        "This feature detects classroom objects with YOLOv8 and marks attendance "
        "automatically when a registered face is recognized."
    )

    if st.button("Rebuild Face Encodings"):
        face_data = build_face_encodings(force_rebuild=True)
        st.success(
            f"Saved {len(face_data['faces'])} face encoding(s) to {ENCODINGS_FILE}. "
            f"Add student photos like 1_Shishirkant.jpg inside {STUDENT_IMAGES_DIR}."
        )

    start = st.checkbox("Start Camera")

    frame_window = st.image([])
    attendance_box = st.empty()
    metric_col1, metric_col2, metric_col3, metric_col4, metric_col5 = st.columns(5)
    marked_this_session = set()

    cap = cv2.VideoCapture(0)

    while start:
        success, frame = cap.read()

        if not success:
            st.error("Camera not detected")
            break

        frame = cv2.flip(frame, 1)

        try:
            detected_frame, person_count, phone_detected, laptop_detected = detect_frame(frame)
            detected_frame, recognized_students, unknown_faces = recognize_faces(detected_frame)
        except Exception as exc:
            st.error(f"Live detection is not ready: {exc}")
            break

        new_students = [
            student for student in recognized_students
            if str(student["student_id"]) not in marked_this_session
        ]
        new_messages = mark_recognized_attendance(new_students) if new_students else []
        marked_this_session.update(str(student["student_id"]) for student in new_students)

        detected_frame = cv2.cvtColor(detected_frame, cv2.COLOR_BGR2RGB)

        frame_window.image(detected_frame)

        with metric_col1:
            st.metric("Persons", person_count)

        with metric_col2:
            st.metric("Known Faces", len(recognized_students))

        with metric_col3:
            st.metric("Unknown Faces", unknown_faces)

        with metric_col4:
            if phone_detected:
                st.error("Mobile Detected")
            else:
                st.success("No Mobile")

        with metric_col5:
            if laptop_detected:
                st.warning("Laptop Detected")
            else:
                st.info("No Laptop")

        if new_messages:
            message_text = " | ".join(message for _, message in new_messages)
            if any(status for status, _ in new_messages):
                attendance_box.success(message_text)
            else:
                attendance_box.info(message_text)
        elif recognized_students:
            attendance_box.info("Recognized face already processed in this camera session")
        else:
            attendance_box.info("Waiting for a registered face")

    cap.release()

elif menu == "Student Profiles":
    st.header("Student Profile Records")

    students = load_students()

    if students.empty:
        st.warning("No students registered yet")
    else:
        search = st.text_input("Search by name, roll number, course, phone, or parent name")
        filtered = students.copy()

        if search.strip():
            query = search.strip().lower()
            searchable_columns = [
                "name",
                "roll",
                "course",
                "branch",
                "phone",
                "father_name",
                "mother_name",
                "parent_phone",
            ]
            mask = filtered[searchable_columns].apply(
                lambda row: row.astype(str).str.lower().str.contains(query, regex=False).any(),
                axis=1
            )
            filtered = filtered[mask]

        st.dataframe(filtered, use_container_width=True)

        st.subheader("Remove Student")
        student_options = students.apply(
            lambda row: f"{row['student_id']} - {row['name']} (Roll: {row['roll']})",
            axis=1
        ).tolist()

        selected_student = st.selectbox("Select student to remove", student_options)
        selected_student_id = selected_student.split(" - ", 1)[0]
        selected_row = students[students["student_id"].astype(str) == selected_student_id].iloc[0]

        st.info(
            f"Selected: {selected_row['name']} | Roll: {selected_row['roll']} | "
            f"Course: {selected_row['course']} | Phone: {selected_row['phone']}"
        )

        confirm_delete = st.checkbox("I confirm I want to remove this student from the registered list")

        if st.button("Remove Student", type="primary"):
            if not confirm_delete:
                st.error("Please confirm before removing the student")
            else:
                status, msg = remove_student(selected_student_id)
                if status:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Student Profiles",
            csv,
            "student_profiles.csv",
            "text/csv"
        )

elif menu == "Attendance Report":
    st.header("📄 Attendance Report")

    data = attendance_data()

    if data.empty:
        st.warning("No attendance data available")
    else:
        st.dataframe(data, use_container_width=True)

        csv = data.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Attendance Report",
            csv,
            "attendance_report.csv",
            "text/csv"
        )

elif menu == "Alert Report":
    st.header("🚨 Alert Report")

    alerts = alert_data()

    if alerts.empty:
        st.warning("No alert data available")
    else:
        st.dataframe(alerts, use_container_width=True)

        csv = alerts.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Alert Report",
            csv,
            "alert_report.csv",
            "text/csv"
        )

elif menu == "About Project":
    st.header("ℹ️ About EduSense AI")

    st.write("""
    EduSense AI is an AI-powered smart classroom monitoring system.

    This project is designed to help:
    - Teachers monitor classroom activity
    - Students maintain discipline
    - Parents get better academic transparency
    - Institutions improve classroom management

    Technologies used:
    - Python
    - Streamlit
    - OpenCV
    - YOLOv8
    - Pandas
    - Plotly
    """)

    st.success("This project is suitable for AI Internship, Hackathon, and College Major Project.")
