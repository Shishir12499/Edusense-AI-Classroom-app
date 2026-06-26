import pandas as pd
import os

ATTENDANCE_FILE = "Database/Attendence.csv"
ALERT_FILE = "Database/Alerts.csv"


def attendance_data():
    if os.path.exists(ATTENDANCE_FILE):
        return pd.read_csv(ATTENDANCE_FILE)
    return pd.DataFrame()


def alert_data():
    if os.path.exists(ALERT_FILE):
        return pd.read_csv(ALERT_FILE)
    return pd.DataFrame()


def total_attendance():
    data = attendance_data()
    return len(data)


def total_alerts():
    data = alert_data()
    return len(data)
