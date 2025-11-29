"""Streamlit application to monitor car maintenance, travel costs, and alerts."""

from __future__ import annotations

import shutil
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"
PARTS_FILE = DATA_DIR / "parts_records.csv"
TRIPS_FILE = DATA_DIR / "trip_records.csv"
OIL_FILE = DATA_DIR / "oil_changes.csv"
BACKUP_DIR = DATA_DIR / "backups"

PARTS_DATE_COLUMNS = ["install_date"]
PARTS_NUMERIC_COLUMNS = ["price", "expected_life_km", "expected_life_months"]
TRIP_DATE_COLUMNS = ["date"]
TRIP_NUMERIC_COLUMNS = [
    "start_odometer",
    "end_odometer",
    "distance_km",
    "fuel_consumed_l",
    "fuel_cost",
    "fuel_consumption_l_per_100km",
    "cost_per_km",
]
OIL_DATE_COLUMNS = ["date"]
OIL_NUMERIC_COLUMNS = [
    "odometer",
    "cost",
    "recommended_interval_km",
    "recommended_interval_months",
]

PARTS_COLUMNS = [
    "record_id",
    "part_name",
    "category",
    "install_date",
    "price",
    "source",
    "expected_life_km",
    "expected_life_months",
    "location",
    "notes",
]

TRIP_COLUMNS = [
    "record_id",
    "date",
    "start_odometer",
    "end_odometer",
    "distance_km",
    "fuel_consumed_l",
    "fuel_cost",
    "location",
    "purpose",
    "fuel_consumption_l_per_100km",
    "cost_per_km",
]

OIL_COLUMNS = [
    "record_id",
    "date",
    "odometer",
    "oil_type",
    "service_center",
    "cost",
    "recommended_interval_km",
    "recommended_interval_months",
    "notes",
]

CATEGORY_CHOICES = [
    "Engine",
    "Electrical",
    "Suspension",
    "Transmission",
    "Brakes",
    "Tyres",
    "Oil & Fluids",
    "Interior",
    "Exterior",
    "Other",
]


def ensure_storage() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for path, columns in (
        (PARTS_FILE, PARTS_COLUMNS),
        (TRIPS_FILE, TRIP_COLUMNS),
        (OIL_FILE, OIL_COLUMNS),
    ):
        if not path.exists():
            pd.DataFrame(columns=columns).to_csv(path, index=False)


def create_backup(path: Path) -> Path | None:
    if not path.exists():
        return None
    dataset_dir = BACKUP_DIR / path.stem
    dataset_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = dataset_dir / f"{timestamp}_{path.name}"
    shutil.copy2(path, backup_path)
    return backup_path


def list_backups(path: Path) -> list[Path]:
    dataset_dir = BACKUP_DIR / path.stem
    if not dataset_dir.exists():
        return []
    return sorted(dataset_dir.glob(f"*_{path.name}"), reverse=True)


def restore_backup(backup_path: Path, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(backup_path, target_path)


def sanitise_dataframe(
    df: pd.DataFrame,
    columns: Iterable[str],
    date_columns: Iterable[str] = (),
    numeric_columns: Iterable[str] = (),
) -> pd.DataFrame:
    df = df.copy()
    for column in columns:
        if column not in df.columns:
            df[column] = pd.NA
    df = df[list(columns)]

    if "record_id" in df.columns:
        df["record_id"] = df["record_id"].fillna("" ).astype(str)
        df["record_id"] = df["record_id"].apply(
            lambda value: value if value and value.lower() != "nan" else str(uuid.uuid4())
        )

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in date_columns:
        df[column] = pd.to_datetime(df[column], errors="coerce").dt.date
        df[column] = df[column].apply(lambda value: value.isoformat() if value else pd.NA)

    for column in df.columns:
        if df[column].dtype == object and column not in ("record_id",):
            df[column] = df[column].fillna("").astype(str).str.strip()
            df[column] = df[column].replace({"": pd.NA})

    return df


def load_dataframe(
    path: Path,
    columns: Iterable[str],
    *,
    date_columns: Iterable[str] = (),
    numeric_columns: Iterable[str] = (),
) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path)
    else:
        df = pd.DataFrame(columns=columns)
    for column in columns:
        if column not in df.columns:
            df[column] = pd.NA
    df = df[list(columns)]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in date_columns:
        df[column] = pd.to_datetime(df[column], errors="coerce").dt.date
    return df


def persist_dataframe(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def parse_dates(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce").dt.date
    return df


def enrich_trip_metrics(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df["start_odometer"] = pd.to_numeric(df["start_odometer"], errors="coerce")
    df["end_odometer"] = pd.to_numeric(df["end_odometer"], errors="coerce")
    df["fuel_consumed_l"] = pd.to_numeric(df["fuel_consumed_l"], errors="coerce")
    df["fuel_cost"] = pd.to_numeric(df["fuel_cost"], errors="coerce")
    df["distance_km"] = df["distance_km"].where(
        pd.to_numeric(df["distance_km"], errors="coerce").notna(),
        df["end_odometer"] - df["start_odometer"],
    )
    df["distance_km"] = df["distance_km"].clip(lower=0)
    df["fuel_consumption_l_per_100km"] = df.apply(
        lambda row: (row["fuel_consumed_l"] / row["distance_km"]) * 100
        if row["distance_km"] and row["fuel_consumed_l"]
        else pd.NA,
        axis=1,
    )
    df["cost_per_km"] = df.apply(
        lambda row: row["fuel_cost"] / row["distance_km"]
        if row["distance_km"] and row["fuel_cost"]
        else pd.NA,
        axis=1,
    )
    return df


def compute_summary(parts_df: pd.DataFrame, trips_df: pd.DataFrame, oil_df: pd.DataFrame) -> dict[str, float]:
    total_parts_cost = pd.to_numeric(parts_df.get("price"), errors="coerce").sum()
    total_trip_cost = pd.to_numeric(trips_df.get("fuel_cost"), errors="coerce").sum()
    total_oil_cost = pd.to_numeric(oil_df.get("cost"), errors="coerce").sum()
    total_distance = pd.to_numeric(trips_df.get("distance_km"), errors="coerce").sum()
    summary = {
        "total_maintenance_cost": float(total_parts_cost + total_oil_cost),
        "total_fuel_cost": float(total_trip_cost),
        "total_distance_km": float(total_distance),
    }
    if total_distance:
        summary["cost_per_km"] = float(
            (summary["total_maintenance_cost"] + total_trip_cost) / total_distance
        )
    if not trips_df.empty:
        summary["average_fuel_consumption"] = float(
            pd.to_numeric(
                trips_df["fuel_consumption_l_per_100km"], errors="coerce"
            ).mean()
        )
    return summary


def compute_part_alerts(parts_df: pd.DataFrame, trips_df: pd.DataFrame) -> pd.DataFrame:
    if parts_df.empty:
        return pd.DataFrame(columns=["Part", "Alert", "Severity", "Due by", "Details"])
    trips_df = trips_df.copy()
    trips_df["date"] = pd.to_datetime(trips_df["date"], errors="coerce")
    parts_df = parts_df.copy()
    parts_df["install_date"] = pd.to_datetime(parts_df["install_date"], errors="coerce")
    parts_df["expected_life_km"] = pd.to_numeric(
        parts_df["expected_life_km"], errors="coerce"
    )
    parts_df["expected_life_months"] = pd.to_numeric(
        parts_df["expected_life_months"], errors="coerce"
    )
    now = pd.Timestamp.now().normalize()
    alerts = []
    for row in parts_df.itertuples():
        install_date = row.install_date
        if pd.isna(install_date):
            continue
        relevant_trips = trips_df[trips_df["date"] >= install_date]
        distance_since_install = pd.to_numeric(
            relevant_trips.get("distance_km"), errors="coerce"
        ).sum()
        days_since_install = (now.date() - install_date.date()).days
        months_since_install = days_since_install / 30.44 if days_since_install >= 0 else 0

        km_threshold = row.expected_life_km if row.expected_life_km else None
        month_threshold = row.expected_life_months if row.expected_life_months else None
        due_date = (
            install_date + pd.DateOffset(months=month_threshold)
            if month_threshold
            else None
        )

        km_ratio = (
            distance_since_install / km_threshold
            if km_threshold and km_threshold > 0
            else None
        )

        months_ratio = (
            months_since_install / month_threshold
            if month_threshold and month_threshold > 0
            else None
        )

        messages: list[str] = []
        severity = "Info"
        due = due_date.date().isoformat() if due_date else "—"

        if km_ratio and km_ratio >= 1:
            severity = "Critical"
            messages.append(
                f"Exceeded lifespan by {distance_since_install - km_threshold:.0f} km"
            )
        elif km_ratio and km_ratio >= 0.9:
            severity = max(severity, "Warning", key=["Info", "Warning", "Critical"].index)
            messages.append(
                f"{km_ratio*100:.0f}% of km limit used ({distance_since_install:.0f} km)"
            )

        if months_ratio and months_ratio >= 1:
            severity = "Critical"
            messages.append(
                f"Past time limit by {months_since_install - month_threshold:.1f} months"
            )
        elif months_ratio and months_ratio >= 0.9:
            severity = max(severity, "Warning", key=["Info", "Warning", "Critical"].index)
            messages.append(
                f"{months_ratio*100:.0f}% of time limit elapsed ({months_since_install:.1f} months)"
            )

        if messages:
            alerts.append(
                {
                    "Part": row.part_name,
                    "Alert": " | ".join(messages),
                    "Severity": severity,
                    "Due by": due,
                    "Details": f"Installed {install_date.date().isoformat()} in {row.location}",
                }
            )
    return pd.DataFrame(alerts)


def compute_oil_alerts(oil_df: pd.DataFrame, trips_df: pd.DataFrame) -> pd.DataFrame:
    if oil_df.empty:
        return pd.DataFrame(columns=["Oil Change", "Alert", "Severity", "Due by", "Details"])
    oil_df = oil_df.copy()
    oil_df["date"] = pd.to_datetime(oil_df["date"], errors="coerce")
    oil_df["odometer"] = pd.to_numeric(oil_df["odometer"], errors="coerce")
    oil_df["recommended_interval_km"] = pd.to_numeric(
        oil_df["recommended_interval_km"], errors="coerce"
    )
    oil_df["recommended_interval_months"] = pd.to_numeric(
        oil_df["recommended_interval_months"], errors="coerce"
    )
    trips_df = trips_df.copy()
    trips_df["date"] = pd.to_datetime(trips_df["date"], errors="coerce")
    trips_df["end_odometer"] = pd.to_numeric(trips_df["end_odometer"], errors="coerce")
    now = pd.Timestamp.now().normalize()
    alerts = []
    for row in oil_df.itertuples():
        change_date = row.date
        if pd.isna(change_date):
            continue
        raw_interval_km = row.recommended_interval_km
        interval_km = (
            float(raw_interval_km)
            if pd.notna(raw_interval_km) and raw_interval_km > 0
            else None
        )
        raw_interval_months = row.recommended_interval_months
        interval_months = (
            int(raw_interval_months)
            if pd.notna(raw_interval_months) and raw_interval_months > 0
            else None
        )
        due_date = (
            change_date + pd.DateOffset(months=interval_months)
            if interval_months is not None
            else None
        )
        latest_odometer = trips_df["end_odometer"].max()
        current_odometer = latest_odometer if pd.notna(latest_odometer) else row.odometer
        km_since = (
            current_odometer - row.odometer
            if pd.notna(current_odometer) and pd.notna(row.odometer)
            else None
        )
        km_ratio = (
            km_since / interval_km
            if interval_km is not None and km_since is not None and interval_km > 0
            else None
        )
        months_since = (now.date() - change_date.date()).days / 30.44
        months_ratio = (
            months_since / interval_months
            if interval_months is not None and interval_months > 0
            else None
        )
        messages: list[str] = []
        severity = "Info"
        due = due_date.date().isoformat() if due_date else "—"
        if km_ratio and km_ratio >= 1:
            severity = "Critical"
            messages.append(
                f"Exceeded oil interval by {km_since - interval_km:.0f} km"
            )
        elif km_ratio and km_ratio >= 0.9:
            severity = max(severity, "Warning", key=["Info", "Warning", "Critical"].index)
            messages.append(
                f"{km_ratio*100:.0f}% of km interval used ({km_since:.0f} km)"
            )
        if months_ratio and months_ratio >= 1:
            severity = "Critical"
            messages.append(
                f"Past time interval by {months_since - interval_months:.1f} months"
            )
        elif months_ratio and months_ratio >= 0.9:
            severity = max(severity, "Warning", key=["Info", "Warning", "Critical"].index)
            messages.append(
                f"{months_ratio*100:.0f}% of time interval elapsed ({months_since:.1f} months)"
            )
        if messages:
            alerts.append(
                {
                    "Oil Change": row.oil_type or "Oil",
                    "Alert": " | ".join(messages),
                    "Severity": severity,
                    "Due by": due,
                    "Details": f"Changed {change_date.date().isoformat()} at {row.odometer:.0f} km",
                }
            )
    return pd.DataFrame(alerts)


def maintenance_form(parts_df: pd.DataFrame) -> pd.DataFrame:
    st.subheader("Log maintenance / part replacement")
    with st.form("maintenance_form"):
        part_name = st.text_input("Part name *")
        category = st.selectbox("Category", CATEGORY_CHOICES)
        install_date = st.date_input("Installation date", value=date.today())
        price = st.number_input("Price", min_value=0.0, step=10.0, format="%.2f")
        source = st.text_input("Source / supplier")
        expected_life_km = st.number_input(
            "Expected life (km)", min_value=0.0, step=100.0, format="%.0f"
        )
        expected_life_months = st.number_input(
            "Expected life (months)", min_value=0.0, step=1.0, format="%.0f"
        )
        location = st.text_input("Location / garage")
        notes = st.text_area("Notes")
        submitted = st.form_submit_button("Save maintenance entry")
    if submitted:
        if not part_name.strip():
            st.warning("Part name is required.")
            return parts_df
        new_row = {
            "record_id": str(uuid.uuid4()),
            "part_name": part_name.strip(),
            "category": category,
            "install_date": install_date.isoformat(),
            "price": price,
            "source": source.strip(),
            "expected_life_km": expected_life_km if expected_life_km else pd.NA,
            "expected_life_months": expected_life_months if expected_life_months else pd.NA,
            "location": location.strip(),
            "notes": notes.strip(),
        }
        parts_df = pd.concat([parts_df, pd.DataFrame([new_row])], ignore_index=True)
        create_backup(PARTS_FILE)
        persist_dataframe(parts_df, PARTS_FILE)
        st.success("Maintenance record saved.")
    return parts_df


def travel_form(trips_df: pd.DataFrame) -> pd.DataFrame:
    st.subheader("Log travel & fuel consumption")
    with st.form("travel_form"):
        trip_date = st.date_input("Trip date", value=date.today(), key="trip_date")
        start_odometer = st.number_input(
            "Start odometer (km)", min_value=0.0, step=1.0, format="%.0f"
        )
        end_odometer = st.number_input(
            "End odometer (km)", min_value=0.0, step=1.0, format="%.0f"
        )
        fuel_consumed = st.number_input(
            "Fuel consumed (litres)", min_value=0.0, step=0.5, format="%.2f"
        )
        fuel_cost = st.number_input(
            "Fuel cost", min_value=0.0, step=10.0, format="%.2f"
        )
        location = st.text_input("Route / location")
        purpose = st.text_input("Trip purpose")
        submitted = st.form_submit_button("Save travel entry")
    if submitted:
        if end_odometer < start_odometer:
            st.warning("End odometer must be greater than or equal to start odometer.")
            return trips_df
        distance = end_odometer - start_odometer
        consumption = (fuel_consumed / distance * 100) if distance else pd.NA
        cost_per_km = (fuel_cost / distance) if distance else pd.NA
        new_row = {
            "record_id": str(uuid.uuid4()),
            "date": trip_date.isoformat(),
            "start_odometer": start_odometer,
            "end_odometer": end_odometer,
            "distance_km": distance,
            "fuel_consumed_l": fuel_consumed,
            "fuel_cost": fuel_cost,
            "location": location.strip(),
            "purpose": purpose.strip(),
            "fuel_consumption_l_per_100km": consumption,
            "cost_per_km": cost_per_km,
        }
        trips_df = pd.concat([trips_df, pd.DataFrame([new_row])], ignore_index=True)
        create_backup(TRIPS_FILE)
        persist_dataframe(trips_df, TRIPS_FILE)
        st.success("Travel entry saved.")
    return trips_df


def oil_form(oil_df: pd.DataFrame) -> pd.DataFrame:
    st.subheader("Log oil change")
    with st.form("oil_form"):
        change_date = st.date_input("Change date", value=date.today())
        odometer = st.number_input(
            "Odometer at change (km)", min_value=0.0, step=1.0, format="%.0f"
        )
        oil_type = st.text_input("Oil type / grade")
        service_center = st.text_input("Service center / source")
        cost = st.number_input("Cost", min_value=0.0, step=10.0, format="%.2f")
        interval_km = st.number_input(
            "Recommended interval (km)", min_value=0.0, step=100.0, format="%.0f"
        )
        interval_months = st.number_input(
            "Recommended interval (months)", min_value=0.0, step=1.0, format="%.0f"
        )
        notes = st.text_area("Notes")
        submitted = st.form_submit_button("Save oil change")
    if submitted:
        new_row = {
            "record_id": str(uuid.uuid4()),
            "date": change_date.isoformat(),
            "odometer": odometer,
            "oil_type": oil_type.strip(),
            "service_center": service_center.strip(),
            "cost": cost,
            "recommended_interval_km": interval_km if interval_km else pd.NA,
            "recommended_interval_months": interval_months if interval_months else pd.NA,
            "notes": notes.strip(),
        }
        oil_df = pd.concat([oil_df, pd.DataFrame([new_row])], ignore_index=True)
        create_backup(OIL_FILE)
        persist_dataframe(oil_df, OIL_FILE)
        st.success("Oil change logged.")
    return oil_df


def manage_records_section(
    title: str,
    df: pd.DataFrame,
    *,
    path: Path,
    columns: Iterable[str],
    date_columns: Iterable[str],
    numeric_columns: Iterable[str],
    key_prefix: str,
) -> pd.DataFrame:
    st.subheader(f"{title} records")
    st.caption("Edit values directly. Use the form above to add new entries.")
    editable_df = st.data_editor(
        df,
        use_container_width=True,
        key=f"{key_prefix}_editor",
        num_rows="dynamic",
        column_config={
            "record_id": st.column_config.TextColumn("Record ID", disabled=True),
        },
    )

    save_clicked = st.button(
        "Save changes",
        type="primary",
        key=f"{key_prefix}_save",
    )
    if save_clicked:
        create_backup(path)
        cleaned = sanitise_dataframe(
            editable_df,
            columns,
            date_columns=date_columns,
            numeric_columns=numeric_columns,
        )
        persist_dataframe(cleaned, path)
        st.success("Changes saved. Backup created.")

    with st.expander("Restore from backup"):
        backups = list_backups(path)
        if backups:
            selected_backup = st.selectbox(
                "Available backups",
                options=backups,
                format_func=lambda p: p.name,
                key=f"{key_prefix}_backup_select",
            )
            if st.button("Restore selected backup", key=f"{key_prefix}_restore"):
                restore_backup(selected_backup, path)
                st.success("Backup restored.")
        else:
            st.info("No backups available yet.")

    return editable_df


def render_summary_tab(parts_df: pd.DataFrame, trips_df: pd.DataFrame, oil_df: pd.DataFrame) -> None:
    summary = compute_summary(parts_df, trips_df, oil_df)
    alert_df = compute_part_alerts(parts_df, trips_df)
    oil_alert_df = compute_oil_alerts(oil_df, trips_df)

    st.subheader("Key metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Maintenance cost", f"{summary.get('total_maintenance_cost', 0):,.2f}")
    col2.metric("Fuel cost", f"{summary.get('total_fuel_cost', 0):,.2f}")
    col3.metric("Distance travelled (km)", f"{summary.get('total_distance_km', 0):,.0f}")
    cost_per_km = summary.get("cost_per_km")
    if cost_per_km is not None:
        col4.metric("Total cost per km", f"{cost_per_km:,.2f}")
    else:
        col4.metric("Total cost per km", "—")

    st.subheader("Notifications")
    if alert_df.empty and oil_alert_df.empty:
        st.success("No alerts. All maintenance items are within limits.")
    else:
        if not alert_df.empty:
            st.caption("Part replacement alerts")
            st.dataframe(alert_df)
        if not oil_alert_df.empty:
            st.caption("Oil change alerts")
            st.dataframe(oil_alert_df)

    if not parts_df.empty:
        st.subheader("Cost allocation by category")
        parts_df["price"] = pd.to_numeric(parts_df["price"], errors="coerce")
        category_summary = parts_df.groupby("category")["price"].sum().sort_values(ascending=False)
        st.bar_chart(category_summary)

    if not trips_df.empty:
        st.subheader("Monthly fuel spend")
        trips_df["date"] = pd.to_datetime(trips_df["date"], errors="coerce")
        monthly_fuel = (
            trips_df.dropna(subset=["date"])
            .set_index("date")["fuel_cost"]
            .resample("M")
            .sum()
        )
        if not monthly_fuel.empty:
            st.line_chart(monthly_fuel)


def render_data_tab(parts_df: pd.DataFrame, trips_df: pd.DataFrame, oil_df: pd.DataFrame) -> None:
    st.subheader("Maintenance records")
    st.dataframe(parts_df)
    st.subheader("Travel history")
    st.dataframe(trips_df)
    st.subheader("Oil change history")
    st.dataframe(oil_df)


def main() -> None:
    st.set_page_config(
        page_title="Car Maintenance Monitor",
        page_icon="🚗",
        layout="wide",
    )

    ensure_storage()

    parts_df = load_dataframe(
        PARTS_FILE,
        PARTS_COLUMNS,
        date_columns=PARTS_DATE_COLUMNS,
        numeric_columns=PARTS_NUMERIC_COLUMNS,
    )
    trips_df = load_dataframe(
        TRIPS_FILE,
        TRIP_COLUMNS,
        date_columns=TRIP_DATE_COLUMNS,
        numeric_columns=TRIP_NUMERIC_COLUMNS,
    )
    oil_df = load_dataframe(
        OIL_FILE,
        OIL_COLUMNS,
        date_columns=OIL_DATE_COLUMNS,
        numeric_columns=OIL_NUMERIC_COLUMNS,
    )

    parts_df = parse_dates(parts_df, PARTS_DATE_COLUMNS)
    trips_df = parse_dates(trips_df, TRIP_DATE_COLUMNS)
    oil_df = parse_dates(oil_df, OIL_DATE_COLUMNS)

    trips_df = enrich_trip_metrics(trips_df)

    st.title("Car Maintenance, Travel & Cost Monitor")
    st.caption("Track maintenance history, travel costs, and receive proactive alerts.")

    overview_tab, maintenance_tab, travel_tab, oil_tab, data_tab = st.tabs(
        [
            "Overview",
            "Maintenance",
            "Travel / Fuel",
            "Oil Changes",
            "Data Explorer",
        ]
    )

    with overview_tab:
        render_summary_tab(parts_df, trips_df, oil_df)

    with maintenance_tab:
        parts_df = maintenance_form(parts_df)
        st.divider()
        parts_df = manage_records_section(
            "Maintenance",
            parts_df,
            path=PARTS_FILE,
            columns=PARTS_COLUMNS,
            date_columns=PARTS_DATE_COLUMNS,
            numeric_columns=PARTS_NUMERIC_COLUMNS,
            key_prefix="parts",
        )

    with travel_tab:
        trips_df = travel_form(trips_df)
        st.divider()
        trips_df = manage_records_section(
            "Travel",
            trips_df,
            path=TRIPS_FILE,
            columns=TRIP_COLUMNS,
            date_columns=TRIP_DATE_COLUMNS,
            numeric_columns=TRIP_NUMERIC_COLUMNS,
            key_prefix="trips",
        )

    with oil_tab:
        oil_df = oil_form(oil_df)
        st.divider()
        oil_df = manage_records_section(
            "Oil change",
            oil_df,
            path=OIL_FILE,
            columns=OIL_COLUMNS,
            date_columns=OIL_DATE_COLUMNS,
            numeric_columns=OIL_NUMERIC_COLUMNS,
            key_prefix="oil",
        )

    with data_tab:
        render_data_tab(parts_df, trips_df, oil_df)


if __name__ == "__main__":
    main()
