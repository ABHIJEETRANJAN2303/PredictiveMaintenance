
import json
import re
import sys
import uuid
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config.machine_registry import load_machines
from acquisition.ui_recorder import (
    RecordingError,
    list_serial_ports,
    record_sensor_data,
)
from ml.train_machine import train_machine, TrainingError

from ml.live_monitor import (
    LiveMonitorError,
    load_machine_model,
    open_sensor_connection,
    read_sensor_samples,
    predict_from_buffer,
)



# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# STYLING
# =========================================================

st.markdown(
    """
    <style>
    .stApp {
        background: #f4f7fb;
        color: #172033;
    }

    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, p, label {
        color: #172033;
    }

    .hero {
        background: linear-gradient(120deg, #14243a, #203f63);
        padding: 30px 34px;
        border-radius: 16px;
        margin-bottom: 26px;
    }

    .hero h1 {
        color: #ffffff !important;
        font-size: 30px;
        margin: 0 0 8px 0;
        font-weight: 700;
    }

    .hero p {
        color: #d6e0ed !important;
        font-size: 15px;
        margin: 0;
    }

    .eyebrow {
        color: #93c5fd !important;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 12px;
    }

    .section-description {
        color: #64748b !important;
        font-size: 14px;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border-color: #dce4ef;
        border-radius: 14px;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        padding: 16px;
        border: 1px solid #dce4ef;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #64748b !important;
    }

    [data-testid="stMetricValue"] {
        color: #172033 !important;
    }

    [data-testid="stWidgetLabel"] p {
        color: #334155 !important;
        font-weight: 600;
    }

    [data-testid="stCaptionContainer"] {
        color: #64748b !important;
    }

    input, textarea {
        color: #172033 !important;
        background: #ffffff !important;
    }

    [data-baseweb="select"] > div {
        background: #ffffff;
        color: #172033;
        border-color: #cbd5e1;
    }

    [data-baseweb="select"] span {
        color: #172033;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        border-radius: 9px;
        min-height: 44px;
        font-weight: 600;
        background: #2563eb;
        color: #ffffff !important;
        border: 1px solid #2563eb;
        transition: background 0.2s ease, border-color 0.2s ease;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background: #1d4ed8;
        color: #ffffff !important;
        border-color: #1d4ed8;
    }

    div.stButton > button:disabled {
        background: #cbd5e1;
        color: #475569 !important;
        border-color: #cbd5e1;
    }

    hr {
        border-color: #dce4ef;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# CONSTANTS AND HELPERS
# =========================================================

REGISTRY_PATH = BASE_DIR / "config" / "machines.json"

PROTECTED_MACHINE_ID = "manual_lathe_630rpm_05feed_aluminium"
DEFAULT_SERIAL_PORT = "/dev/cu.usbserial-110"


def read_registry():
    with REGISTRY_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_registry(registry):
    REGISTRY_PATH.write_text(
        json.dumps(registry, indent=2),
        encoding="utf-8",
    )


def is_model_ready(machine):
    model_dir = (BASE_DIR / machine["model_dir"]).resolve()

    if not model_dir.is_relative_to(BASE_DIR.resolve()):
        return False

    required_files = [
        machine["model_file"],
        machine["scaler_file"],
        machine["feature_columns_file"],
        machine["threshold_file"],
    ]

    return all(
        (model_dir / filename).is_file()
        for filename in required_files
    )


def go_home():
    st.session_state["page"] = "home"
    st.rerun()


def show_header():
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">INDUSTRIAL MONITORING SYSTEM</div>
            <h1>Predictive Maintenance Dashboard</h1>
            <p>
                Monitor machine health using vibration analysis,
                temperature sensing and machine learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_machine(machine_id):
    return next(
        (machine for machine in machines if machine.get("id") == machine_id),
        None,
    )


def machine_details(machine):
    st.caption(
        f"{machine.get('machine_type', 'Machine')} · "
        f"{machine['rpm']} RPM · "
        f"{machine['feed_rate']} "
        f"{machine['feed_rate_unit']} · "
        f"{machine['workpiece_material']}"
    )


# =========================================================
# LOAD MACHINE REGISTRY
# =========================================================

try:
    machines = load_machines()
except (OSError, ValueError, json.JSONDecodeError) as exc:
    st.error("Unable to load the machine registry.")
    st.code(str(exc))
    st.stop()


# =========================================================
# HEADER AND NAVIGATION
# =========================================================

show_header()
page = st.session_state.get("page", "home")


# =========================================================
# HOME PAGE
# =========================================================

if page == "home":

    trained_count = sum(
        1
        for machine in machines
        if machine.get("status") == "trained"
        and is_model_ready(machine)
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Registered Machines", len(machines))
    col2.metric("Trained Models", trained_count)
    col3.metric("Monitoring Status", "Idle")

    st.divider()
    st.markdown("### Your Machines")
    st.markdown(
        '<p class="section-description">'
        'Select a trained machine to monitor its operating condition.'
        '</p>',
        unsafe_allow_html=True,
    )

    if not machines:
        st.info("No machines registered yet.")

    for machine in machines:

        model_ready = (
            machine.get("status") == "trained"
            and is_model_ready(machine)
        )

        protected = machine["id"] == PROTECTED_MACHINE_ID

        with st.container(border=True):

            details, monitor_col, delete_col = st.columns([5, 1.5, 1])

            with details:
                st.markdown(f"#### {machine['name']}")
                machine_details(machine)

                if model_ready:
                    st.success("Trained model available")
                else:
                    st.warning("Registered — training required")

            with monitor_col:
                st.write("")
                st.write("")

                if st.button(
                    "Monitor",
                    key=f"monitor_{machine['id']}",
                    type="primary",
                    use_container_width=True,
                    disabled=not model_ready,
                ):
                    st.session_state["selected_machine_id"] = machine["id"]
                    st.session_state["page"] = "monitor"
                    st.rerun()

            with delete_col:
                st.write("")
                st.write("")

                if protected:
                    st.button(
                        "Protected",
                        key=f"protected_{machine['id']}",
                        disabled=True,
                        use_container_width=True,
                    )
                elif st.button(
                    "Delete",
                    key=f"delete_{machine['id']}",
                    use_container_width=True,
                ):
                    st.session_state["delete_machine_id"] = machine["id"]
                    st.session_state["page"] = "confirm_delete"
                    st.rerun()

    st.divider()

    left, right = st.columns([3, 1])

    with left:
        st.markdown("### Add a New Machine")
        st.markdown(
            '<p class="section-description">'
            'Register a machine, collect sensor data, and train its '
            'own machine-learning model.'
            '</p>',
            unsafe_allow_html=True,
        )

    with right:
        if st.button(
            "+ Add New Machine",
            type="primary",
            use_container_width=True,
        ):
            st.session_state["page"] = "add_machine"
            st.rerun()


# =========================================================
# ADD MACHINE PAGE
# =========================================================

elif page == "add_machine":

    st.markdown("### Register a New Machine")
    st.caption("Enter the machine details and operating conditions.")

    with st.form("new_machine_form"):

        st.markdown("#### Machine Details")

        machine_name = st.text_input(
            "Machine name",
            placeholder="e.g. Manual Lathe - Unit 2",
        )

        machine_type = st.selectbox(
            "Machine type",
            [
                "Manual Lathe",
                "CNC Lathe",
                "Milling Machine",
                "Drilling Machine",
                "Other",
            ],
        )

        col1, col2 = st.columns(2)

        with col1:
            rpm = st.number_input(
                "Spindle speed (RPM)",
                min_value=1,
                max_value=100000,
                value=500,
                step=10,
            )

            feed_rate = st.number_input(
                "Feed rate",
                min_value=0.001,
                max_value=1000.0,
                value=0.6,
                step=0.1,
                format="%.3f",
            )

        with col2:
            feed_rate_unit = st.selectbox(
                "Feed-rate unit",
                ["mm/rev", "mm/min", "mm/tooth"],
            )

            workpiece_material = st.selectbox(
                "Workpiece material",
                [
                    "Aluminium",
                    "Mild Steel",
                    "Stainless Steel",
                    "Cast Iron",
                    "Brass",
                    "Other",
                ],
            )

        submitted = st.form_submit_button(
            "Register Machine",
            type="primary",
            use_container_width=True,
        )

    if submitted:

        machine_name = machine_name.strip()

        if not machine_name:
            st.error("Please enter a machine name.")
        else:
            try:
                registry = read_registry()
                registered_machines = registry.setdefault("machines", [])

                slug = re.sub(
                    r"[^a-z0-9]+",
                    "_",
                    machine_name.lower(),
                ).strip("_")

                machine_id = (
                    f"{slug}_{int(rpm)}rpm_{uuid.uuid4().hex[:8]}"
                )

                new_machine = {
                    "id": machine_id,
                    "name": machine_name,
                    "machine_type": machine_type,
                    "rpm": int(rpm),
                    "feed_rate": float(feed_rate),
                    "feed_rate_unit": feed_rate_unit,
                    "workpiece_material": workpiece_material,
                    "model_type": "Isolation Forest",
                    "model_dir": f"models/{machine_id}",
                    "model_file": "isolation_forest.pkl",
                    "scaler_file": "scaler.pkl",
                    "feature_columns_file": "feature_columns.pkl",
                    "threshold_file": "threshold.pkl",
                    "status": "registered",
                }

                registered_machines.append(new_machine)
                save_registry(registry)

                st.session_state["new_machine_id"] = machine_id
                st.session_state["page"] = "machine_registered"
                st.rerun()

            except (OSError, ValueError, json.JSONDecodeError) as exc:
                st.error("Could not save the machine registration.")
                st.code(str(exc))

    if st.button("← Back to Home"):
        go_home()


# =========================================================
# REGISTRATION, RECORDING AND TRAINING
# =========================================================

elif page == "machine_registered":

    machine_id = st.session_state.get("new_machine_id")
    new_machine = get_machine(machine_id)

    if not new_machine:
        st.error("The registered machine could not be found.")

        if st.button("← Back to Home"):
            go_home()

    else:
        st.success("Machine registration details")
        st.markdown(f"### {new_machine['name']}")
        machine_details(new_machine)

        st.divider()
        st.markdown("### Collect Sensor Data")
        st.write(
            "Each recording is saved separately. Training will use all "
            "valid CSV recordings saved for this machine."
        )

        try:
            available_ports = list_serial_ports()
        except Exception as exc:
            available_ports = []
            st.warning(f"Could not list serial ports: {exc}")

        port_options = [
            item["device"] for item in available_ports
        ]

        if DEFAULT_SERIAL_PORT not in port_options:
            port_options.insert(0, DEFAULT_SERIAL_PORT)

        selected_port = st.selectbox(
            "ESP32 serial port",
            options=port_options,
            key=f"record_port_{machine_id}",
        )

        if available_ports:
            selected_description = next(
                (
                    item["description"]
                    for item in available_ports
                    if item["device"] == selected_port
                ),
                "",
            )
            if selected_description:
                st.caption(selected_description)
        else:
            st.caption(
                "No serial ports were detected. The default port is "
                "available to select, but recording will fail if it "
                "does not exist."
            )

        duration = st.number_input(
            "Recording duration (seconds)",
            min_value=5,
            max_value=3600,
            value=60,
            step=5,
            key=f"record_duration_{machine_id}",
        )

        st.caption(
            "Expected ESP32 output: ax, ay, az, temperature."
        )

        if st.button(
            "Start Recording",
            type="primary",
            use_container_width=True,
            key=f"start_recording_{machine_id}",
        ):
            progress = st.progress(0)
            status_area = st.empty()

            try:
                status_area.info("Connecting to the ESP32...")

                result = record_sensor_data(
                    duration_seconds=int(duration),
                    machine_id=machine_id,
                    serial_port=selected_port,
                    progress_callback=lambda fraction: progress.progress(
                        min(1.0, max(0.0, fraction))
                    ),
                )

                st.session_state.setdefault(
                    f"recordings_{machine_id}", []
                ).append(result["filename"])

                st.session_state[f"last_recording_{machine_id}"] = result

                status_area.success("Recording completed successfully.")
                st.write(f"**Samples collected:** {result['samples']:,}")
                st.write(
                    f"**Invalid lines skipped:** "
                    f"{result['invalid_lines']:,}"
                )
                st.write(f"**Saved file:** `{result['filename']}`")

            except (RecordingError, ValueError) as exc:
                status_area.empty()
                st.error(str(exc))
                st.info(
                    "Check the selected port, USB connection and sensor "
                    "output, then try again."
                )

            except Exception as exc:
                status_area.empty()
                st.error("An unexpected recording error occurred.")
                st.code(str(exc))

        recordings = st.session_state.get(
            f"recordings_{machine_id}", []
        )

        # Also discover recordings from previous dashboard sessions.
        recording_dir = BASE_DIR / "data" / "machines" / machine_id

        if recording_dir.is_dir():
            saved_files = sorted(
                str(path)
                for path in recording_dir.glob("*.csv")
                if path.is_file()
            )
        else:
            saved_files = []

        st.divider()
        st.markdown("### Recording Sessions")
        st.write(f"Saved recording files: **{len(saved_files)}**")

        if saved_files:
            for filename in saved_files:
                st.caption(filename)

            st.caption(
                "Training processes all CSV files in this machine's "
                "recording directory, not just the files listed in "
                "the current session."
            )

        if not saved_files:
            st.info("Record sensor data before training this machine.")

        st.divider()
        st.markdown("### Train Machine Model")

        st.write(
            "The trainer validates the CSV data, builds two-second "
            "feature windows, and saves a separate model for this machine."
        )

        st.caption(
            "At least 20 valid feature windows are required. "
            "Aim for at least 60 seconds of usable data, though this "
            "does not guarantee enough valid windows."
        )

        if st.button(
            "Train Model",
            type="primary",
            use_container_width=True,
            key=f"train_model_{machine_id}",
            disabled=not saved_files,
        ):
            try:
                with st.spinner(
                    "Validating recordings and training the model..."
                ):
                    result = train_machine(machine_id)

                st.session_state["last_training_result"] = result
                st.session_state["last_training_machine_id"] = machine_id
                st.session_state["page"] = "training_complete"
                st.rerun()

            except TrainingError as exc:
                st.error(f"Training could not complete: {exc}")
                st.info(
                    "Raw recordings have been preserved. Correct the "
                    "problem or collect more data, then retry."
                )

            except Exception as exc:
                st.error("An unexpected training error occurred.")
                st.code(str(exc))
                st.info(
                    "Raw recordings have been preserved. Review the "
                    "error before retrying."
                )

        left, right = st.columns(2)

        with left:
            if st.button(
                "Refresh Recordings",
                use_container_width=True,
                key=f"refresh_recordings_{machine_id}",
            ):
                st.rerun()

        with right:
            if st.button(
                "Finish for Now",
                use_container_width=True,
                key=f"finish_recording_{machine_id}",
            ):
                go_home()


# =========================================================
# TRAINING SUCCESS PAGE
# =========================================================

elif page == "training_complete":

    result = st.session_state.get("last_training_result", {})
    machine_id = st.session_state.get("last_training_machine_id")
    trained_machine = get_machine(machine_id)

    st.success("Machine model trained successfully.")

    if trained_machine:
        st.markdown(f"### {trained_machine['name']}")
        machine_details(trained_machine)

    col1, col2, col3 = st.columns(3)
    col1.metric("Training Windows", result.get("windows", 0))
    col2.metric("Features", result.get("features", 0))
    col3.metric(
        "Calibrated Threshold",
        f"{result.get('threshold', 0):.6f}",
    )

    st.write(f"**Model directory:** `{result.get('model_dir', '')}`")

    st.info(
        "The model learned a baseline from the supplied recordings. "
        "Successful training does not establish real fault-detection "
        "accuracy. Validate it against separate healthy and fault "
        "recordings before relying on its alerts."
    )

    if st.button(
        "Return to Dashboard",
        type="primary",
        use_container_width=True,
    ):
        go_home()


# =========================================================
# DELETE CONFIRMATION
# =========================================================

elif page == "confirm_delete":

    machine_id = st.session_state.get("delete_machine_id")
    machine = get_machine(machine_id)

    st.markdown("### Delete Machine")

    if not machine:
        st.error("Machine not found.")

        if st.button("← Back to Home"):
            go_home()

    elif machine["id"] == PROTECTED_MACHINE_ID:
        st.error("The original trained manual lathe is protected.")

        if st.button("← Back to Home"):
            go_home()

    else:
        st.warning(
            f"Are you sure you want to remove **{machine['name']}** "
            "from the registered machine list?"
        )

        st.caption(
            "This removes the registry entry only. Model files and "
            "recorded data will not be deleted."
        )

        confirm_col, cancel_col = st.columns(2)

        with confirm_col:
            if st.button(
                "Yes, Delete Machine",
                type="primary",
                use_container_width=True,
            ):
                try:
                    registry = read_registry()

                    registry["machines"] = [
                        item
                        for item in registry.get("machines", [])
                        if item.get("id") != machine_id
                    ]

                    save_registry(registry)

                    st.session_state.pop("delete_machine_id", None)
                    st.session_state["page"] = "home"
                    st.rerun()

                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    st.error("Could not update the machine registry.")
                    st.code(str(exc))

        with cancel_col:
            if st.button("Cancel", use_container_width=True):
                go_home()


# =========================================================
# MONITOR PAGE PLACEHOLDER
# =========================================================

# =========================================================
# LIVE MONITORING PAGE
# =========================================================

elif page == "monitor":

    from collections import deque

    machine_id = st.session_state.get("selected_machine_id")
    selected_machine = get_machine(machine_id)

    st.markdown("### Machine Monitoring")

    if not selected_machine:
        st.error("Selected machine was not found.")

        if st.button("← Back to Home"):
            go_home()

    elif not is_model_ready(selected_machine):
        st.error("Required model files are missing.")

        if st.button("← Back to Home"):
            go_home()

    else:
        st.markdown(f"#### {selected_machine['name']}")
        machine_details(selected_machine)

        port_options = []

        try:
            port_options = [
                item["device"] for item in list_serial_ports()
            ]
        except Exception as exc:
            st.warning(f"Could not list serial ports: {exc}")

        if DEFAULT_SERIAL_PORT not in port_options:
            port_options.insert(0, DEFAULT_SERIAL_PORT)

        selected_port = st.selectbox(
            "ESP32 serial port",
            options=port_options,
            key=f"monitor_port_{machine_id}",
        )

        active_key = f"monitor_active_{machine_id}"
        connection_key = f"monitor_connection_{machine_id}"
        buffer_key = f"monitor_buffer_{machine_id}"
        artifacts_key = f"monitor_artifacts_{machine_id}"
        prediction_key = f"monitor_prediction_{machine_id}"
        error_key = f"monitor_error_{machine_id}"

        if active_key not in st.session_state:
            st.session_state[active_key] = False

        if not st.session_state[active_key]:
            if st.button(
                "Start Monitoring",
                type="primary",
                use_container_width=True,
                key=f"start_monitor_{machine_id}",
            ):
                connection = None

                try:
                    artifacts = load_machine_model(selected_machine)
                    connection = open_sensor_connection(selected_port)

                    st.session_state[connection_key] = connection
                    st.session_state[artifacts_key] = artifacts
                    st.session_state[buffer_key] = deque()
                    st.session_state[prediction_key] = None
                    st.session_state[error_key] = None
                    st.session_state[active_key] = True

                    st.rerun()

                except LiveMonitorError as exc:
                    if connection is not None:
                        try:
                            connection.close()
                        except Exception:
                            pass

                    st.error(str(exc))

                except Exception as exc:
                    if connection is not None:
                        try:
                            connection.close()
                        except Exception:
                            pass

                    st.error("Could not start monitoring.")
                    st.code(str(exc))

        else:
            if st.button(
                "Stop Monitoring",
                type="primary",
                use_container_width=True,
                key=f"stop_monitor_{machine_id}",
            ):
                connection = st.session_state.pop(
                    connection_key, None
                )

                if connection is not None:
                    try:
                        connection.close()
                    except Exception:
                        pass

                st.session_state[active_key] = False
                st.session_state.pop(buffer_key, None)
                st.session_state.pop(artifacts_key, None)
                st.rerun()

        if st.session_state[active_key]:

            @st.fragment(run_every="500ms")
            def live_monitor_panel():

                if not st.session_state.get(active_key, False):
                    return

                connection = st.session_state.get(connection_key)
                buffer = st.session_state.get(buffer_key)
                artifacts = st.session_state.get(artifacts_key)

                if connection is None or buffer is None or artifacts is None:
                    st.error("Monitoring session is incomplete. Stop and retry.")
                    return

                try:
                    read_result = read_sensor_samples(
                        connection,
                        buffer,
                        max_read_seconds=0.20,
                    )

                    st.caption(
                        f"New samples: {read_result['samples_added']} · "
                        f"Invalid lines skipped: "
                        f"{read_result['invalid_lines']}"
                    )

                    prediction = predict_from_buffer(buffer, artifacts)

                    if prediction is not None:
                        st.session_state[prediction_key] = prediction

                    prediction = st.session_state.get(prediction_key)

                    if prediction is None:
                        st.info(
                            "Collecting sensor readings. A prediction will "
                            "appear after a usable two-second window fills."
                        )
                    else:
                        st.markdown("#### Machine Condition")

                        if prediction["status"] == "NORMAL":
                            st.success("Prediction: NORMAL")
                        else:
                            st.error("Prediction: ANOMALY")

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Temperature",
                            f"{prediction['temperature']:.2f} °C",
                        )
                        col2.metric(
                            "Samples in Window",
                            prediction["samples"],
                        )
                        col3.metric(
                            "Last Prediction",
                            prediction["updated_at"],
                        )

                        st.markdown("#### Vibration Readings")

                        axis1, axis2, axis3 = st.columns(3)

                        axis1.metric("X acceleration", f"{prediction['ax']:.4f} g")
                        axis2.metric("Y acceleration", f"{prediction['ay']:.4f} g")
                        axis3.metric("Z acceleration", f"{prediction['az']:.4f} g")

                        st.markdown("#### Model Information")

                        score_col, threshold_col, margin_col = st.columns(3)

                        score_col.metric(
                            "Anomaly Score",
                            f"{prediction['score']:.6f}",
                        )
                        threshold_col.metric(
                            "Threshold",
                            f"{prediction['threshold']:.6f}",
                        )
                        margin_col.metric(
                            "Score Margin",
                            f"{prediction['margin']:.6f}",
                        )

                        st.caption(
                            "Predictions are based on the selected machine's "
                            "trained model. They are not a confirmed diagnosis "
                            "of a mechanical fault."
                        )

                except LiveMonitorError as exc:
                    st.session_state[error_key] = str(exc)
                    st.error(str(exc))
                    st.warning(
                        "Stop monitoring, check the ESP32 connection, "
                        "and start again."
                    )

                except Exception as exc:
                    st.session_state[error_key] = str(exc)
                    st.error("An unexpected monitoring error occurred.")
                    st.code(str(exc))

            live_monitor_panel()

        if st.button(
            "← Back to Home",
            key=f"monitor_home_{machine_id}",
        ):
            connection = st.session_state.pop(
                connection_key, None
            )

            if connection is not None:
                try:
                    connection.close()
                except Exception:
                    pass

            st.session_state[active_key] = False
            st.session_state.pop(buffer_key, None)
            st.session_state.pop(artifacts_key, None)
            go_home()


# =========================================================
# FALLBACK
# =========================================================

else:
    st.session_state["page"] = "home"
    st.rerun()
