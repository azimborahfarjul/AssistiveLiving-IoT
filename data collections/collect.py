
import tkinter as tk
from tkinter import ttk, messagebox
import serial
import serial.tools.list_ports
import threading
import queue
import csv
import time
from datetime import datetime
from pathlib import Path

# ==================================================
# SETTINGS
# ==================================================

BAUD_RATE = 115200

SAVE_DIR = Path("dataset")
SAVE_DIR.mkdir(exist_ok=True)

ACTIVITIES = [
    "No Person",
    "Person Present",
    "Sitting",
    "Standing",
    "Walking",
    "Sit to Stand",
    "Stand to Sit",
    "Entry",
    "Exit"
]

SENSOR_COLUMNS = [
    "timestamp_ms",
    "activity",
    "rd_valid",
    "rd_x_mm",
    "rd_y_mm",
    "rd_speed_cms",
    "rd_pixel_distance_mm",
    "rd_distance_cm",
    "rd_angle_deg",
    "rd_raw_x",
    "rd_raw_y",
    "rd_raw_speed",
    "c4001_ok",
    "c4001_targets",
    "c4001_range_m",
    "c4001_speed_mps",
    "c4001_energy"
]

# repetition_id is added before the original 17 columns.
COLUMNS = ["repetition_id"] + SENSOR_COLUMNS

# ==================================================
# GLOBAL VARIABLES
# ==================================================

ser = None
connected = False
recording = False

data_queue = queue.Queue()

csv_file = None
csv_writer = None
current_csv_path = None

selected_activity = "No Person"
current_repetition = 0

total_samples = 0
received_rows = 0
invalid_rows = 0

activity_counts = {
    activity: 0 for activity in ACTIVITIES
}

last_flush = time.time()

# ==================================================
# WINDOW
# ==================================================

root = tk.Tk()
root.title("ESP32 Radar Dataset Collector")
root.geometry("520x620")
root.resizable(False, False)
root.configure(bg="#eeeeee")

# ==================================================
# FILE HELPERS
# ==================================================

def activity_filename(activity):
    safe_name = activity.replace(" ", "_")
    return SAVE_DIR / f"{safe_name}.csv"


def get_next_repetition(activity):
    """
    Find the highest existing repetition_id
    and return the next one.
    """

    path = activity_filename(activity)

    if not path.exists():
        return 1

    max_id = 0

    try:
        with open(
            path,
            "r",
            newline="",
            encoding="utf-8"
        ) as f:

            reader = csv.DictReader(f)

            if reader.fieldnames != COLUMNS:
                raise ValueError(
                    f"Old or incompatible CSV format: {path.name}\n"
                    "Please use a new empty dataset folder."
                )

            for row in reader:
                try:
                    rep_id = int(row["repetition_id"])
                    max_id = max(max_id, rep_id)
                except (ValueError, TypeError, KeyError):
                    continue

    except Exception:
        raise

    return max_id + 1


def open_activity_csv(activity):
    """
    Open the selected activity file in append mode.
    Create a header only if the file is new.
    """

    global csv_file, csv_writer
    global current_csv_path, current_repetition

    current_csv_path = activity_filename(activity)

    current_repetition = get_next_repetition(activity)

    file_exists = current_csv_path.exists()
    file_has_data = (
        file_exists and current_csv_path.stat().st_size > 0
    )

    csv_file = open(
        current_csv_path,
        "a",
        newline="",
        encoding="utf-8"
    )

    csv_writer = csv.writer(csv_file)

    if not file_has_data:
        csv_writer.writerow(COLUMNS)
        csv_file.flush()


def close_csv():
    global csv_file, csv_writer

    if csv_file:
        try:
            csv_file.flush()
            csv_file.close()
        except Exception:
            pass

    csv_file = None
    csv_writer = None


# ==================================================
# SERIAL PORT
# ==================================================

def refresh_ports():

    ports = [
        p.device
        for p in serial.tools.list_ports.comports()
    ]

    port_box["values"] = ports

    if ports and port_var.get() not in ports:
        port_var.set(ports[0])

    elif not ports:
        port_var.set("")


def connect_device():

    global ser, connected

    if connected:
        return

    port = port_var.get()

    if not port:
        messagebox.showerror(
            "Connection Error",
            "Select a COM port first."
        )
        return

    try:
        ser = serial.Serial(
            port,
            BAUD_RATE,
            timeout=0.5
        )

        time.sleep(2)
        ser.reset_input_buffer()

        connected = True

        connect_button.config(state="disabled")
        disconnect_button.config(state="normal")
        start_button.config(state="normal")

        status_label.config(
            text=f"CONNECTED: {port}",
            fg="green"
        )

        message_label.config(
            text="Connected. Waiting for sensor data."
        )

        threading.Thread(
            target=serial_reader,
            daemon=True
        ).start()

    except Exception as e:

        connected = False
        ser = None

        messagebox.showerror(
            "Connection Error",
            str(e)
        )


def disconnect_device():

    global ser, connected

    if recording:
        stop_recording()

    connected = False

    try:
        if ser and ser.is_open:
            ser.close()
    except Exception:
        pass

    ser = None

    connect_button.config(state="normal")
    disconnect_button.config(state="disabled")
    start_button.config(state="disabled")
    stop_button.config(state="disabled")

    status_label.config(
        text="NOT CONNECTED",
        fg="red"
    )

    message_label.config(
        text="ESP32 disconnected."
    )


def serial_reader():

    global connected

    connection = ser

    while (
        connected
        and connection is not None
        and connection.is_open
    ):

        try:
            line = connection.readline().decode(
                "utf-8",
                errors="replace"
            ).strip()

            if line:
                data_queue.put(line)

        except Exception as e:

            data_queue.put(
                "SERIAL ERROR: " + str(e)
            )

            break


def send_command(command):

    if connected and ser and ser.is_open:

        try:
            ser.write(
                (command + "\n").encode("utf-8")
            )

        except Exception as e:

            data_queue.put(
                "COMMAND ERROR: " + str(e)
            )


# ==================================================
# ACTIVITY SELECTION
# ==================================================

def select_activity(activity):

    global selected_activity

    if recording:
        messagebox.showwarning(
            "Recording Active",
            "Stop recording before changing activity."
        )
        return

    selected_activity = activity

    current_activity_label.config(
        text=f"CURRENT ACTIVITY: {activity}"
    )

    if connected:
        send_command("ACTIVITY," + activity)

    for name, button in activity_buttons.items():

        if name == activity:
            button.config(
                bg="#bde5bd",
                relief="sunken"
            )
        else:
            button.config(
                bg="#f0f0f0",
                relief="raised"
            )


# ==================================================
# RECORDING
# ==================================================

def start_recording():

    global recording
    global total_samples, received_rows, invalid_rows
    global activity_counts, last_flush

    if not connected:
        messagebox.showwarning(
            "Warning",
            "Connect ESP32 first."
        )
        return

    if recording:
        return

    try:

        # Open the permanent activity CSV.
        open_activity_csv(selected_activity)

        # Reset counters for this recording session.
        total_samples = 0
        received_rows = 0
        invalid_rows = 0

        activity_counts = {
            activity: 0 for activity in ACTIVITIES
        }

        last_flush = time.time()

        update_counts()

        # Send activity and START commands.
        send_command(
            "ACTIVITY," + selected_activity
        )

        time.sleep(0.05)

        # Clear old queued data before starting a new repetition.
        while not data_queue.empty():
            try:
                data_queue.get_nowait()
            except queue.Empty:
                break

        recording = True

        send_command("START")

        start_button.config(state="disabled")
        stop_button.config(state="normal")

        for button in activity_buttons.values():
            button.config(state="disabled")

        recording_label.config(
            text="RECORDING: ON",
            fg="green"
        )

        csv_label.config(
            text=f"FILE: {current_csv_path.name}"
        )

        repetition_label.config(
            text=f"REPETITION: {current_repetition}"
        )

        message_label.config(
            text=(
                f"Recording {selected_activity} - "
                f"Repetition {current_repetition}"
            )
        )

    except Exception as e:

        recording = False
        close_csv()

        messagebox.showerror(
            "Recording Error",
            str(e)
        )


def stop_recording():

    global recording

    if not recording:
        return

    send_command("STOP")

    recording = False

    close_csv()

    start_button.config(state="normal")
    stop_button.config(state="disabled")

    for button in activity_buttons.values():
        button.config(state="normal")

    recording_label.config(
        text="RECORDING: OFF",
        fg="red"
    )

    message_label.config(
        text=(
            f"Repetition {current_repetition} completed. "
            f"Saved {total_samples} samples."
        )
    )


# ==================================================
# COUNTERS
# ==================================================

def update_counts():

    total_label.config(
        text=f"TOTAL SAMPLES: {total_samples}"
    )

    received_label.config(
        text=f"DATA ROWS RECEIVED: {received_rows}"
    )

    invalid_label.config(
        text=f"INVALID ROWS: {invalid_rows}"
    )

    for activity in ACTIVITIES:

        count_labels[activity].config(
            text=f"{activity_counts[activity]} samples"
        )


# ==================================================
# DATA PROCESSING
# ==================================================

def process_data_line(line):

    global total_samples
    global received_rows, invalid_rows
    global last_flush

    if line.startswith("SERIAL ERROR:"):
        message_label.config(text=line[:100])
        return

    if line.startswith("COMMAND ERROR:"):
        message_label.config(text=line[:100])
        return

    if not line.startswith("DATA,"):
        message_label.config(text=line[:100])
        return

    received_rows += 1

    received_label.config(
        text=f"DATA ROWS RECEIVED: {received_rows}"
    )

    if not recording or csv_writer is None:
        return

    try:

        # Remove DATA prefix.
        values = next(csv.reader([line]))[1:]

        # Expect exactly 17 sensor columns.
        if len(values) != len(SENSOR_COLUMNS):

            invalid_rows += 1

            invalid_label.config(
                text=f"INVALID ROWS: {invalid_rows}"
            )

            message_label.config(
                text=(
                    f"Wrong format: received {len(values)} "
                    f"columns; expected {len(SENSOR_COLUMNS)}."
                )
            )
            return

        # Python activity selection is authoritative.
        values[1] = selected_activity

        if selected_activity not in activity_counts:

            invalid_rows += 1
            update_counts()
            return

        # Add repetition ID before sensor values.
        output_row = [
            current_repetition
        ] + values

        csv_writer.writerow(output_row)

        total_samples += 1
        activity_counts[selected_activity] += 1

        # Flush data periodically.
        if time.time() - last_flush >= 1:

            csv_file.flush()
            last_flush = time.time()

        update_counts()

        message_label.config(
            text=(
                f"Saving {selected_activity} | "
                f"Repetition {current_repetition}"
            )
        )

    except Exception as e:

        invalid_rows += 1
        update_counts()

        message_label.config(
            text=f"Data processing error: {e}"
        )


def process_queue():

    while True:

        try:
            line = data_queue.get_nowait()

        except queue.Empty:
            break

        process_data_line(line)

    root.after(50, process_queue)


# ==================================================
# CLOSE APPLICATION
# ==================================================

def on_close():

    global connected, recording

    if recording:
        send_command("STOP")

    recording = False
    connected = False

    close_csv()

    try:
        if ser and ser.is_open:
            ser.close()
    except Exception:
        pass

    root.destroy()


# ==================================================
# GUI
# ==================================================

title_label = tk.Label(
    root,
    text="RADAR DATA COLLECTOR",
    font=("Arial", 14, "bold"),
    bg="#eeeeee"
)
title_label.pack(pady=(6, 3))


# CONNECTION FRAME

connection_frame = tk.LabelFrame(
    root,
    text="ESP32 CONNECTION",
    font=("Arial", 9, "bold"),
    bg="#eeeeee",
    padx=5,
    pady=4
)
connection_frame.pack(
    fill="x",
    padx=8,
    pady=3
)

port_var = tk.StringVar()

port_box = ttk.Combobox(
    connection_frame,
    textvariable=port_var,
    width=13,
    state="readonly",
    font=("Arial", 8)
)
port_box.grid(row=0, column=0, padx=3)

refresh_button = tk.Button(
    connection_frame,
    text="REFRESH",
    font=("Arial", 8),
    command=refresh_ports
)
refresh_button.grid(row=0, column=1, padx=3)

connect_button = tk.Button(
    connection_frame,
    text="CONNECT",
    font=("Arial", 8, "bold"),
    bg="#bde5bd",
    command=connect_device
)
connect_button.grid(row=0, column=2, padx=3)

disconnect_button = tk.Button(
    connection_frame,
    text="DISCONNECT",
    font=("Arial", 8),
    command=disconnect_device,
    state="disabled"
)
disconnect_button.grid(row=0, column=3, padx=3)


# STATUS

status_label = tk.Label(
    root,
    text="NOT CONNECTED",
    font=("Arial", 9, "bold"),
    fg="red",
    bg="#eeeeee"
)
status_label.pack(pady=2)


# RECORDING CONTROLS

control_frame = tk.Frame(root, bg="#eeeeee")
control_frame.pack(pady=4)

start_button = tk.Button(
    control_frame,
    text="START RECORDING",
    font=("Arial", 9, "bold"),
    width=18,
    bg="#bde5bd",
    command=start_recording,
    state="disabled"
)
start_button.grid(row=0, column=0, padx=5)

stop_button = tk.Button(
    control_frame,
    text="STOP RECORDING",
    font=("Arial", 9, "bold"),
    width=18,
    bg="#f2baba",
    command=stop_recording,
    state="disabled"
)
stop_button.grid(row=0, column=1, padx=5)


# COUNTER FRAME

counter_frame = tk.LabelFrame(
    root,
    text="LIVE DATA COUNTER",
    font=("Arial", 9, "bold"),
    bg="#eeeeee",
    padx=5,
    pady=3
)
counter_frame.pack(
    fill="x",
    padx=8,
    pady=3
)

total_label = tk.Label(
    counter_frame,
    text="TOTAL SAMPLES: 0",
    font=("Arial", 16, "bold"),
    fg="darkgreen",
    bg="#eeeeee"
)
total_label.pack(pady=1)

received_label = tk.Label(
    counter_frame,
    text="DATA ROWS RECEIVED: 0",
    font=("Arial", 8),
    bg="#eeeeee"
)
received_label.pack()

invalid_label = tk.Label(
    counter_frame,
    text="INVALID ROWS: 0",
    font=("Arial", 8),
    fg="red",
    bg="#eeeeee"
)
invalid_label.pack()

recording_label = tk.Label(
    counter_frame,
    text="RECORDING: OFF",
    font=("Arial", 9, "bold"),
    fg="red",
    bg="#eeeeee"
)
recording_label.pack(pady=1)

csv_label = tk.Label(
    counter_frame,
    text="FILE: Not created",
    font=("Arial", 8),
    bg="#eeeeee"
)
csv_label.pack(pady=1)

repetition_label = tk.Label(
    counter_frame,
    text="REPETITION: -",
    font=("Arial", 9, "bold"),
    bg="#eeeeee"
)
repetition_label.pack(pady=1)


# ACTIVITY GRID

activity_frame = tk.LabelFrame(
    root,
    text="SELECT ACTIVITY",
    font=("Arial", 9, "bold"),
    bg="#eeeeee",
    padx=4,
    pady=3
)
activity_frame.pack(
    fill="x",
    padx=8,
    pady=3
)

activity_buttons = {}
count_labels = {}

for i, activity in enumerate(ACTIVITIES):

    row = i // 3
    col = i % 3

    cell = tk.Frame(
        activity_frame,
        bg="#eeeeee"
    )

    cell.grid(
        row=row,
        column=col,
        padx=3,
        pady=3,
        sticky="nsew"
    )

    button = tk.Button(
        cell,
        text=activity,
        font=("Arial", 8, "bold"),
        width=15,
        height=1,
        command=lambda a=activity: select_activity(a)
    )
    button.pack(fill="x")

    count_label = tk.Label(
        cell,
        text="0 samples",
        font=("Arial", 8, "bold"),
        fg="#1565a8",
        bg="#eeeeee"
    )
    count_label.pack()

    activity_buttons[activity] = button
    count_labels[activity] = count_label

for col in range(3):
    activity_frame.grid_columnconfigure(
        col,
        weight=1
    )


# CURRENT ACTIVITY

current_activity_label = tk.Label(
    root,
    text="CURRENT ACTIVITY: No Person",
    font=("Arial", 9, "bold"),
    bg="#eeeeee"
)
current_activity_label.pack(pady=2)


# MESSAGE

message_label = tk.Label(
    root,
    text="Connect ESP32 to begin.",
    font=("Arial", 8),
    fg="blue",
    bg="#eeeeee",
    wraplength=500
)
message_label.pack(pady=3)


# ==================================================
# START APPLICATION
# ==================================================

refresh_ports()
select_activity("No Person")
update_counts()

root.after(50, process_queue)

root.protocol(
    "WM_DELETE_WINDOW",
    on_close
)

root.mainloop()
