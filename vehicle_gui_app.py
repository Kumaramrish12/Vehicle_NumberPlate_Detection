# Vehicle & License Plate Detection with Auto-Registration
# Every detected plate is saved into DB + TXT + Registered list

import tkinter as tk
from tkinter import messagebox, Label, Frame, Text, Scrollbar, RIGHT, Y, BOTH, OptionMenu, StringVar
from tkinter import ttk
import os
import csv
import cv2
from PIL import Image, ImageTk
import easyocr
from ultralytics import YOLO
import threading
import time
import json
from datetime import datetime
import sqlite3
import difflib

# ----------------- Config -----------------
USERS_FILE = 'users.csv'
DB_PATH = "plates.db"   # SQLite DB path

# ----------------- Login and Register -----------------
if not os.path.exists(USERS_FILE):
    with open(USERS_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['username', 'password'])

def register_user(username, password):
    with open(USERS_FILE, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if row and row[0] == username:
                return False
    with open(USERS_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([username, password])
    return True

def login_user(username, password):
    with open(USERS_FILE, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if row and row[0] == username and row[1] == password:
                return True
    return False

# ----------------- Detection Variables -----------------
camera_sources = {
    "Sample Video": "sample_video.mp4"
}
selected_source = None
cap = None
frame_count = 0
plate_records = []
os.makedirs("detected_plates", exist_ok=True)
os.makedirs("detected_vehicles", exist_ok=True)

# ✅ Models
vehicle_model = YOLO("yolov8n.pt")       # Vehicle detection
plate_model = YOLO("models/best.pt")     # Your trained license plate model
ocr_reader = easyocr.Reader(['en'])

# ----------------- Plate Storage (DB + TXT) -----------------
def save_plate_to_db(plate):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE IF NOT EXISTS detected_plates (id INTEGER PRIMARY KEY AUTOINCREMENT, plate TEXT UNIQUE)")
        cursor.execute("INSERT OR IGNORE INTO detected_plates (plate) VALUES (?)", (plate,))
        conn.commit()
        conn.close()
    except Exception as e:
        print("⚠️ Could not save to DB:", e)

def save_plate_to_txt(plate):
    txt_file = "detected_plates.txt"
    existing = set()
    if os.path.exists(txt_file):
        with open(txt_file, "r") as f:
            existing = {line.strip().upper() for line in f}
    if plate not in existing:
        with open(txt_file, "a") as f:
            f.write(plate + "\n")

def auto_register_plate(plate):
    """Save plate into registered_vehicles so it's considered REGISTERED next time"""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE IF NOT EXISTS registered_vehicles (id INTEGER PRIMARY KEY AUTOINCREMENT, plate TEXT UNIQUE)")
        cursor.execute("INSERT OR IGNORE INTO registered_vehicles (plate) VALUES (?)", (plate,))
        conn.commit()
        conn.close()
        registered_plates_db.add(plate)  # update memory
    except Exception as e:
        print("⚠️ Could not save to registered_vehicles:", e)

# ----------------- Registered Plates -----------------
def load_registered_from_db():
    plates = set()
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE IF NOT EXISTS registered_vehicles (id INTEGER PRIMARY KEY AUTOINCREMENT, plate TEXT UNIQUE)")
        cursor.execute("SELECT plate FROM registered_vehicles")
        rows = cursor.fetchall()
        for r in rows:
            plate = ''.join(filter(str.isalnum, r[0].strip().upper()))
            if plate:
                plates.add(plate)
        conn.close()
    except Exception as e:
        print("⚠️ SQLite load failed:", e)
    return plates

registered_plates_db = load_registered_from_db()
registered_plates_txt = set()

if os.path.exists("registered_plates.txt"):
    with open("registered_plates.txt", "r") as f:
        for line in f:
            plate = ''.join(filter(str.isalnum, line.strip().upper()))
            if plate:
                registered_plates_txt.add(plate)

def is_registered_plate(plate):
    # Exact match check
    if plate in registered_plates_db or plate in registered_plates_txt:
        return True
    
    # Fuzzy DB check
    match_db = difflib.get_close_matches(plate, registered_plates_db, n=1, cutoff=0.75)
    if match_db:
        return True
    
    # Fuzzy TXT check
    match_txt = difflib.get_close_matches(plate, registered_plates_txt, n=1, cutoff=0.75)
    if match_txt:
        return True

    return False

# ----------------- Save JSON -----------------
def save_json_files(plates, start_time, end_time):
    os.makedirs("json", exist_ok=True)
    interval_data = {
        "Start Time": start_time,
        "End Time": end_time,
        "License Plates": list(plates)
    }
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    with open(f"json/output_{timestamp}.json", "w") as f:
        json.dump(interval_data, f, indent=2)

    cumulative_file = "json/LicensePlateData.json"
    if os.path.exists(cumulative_file):
        with open(cumulative_file, "r") as f:
            cumulative_data = json.load(f)
    else:
        cumulative_data = []

    cumulative_data.append(interval_data)
    with open(cumulative_file, "w") as f:
        json.dump(cumulative_data, f, indent=2)

# ----------------- Core Logic -----------------
def update_gallery(gallery_frame):
    for widget in gallery_frame.winfo_children():
        widget.destroy()
    images = sorted([f for f in os.listdir("detected_plates") if f.endswith('.jpg')], reverse=True)[:5]
    for img_file in images:
        img_path = os.path.join("detected_plates", img_file)
        img = Image.open(img_path)
        img = img.resize((120, 60))
        img_tk = ImageTk.PhotoImage(img)
        lbl = Label(gallery_frame, image=img_tk)
        lbl.image = img_tk
        lbl.pack(pady=2)

def process_frame():
    global frame_count, cap
    plate_buffer = set()
    start_interval_time = time.time()
    source_type = camera_sources[selected_source.get()]
    is_video = str(source_type).endswith(('.mp4', '.avi'))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            if is_video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                continue

        frame = cv2.resize(frame, (640, 360))
        out = frame.copy()
        frame_count += 1

        vehicle_preds = vehicle_model(frame)[0]
        plate_preds = plate_model(frame)[0]

        # Vehicle detection
        for box in vehicle_preds.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            label = vehicle_model.names[cls]
            if label in ['car', 'bus', 'truck', 'motorcycle', 'bicycle']:
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(out, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Plate detection
        for box in plate_preds.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            plate_crop = frame[y1:y2, x1:x2]
            if plate_crop.size > 0:
                gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
                blur = cv2.bilateralFilter(gray, 11, 17, 17)
                adaptive = cv2.adaptiveThreshold(blur, 255,
                                                 cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                 cv2.THRESH_BINARY, 11, 2)
                result = ocr_reader.readtext(adaptive)
                if result:
                    text = result[0][1].upper()
                    text = ''.join(filter(str.isalnum, text))  # normalize OCR result
                    if text:
                        plate_buffer.add(text)

                        # ✅ Auto-register detected plate
                        save_plate_to_db(text)       # history
                        save_plate_to_txt(text)      # history
                        auto_register_plate(text)    # register

                        # ✅ Registered check (plain text)
                        is_registered = is_registered_plate(text)
                        status = "REGISTERED [OK]" if is_registered else "NOT REGISTERED [X]"

                        plate_records.append([frame_count, text, conf, x1, y1, x2, y2, status])
                        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        cv2.putText(out, f"{text} ({status})", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

                        cv2.imwrite(f"detected_plates/frame_{frame_count}_{text}.jpg", plate_crop)

                        info_text.insert(tk.END,
                                         f"Frame {frame_count}\nPlate: {text}\n"
                                         f"Confidence: {conf:.2f}\nStatus: {status}\n---\n")
                        info_text.see(tk.END)
                        update_gallery(gallery_frame)

        img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)))
        video_label.imgtk = img
        video_label.configure(image=img)

        current_time = time.time()
        if current_time - start_interval_time >= 10 and plate_buffer:
            start_iso = datetime.fromtimestamp(start_interval_time).isoformat()
            end_iso = datetime.fromtimestamp(current_time).isoformat()
            save_json_files(plate_buffer, start_iso, end_iso)
            plate_buffer.clear()
            start_interval_time = current_time

# ----------------- Admin Panel -----------------
def show_admin_panel():
    if not os.path.exists("json/LicensePlateData.json"):
        messagebox.showinfo("No Data", "No detection data available yet.")
        return

    with open("json/LicensePlateData.json", "r") as f:
        data = json.load(f)

    admin_win = tk.Toplevel()
    admin_win.title("Admin Panel - Detection Logs")
    admin_win.geometry("600x400")
    admin_win.configure(bg="#e6f0fa")

    text_area = Text(admin_win, wrap='word', font=("Arial", 10))
    text_area.pack(fill=BOTH, expand=True)

    scroll = Scrollbar(admin_win, command=text_area.yview)
    scroll.pack(side=RIGHT, fill=Y)
    text_area.config(yscrollcommand=scroll.set)

    for entry in data:
        text_area.insert(tk.END, f"Start Time: {entry['Start Time']}\n")
        text_area.insert(tk.END, f"End Time: {entry['End Time']}\n")
        text_area.insert(tk.END, f"Detected Plates: {', '.join(entry['License Plates'])}\n")
        text_area.insert(tk.END, "-"*50 + "\n")

# ----------------- GUI Setup -----------------
def launch_main_gui():
    global cap, video_label, info_text, gallery_frame, selected_source

    root = tk.Tk()
    root.title("🚗 Vehicle & License Plate Detection")
    root.geometry("1200x800")
    root.configure(bg="#e6f0fa")  # Consistent background

    # Style for buttons
    style = ttk.Style()
    style.configure("TButton", font=("Segoe UI", 11, "bold"), padding=8)
    style.map("TButton",
              background=[("active", "#cce0ff")],
              relief=[("pressed", "sunken")])

    top_frame = Frame(root, bg="#e6f0fa")
    top_frame.pack(side="top", fill=BOTH, expand=True)

    video_frame = Frame(top_frame, bg="#e6f0fa")
    video_frame.pack(side="left", padx=10, pady=10)

    info_frame = Frame(top_frame, bg="#e6f0fa")
    info_frame.pack(side="right", fill=BOTH, expand=True)

    bottom_frame = Frame(root, bg="#e6f0fa")
    bottom_frame.pack(side="bottom", fill=BOTH)

    video_label = Label(video_frame, bg="#e6f0fa")
    video_label.pack()

    info_text = Text(info_frame, height=30, width=45, wrap='word')
    info_text.pack(side="left", fill=BOTH, expand=True)

    scroll = Scrollbar(info_frame, command=info_text.yview)
    scroll.pack(side=RIGHT, fill=Y)
    info_text.config(yscrollcommand=scroll.set)

    Label(bottom_frame, text="Choose Camera Source:", bg="#e6f0fa", font=("Segoe UI", 11, "bold")).pack()
    selected_source = StringVar(root)
    selected_source.set("Sample Video")
    dropdown = ttk.OptionMenu(bottom_frame, selected_source, *camera_sources.keys())
    dropdown.pack(pady=5)

    btn_frame = Frame(bottom_frame, bg="#e6f0fa")
    btn_frame.pack(pady=10)

    ttk.Button(btn_frame, text="▶ Start", command=lambda: start_camera()).grid(row=0, column=0, padx=8)
    ttk.Button(btn_frame, text="❌ Exit", command=root.destroy).grid(row=0, column=1, padx=8)
    ttk.Button(btn_frame, text="📂 Admin Panel", command=show_admin_panel).grid(row=0, column=2, padx=8)

    Label(bottom_frame, text="Latest Plate Detections:", bg="#e6f0fa", font=("Segoe UI", 11, "bold")).pack(pady=5)
    gallery_frame = Frame(bottom_frame, bg="#e6f0fa")
    gallery_frame.pack()

    root.mainloop()

def start_camera():
    global cap
    if cap:
        cap.release()
    source = camera_sources[selected_source.get()]
    cap = cv2.VideoCapture(source)
    threading.Thread(target=process_frame, daemon=True).start()

# ----------------- Attractive Login Window -----------------
def show_login_window():
    login_root = tk.Tk()
    login_root.title("Login / Register")
    login_root.geometry("400x320")
    login_root.configure(bg="#e6f0fa")  # 🔹 Background theme

    # Center window
    screen_w = login_root.winfo_screenwidth()
    screen_h = login_root.winfo_screenheight()
    x = int((screen_w/2) - (400/2))
    y = int((screen_h/2) - (320/2))
    login_root.geometry(f"400x320+{x}+{y}")

    # Style
    style = ttk.Style()
    style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=6)
    style.configure("TLabel", font=("Segoe UI", 11))
    style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"))

    # Header
    ttk.Label(login_root, text="🚗 Vehicle Detection System", style="Header.TLabel", background="#e6f0fa").pack(pady=15)

    # Username
    ttk.Label(login_root, text="Username:", background="#e6f0fa").pack(pady=2)
    username_entry = ttk.Entry(login_root, width=30)
    username_entry.pack(pady=5)

    # Password + Show/Hide
    ttk.Label(login_root, text="Password:", background="#e6f0fa").pack(pady=2)
    password_frame = Frame(login_root, bg="#e6f0fa")
    password_frame.pack(pady=5)

    password_entry = ttk.Entry(password_frame, show="*", width=27)
    password_entry.grid(row=0, column=0)

    show_pass = tk.BooleanVar(value=False)

    def toggle_password():
        if show_pass.get():
            password_entry.config(show="")
            toggle_btn.config(text="🙈 Hide")
        else:
            password_entry.config(show="*")
            toggle_btn.config(text="👁️ Show")
        show_pass.set(not show_pass.get())

    toggle_btn = ttk.Button(password_frame, text="👁️ Show", width=8, command=toggle_password)
    toggle_btn.grid(row=0, column=1, padx=5)

    # Buttons
    def login():
        if login_user(username_entry.get(), password_entry.get()):
            login_root.destroy()
            launch_main_gui()
        else:
            messagebox.showerror("Login Failed", "Invalid username or password.")

    def register():
        if register_user(username_entry.get(), password_entry.get()):
            messagebox.showinfo("Success", "Registered successfully.")
        else:
            messagebox.showerror("Error", "Username already exists.")

    btn_frame = Frame(login_root, bg="#e6f0fa")
    btn_frame.pack(pady=15)

    ttk.Button(btn_frame, text="Login", command=login).grid(row=0, column=0, padx=8)
    ttk.Button(btn_frame, text="Register", command=register).grid(row=0, column=1, padx=8)

    login_root.mainloop()

# ----------------- Run App -----------------
if __name__ == "__main__":
    show_login_window()
