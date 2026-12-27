import customtkinter as ctk
from PIL import Image, ImageTk
import cv2
import face_recognition
import numpy as np
import pandas as pd
import os
import time
import pickle  # Encodings သိမ်းဆည်းရန်
from datetime import datetime

# --- CONFIGURATION & SETUP ---
KNOWN_FACES_DIR = "known_faces"
UNKNOWN_FACES_DIR = "unknown_faces"
DB_FILE = "known.csv"
LOG_FILE = "University_entry_log.csv"
UNKNOWN_LOG_FILE = "unknown_log.csv"
CACHE_FILE = "face_encodings_cache.pkl"  # Cache ဖိုင်အမည်

# ပုံသိမ်းမယ့် အချိန်ခြားနားချက် (စက္ကန့်)
LOG_DELAY_SECONDS = 60
CLEANUP_INTERVAL = 1800

# Folder & File Initialization
for folder in [KNOWN_FACES_DIR, UNKNOWN_FACES_DIR]:
    if not os.path.exists(folder): os.makedirs(folder)

for f in [LOG_FILE, UNKNOWN_LOG_FILE]:
    if not os.path.exists(f):
        pd.DataFrame(columns=["ID", "Name", "Role", "Date", "Time", "Status", "Image_Path"]).to_csv(f, index=False)


# --- APP CLASS ---
class SmartAttendanceDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Smart Face Recognition Dashboard")
        self.geometry("1250x750")
        ctk.set_appearance_mode("Dark")

        # Variables
        self.last_logged_times = {}
        self.temp_unknown_encodings = []
        self.temp_unknown_ids = []
        self.unknown_count = {}
        self.last_capture_time = {}
        self.last_cleanup_time = time.time()
        self.process_this_frame = True

        # GUI Update Variables
        self.face_locations = []
        self.face_names = []
        self.face_colors = []

        # Database Load
        self.load_database()

        # Camera Setup
        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.cap.read()

        # --- UI LAYOUT ---
        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # 1. Left Side: Video
        self.video_container = ctk.CTkFrame(self, fg_color="#1a1a1a", corner_radius=15)
        self.video_container.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")

        self.cam_label = ctk.CTkLabel(self.video_container, text="Starting Camera...")
        self.cam_label.pack(expand=True, fill="both", padx=10, pady=10)

        # 2. Right Side: Dashboard
        self.dash_side = ctk.CTkFrame(self, fg_color="#242424", corner_radius=0)
        self.dash_side.grid(row=0, column=1, sticky="nsew")

        self.lbl_title = ctk.CTkLabel(self.dash_side, text="LIVE MONITORING", font=("Segoe UI", 24, "bold"))
        self.lbl_title.pack(pady=(30, 5))

        self.lbl_clock = ctk.CTkLabel(self.dash_side, text="00:00:00", font=("Consolas", 18), text_color="#3498db")
        self.lbl_clock.pack(pady=5)

        self.stats_frame = ctk.CTkFrame(self.dash_side, fg_color="transparent")
        self.stats_frame.pack(pady=20, padx=20, fill="x")

        self.count_label = ctk.CTkLabel(self.stats_frame, text="Active Faces: 0", font=("Segoe UI", 14),
                                        fg_color="#333", corner_radius=10, height=45)
        self.count_label.pack(fill="x")

        self.log_list = ctk.CTkScrollableFrame(self.dash_side, label_text="Recent Detections",
                                               label_font=("Segoe UI", 12, "bold"))
        self.log_list.pack(expand=True, fill="both", padx=15, pady=10)

        self.btn_exit = ctk.CTkButton(self.dash_side, text="SHUTDOWN SYSTEM", fg_color="#e74c3c",
                                      hover_color="#c0392b", command=self.on_close)
        self.btn_exit.pack(pady=20, padx=20, fill="x")

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.run_logic)

    def load_database(self):
        # CSV Load
        try:
            self.df_db = pd.read_csv(DB_FILE, dtype={'ID': str})
            self.df_db['ID'] = self.df_db['ID'].str.strip()
        except:
            self.df_db = pd.DataFrame(columns=["ID", "Name", "Role"])

        self.known_face_encodings = []
        self.known_face_ids = []

        # ၁။ Cache ရှိမရှိ အရင်စစ်ဆေးမည်
        if os.path.exists(CACHE_FILE):
            print("⚡ Loading face encodings from cache... Please wait.")
            try:
                with open(CACHE_FILE, 'rb') as f:
                    data = pickle.load(f)
                    self.known_face_encodings = data['encodings']
                    self.known_face_ids = data['ids']
                print(f"✅ Loaded {len(self.known_face_encodings)} faces successfully from cache.")
                return
            except Exception as e:
                print(f"❌ Cache error: {e}. Re-scanning images...")

        # ၂။ Cache မရှိလျှင် ပုံများကို Encoding လုပ်မည်
        print("🔍 Scanning images from 'known_faces' folder...")
        for root, dirs, files in os.walk(KNOWN_FACES_DIR):
            for filename in files:
                if filename.lower().endswith((".jpg", ".png", ".jpeg")):
                    path = os.path.join(root, filename)
                    folder_name = os.path.basename(root)

                    if folder_name == KNOWN_FACES_DIR:
                        name_id = os.path.splitext(filename)[0].split('_')[0].strip()
                    else:
                        name_id = folder_name.strip()

                    try:
                        print(f"Encoding: {name_id}...")
                        img = face_recognition.load_image_file(path)
                        # Speed ပိုမြန်စေရန် ပုံကို အနည်းငယ်ချုံ့၍ encode လုပ်သည်
                        small_img = cv2.resize(img, (0, 0), fx=0.5, fy=0.5)
                        # load_database ထဲက face_encodings နေရာမှာ model ပေါင်းထည့်ခြင်း
                        encs = face_recognition.face_encodings(small_img, model="large")
                        if encs:
                            self.known_face_encodings.append(encs[0])
                            self.known_face_ids.append(name_id)
                    except Exception as e:
                        print(f"Error loading {path}: {e}")

        # ၃။ နောက်တစ်ကြိမ် မြန်စေရန် Cache အဖြစ် သိမ်းဆည်းမည်
        if self.known_face_encodings:
            with open(CACHE_FILE, 'wb') as f:
                pickle.dump({'encodings': self.known_face_encodings, 'ids': self.known_face_ids}, f)
            print(f"💾 Saved {len(self.known_face_encodings)} encodings to cache.")

    def save_log_to_csv(self, file_path, data):
        df = pd.DataFrame([data])
        df.to_csv(file_path, mode='a', header=not os.path.exists(file_path), index=False)

    def add_ui_log(self, name, role, status):
        color = "#2ecc71" if status == "Allowed" else "#e67e22"
        entry_time = datetime.now().strftime("%H:%M:%S")

        card = ctk.CTkFrame(self.log_list, fg_color="#2d2d2d", height=60)
        card.pack(fill="x", pady=3, padx=5)

        lbl_name = ctk.CTkLabel(card, text=f"{name} ({role})", font=("Segoe UI", 13, "bold"), text_color=color)
        lbl_name.pack(side="left", padx=15)

        lbl_time = ctk.CTkLabel(card, text=entry_time, font=("Segoe UI", 11), text_color="gray")
        lbl_time.pack(side="right", padx=15)

    def run_logic(self):
        ret, frame = self.cap.read()
        if not ret:
            self.after(10, self.run_logic)
            return

        frame = cv2.flip(frame, 1)

        # Cleanup Memory logic
        if time.time() - self.last_cleanup_time > CLEANUP_INTERVAL:
            self.temp_unknown_encodings.clear()
            self.temp_unknown_ids.clear()
            self.unknown_count.clear()
            self.last_cleanup_time = time.time()

        # Processing 1/4 size for performance
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        current_now = datetime.now()
        date_str = current_now.strftime("%Y-%m-%d")
        time_str = current_now.strftime("%H:%M:%S")

        if self.process_this_frame:
            self.face_locations = face_recognition.face_locations(rgb_small)
            face_encodings = face_recognition.face_encodings(rgb_small, self.face_locations)

            self.face_names = []
            self.face_colors = []

            for face_encoding, face_location in zip(face_encodings, self.face_locations):
                face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)

                name, role = "Unknown", "Visitor"
                color = (231, 76, 60)
                matched_id = None

                if len(face_distances) > 0:
                    best_match_idx = np.argmin(face_distances)
                    dist = face_distances[best_match_idx]

                    # Tolerance ကို 0.39 အထိ လျှော့ချလိုက်ပါပြီ (ပိုတိကျသွားအောင်)
                    if dist < 0.39:
                        matched_id = self.known_face_ids[best_match_idx]
                        user_info = self.df_db[self.df_db['ID'] == matched_id]
                        name = user_info.iloc[0]['Name'] if not user_info.empty else matched_id
                        role = user_info.iloc[0]['Role'] if not user_info.empty else "Member"
                        color = (46, 204, 113)
                        print(f"✅ REAL MATCH: {name} | Dist: {dist:.2f}")
                    else:
                        # 0.4 ထက်ကျော်ရင် Unknown လို့ပဲ ပြတ်ပြတ်သားသား သတ်မှတ်မယ်
                        print(f"❌ Unknown or Not Sure (Dist: {dist:.2f})")

                # --- ဤနေရာတွင် logic အမှားကို ပြင်ဆင်ထားသည် ---
                if matched_id:
                    # Known User Log သိမ်းဆည်းခြင်း
                    if matched_id not in self.last_logged_times or (
                            time.time() - self.last_logged_times[matched_id] > LOG_DELAY_SECONDS):
                        log_data = {"ID": matched_id, "Name": name, "Role": role, "Date": date_str, "Time": time_str,
                                    "Status": "Allowed"}
                        self.save_log_to_csv(LOG_FILE, log_data)
                        self.last_logged_times[matched_id] = time.time()
                        self.add_ui_log(name, role, "Allowed")
                else:
                    # Unknown handling logic
                    unk_matches = face_recognition.compare_faces(self.temp_unknown_encodings, face_encoding, 0.45)
                    if True in unk_matches:
                        unk_id = self.temp_unknown_ids[unk_matches.index(True)]
                    else:
                        unk_id = f"UNK_{current_now.strftime('%H%M%S')}"
                        self.temp_unknown_encodings.append(face_encoding)
                        self.temp_unknown_ids.append(unk_id)
                        self.unknown_count[unk_id] = 0


                    if self.unknown_count.get(unk_id, 0) < 5:
                        curr_time = time.time()
                        if curr_time - self.last_capture_time.get(unk_id, 0) > 2:
                            path = os.path.join(UNKNOWN_FACES_DIR, date_str)
                            if not os.path.exists(path): os.makedirs(path)

                            self.unknown_count[unk_id] += 1
                            img_path = os.path.join(path, f"{unk_id}_{self.unknown_count[unk_id]}.jpg")

                            t, r, b, l = [v * 4 for v in face_location]
                            face_img = frame[max(0, t - 50):b + 50, max(0, l - 50):r + 50]
                            if face_img.size > 0:
                                cv2.imwrite(img_path, face_img)
                                self.last_capture_time[unk_id] = curr_time
                                if self.unknown_count[unk_id] == 1:
                                    self.save_log_to_csv(UNKNOWN_LOG_FILE,
                                                         {"ID": unk_id, "Name": "Unknown", "Role": "Visitor",
                                                          "Date": date_str, "Time": time_str, "Status": "Recorded",
                                                          "Image_Path": img_path})
                                    self.add_ui_log("Unknown Face", "Visitor", "Recorded")
                self.face_names.append(name)
                self.face_colors.append(color)

        # Drawing Borders
        for (top, right, bottom, left), name, color in zip(self.face_locations, self.face_names, self.face_colors):
            top *= 4;
            right *= 4;
            bottom *= 4;
            left *= 4
            cv2.rectangle(frame, (left, top), (right, bottom), color[::-1], 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        # UI Updates
        self.count_label.configure(text=f"Detected Faces: {len(self.face_locations)}")
        self.lbl_clock.configure(text=current_now.strftime("%I:%M:%S %p"))

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(800, 600))
        self.cam_label.configure(image=ctk_img, text="")

        self.process_this_frame = not self.process_this_frame
        self.after(10, self.run_logic)

    def on_close(self):
        if self.cap.isOpened():
            self.cap.release()
        self.destroy()


if __name__ == "__main__":
    app = SmartAttendanceDashboard()
    app.mainloop()