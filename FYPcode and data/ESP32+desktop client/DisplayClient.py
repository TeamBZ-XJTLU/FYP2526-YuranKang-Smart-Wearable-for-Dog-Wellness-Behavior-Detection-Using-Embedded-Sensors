
import os

os.environ["TCL_LIBRARY"] = r"C:\Users\17370\AppData\Local\Programs\Python\Python313\tcl\tcl8.6"
os.environ["TK_LIBRARY"] = r"C:\Users\17370\AppData\Local\Programs\Python\Python313\tcl\tk8.6"


import socket
import threading
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox
import time
import math
from collections import deque


class EnergyCalculator:
    def __init__(self, weight_kg):
        self.weight_kg = weight_kg
        self.total_energy_kcal = 0.0
        self.last_update_time = time.time()
        self.overexertion_warned = False
        self.high_activity_count = 0

    def update(self, behavior, acc_mag):
        current_time = time.time()
        dt = current_time - self.last_update_time
        self.last_update_time = current_time
        if dt <= 0 or dt > 1.0:
            return 0.0
        energy = 0.01 * dt
        self.total_energy_kcal += energy
        if behavior in ["Walking", "Jumping", "Playing"]:
            self.high_activity_count += 1
        else:
            self.high_activity_count = 0
        return energy

    def check_overexertion(self, current_behavior):
        if self.high_activity_count >= 5 and not self.overexertion_warned:
            self.overexertion_warned = True
            return True, 0
        return False, 0

    def reset_warning(self):
        self.overexertion_warned = False
        self.high_activity_count = 0

    def get_total_energy(self):
        return self.total_energy_kcal


class BehaviorFilter:
    def __init__(self, debounce_count=4, jump_hold_time=1.0, jump_cooldown=5.0):
        self.debounce_count = debounce_count
        self.jump_hold_time = jump_hold_time
        self.jump_cooldown = jump_cooldown
        self.behavior_history = deque(maxlen=debounce_count)
        self.last_confirmed_behavior = "Standing"
        self.jump_end_time = 0
        self.is_in_jump_hold = False
        self.last_jump_time = 0
        self.jump_count = 0

    def update(self, raw_behavior):
        current_time = time.time()
        if self.is_in_jump_hold:
            if current_time < self.jump_end_time:
                return "Jumping"
            else:
                self.is_in_jump_hold = False
                self.behavior_history.clear()
                self.last_confirmed_behavior = "Standing"
        if raw_behavior == "Jumping":
            if current_time - self.last_jump_time < self.jump_cooldown:
                self.behavior_history.append("Ignore")
                return self.last_confirmed_behavior
            self.is_in_jump_hold = True
            self.jump_end_time = current_time + self.jump_hold_time
            self.last_jump_time = current_time
            self.jump_count += 1
            self.behavior_history.clear()
            return "Jumping"
        self.behavior_history.append(raw_behavior)
        if len(self.behavior_history) == self.debounce_count:
            first = self.behavior_history[0]
            if all(b == first for b in self.behavior_history) and first != self.last_confirmed_behavior:
                self.last_confirmed_behavior = first
        return self.last_confirmed_behavior

    def get_jump_count(self):
        return self.jump_count


class UDPReceiver:
    def __init__(self, callback, port=8888):
        self.callback = callback
        self.port = port
        self.sock = None
        self.running = False
        self.thread = None

    def start(self):
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(('0.0.0.0', self.port))
            self.sock.settimeout(1.0)
            self.running = True
            self.thread = threading.Thread(target=self._receive_loop, daemon=True)
            self.thread.start()
            self.callback("status", f"✅ UDP listening started, port {self.port}")
            return True
        except Exception as e:
            self.callback("status", f"❌ UDP start failed: {str(e)[:30]}")
            return False

    def _receive_loop(self):
        while self.running and self.sock:
            try:
                data, _ = self.sock.recvfrom(1024)
                if data:
                    line = data.decode('utf-8', errors='ignore').strip()
                    if line:
                        self.callback("data", line)
            except socket.timeout:
                pass
            except:
                break

    def stop(self):
        self.running = False
        if self.sock:
            try:
                self.sock.close()
            except:
                pass
        self.callback("status", "⏸ UDP stopped")


class UDPCommander:
    def __init__(self, port=8889):
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    def send(self, cmd):
        try:
            self.sock.sendto(cmd.encode(), ('255.255.255.255', self.port))
            return True
        except:
            return False


class DataCollectWindow:
    def __init__(self, parent_app):
        self.parent = parent_app
        self.window = tk.Toplevel(parent_app.window)
        self.window.title("Data Collection Mode")
        self.window.geometry("900x600")
        self.window.configure(bg="#1e1e2e")

        self.is_collecting = False
        self.raw_data_lines = []
        self.current_manual_label = "Standing"
        self.start_time = None

        self.behaviors = ["Standing", "Sitting", "Walking", "Jumping", "Lying Down", "Shaking Water", "Playing"]

        self.build_ui()
        self.window.protocol("WM_DELETE_WINDOW", self.on_close)

    def build_ui(self):
        title_label = tk.Label(self.window, text="📊 Data Collection Mode", font=("Microsoft YaHei", 18, "bold"), fg="#ffffff",
                               bg="#1e1e2e")
        title_label.pack(pady=15)

        control_frame = tk.Frame(self.window, bg="#1e1e2e")
        control_frame.pack(fill="x", padx=30, pady=10)

        self.start_btn = tk.Button(control_frame, text="▶ Start Collecting", font=("Microsoft YaHei", 11), fg="#ffffff", bg="#2a6e2a",
                                   relief="flat", padx=20, pady=5, command=self.start_collect)
        self.start_btn.pack(side="left", padx=10)

        self.stop_btn = tk.Button(control_frame, text="⏹ Stop Collecting", font=("Microsoft YaHei", 11), fg="#ffffff", bg="#6e2a2a",
                                  relief="flat", padx=20, pady=5, command=self.stop_collect, state="disabled")
        self.stop_btn.pack(side="left", padx=10)

        self.clear_btn = tk.Button(control_frame, text="🗑 Clear Data", font=("Microsoft YaHei", 11), fg="#ffffff", bg="#5a5a5a",
                                   relief="flat", padx=20, pady=5, command=self.clear_data)
        self.clear_btn.pack(side="left", padx=10)

        self.export_btn = tk.Button(control_frame, text="💾 Save to File", font=("Microsoft YaHei", 11), fg="#ffffff",
                                    bg="#3a3a5e",
                                    relief="flat", padx=20, pady=5, command=self.export_to_file)
        self.export_btn.pack(side="left", padx=10)

        self.status_label = tk.Label(control_frame, text="Status: Not Collecting", font=("Microsoft YaHei", 11), fg="#888888",
                                     bg="#1e1e2e")
        self.status_label.pack(side="right", padx=10)

        main_frame = tk.Frame(self.window, bg="#1e1e2e")
        main_frame.pack(fill="both", expand=True, padx=30, pady=10)

        left_frame = tk.Frame(main_frame, bg="#2a2a3e")
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        tk.Label(left_frame, text="📋 Sensor Data Output", font=("Microsoft YaHei", 12, "bold"), fg="#ffffff", bg="#2a2a3e").pack(
            pady=8)

        text_frame = tk.Frame(left_frame, bg="#2a2a3e")
        text_frame.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.output_text = tk.Text(text_frame, font=("Consolas", 9), bg="#1a1a2e", fg="#00cc88", wrap="none")
        scrollbar = tk.Scrollbar(text_frame, command=self.output_text.yview)
        self.output_text.configure(yscrollcommand=scrollbar.set)

        self.output_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        right_frame = tk.Frame(main_frame, bg="#2a2a3e", width=200)
        right_frame.pack(side="right", fill="y", padx=(10, 0))
        right_frame.pack_propagate(False)

        tk.Label(right_frame, text="🏷️ Manual Label", font=("Microsoft YaHei", 12, "bold"), fg="#ffffff", bg="#2a2a3e").pack(
            pady=8)

        self.behavior_buttons = {}
        colors = {"Standing": "#00cc88", "Sitting": "#ffaa00", "Walking": "#00aaff", "Jumping": "#ff4444",
                  "Lying Down": "#aa66cc", "Shaking Water": "#66ccff", "Playing": "#ff9966"}

        for behavior in self.behaviors:
            btn = tk.Button(right_frame, text=behavior, font=("Microsoft YaHei", 12), fg="#ffffff", bg="#5a5a5a",
                            relief="flat", padx=20, pady=8, command=lambda b=behavior: self.set_manual_label(b))
            btn.pack(pady=5, fill="x", padx=20)
            self.behavior_buttons[behavior] = btn

        self.current_label_display = tk.Label(right_frame, text="Currently Selected: Standing", font=("Microsoft YaHei", 11, "bold"),
                                              fg="#00cc88", bg="#2a2a3e")
        self.current_label_display.pack(pady=15)

        self.count_label = tk.Label(right_frame, text="Data Count: 0", font=("Microsoft YaHei", 10),
                                    fg="#888888", bg="#2a2a3e")
        self.count_label.pack(pady=5)

        tk.Button(right_frame, text="🚪 Exit Collection Mode", font=("Microsoft YaHei", 11), fg="#ffffff", bg="#6e3a3a",
                  relief="flat", padx=20, pady=8, command=self.on_close).pack(pady=20, fill="x", padx=20)

        self.update_button_colors()

    def update_button_colors(self):
        colors = {"Standing": "#00cc88", "Sitting": "#ffaa00", "Walking": "#00aaff", "Jumping": "#ff4444",
                  "Lying Down": "#aa66cc", "Shaking Water": "#66ccff", "Playing": "#ff9966"}
        for b, btn in self.behavior_buttons.items():
            if b == self.current_manual_label:
                btn.config(bg=colors[b])
            else:
                btn.config(bg="#5a5a5a")
        self.current_label_display.config(text=f"Currently Selected: {self.current_manual_label}",
                                          fg=colors.get(self.current_manual_label, "#ffffff"))

    def set_manual_label(self, label):
        self.current_manual_label = label
        self.update_button_colors()
        print(f"🏷️ Manual label switched to: {label}")

    def start_collect(self):
        self.is_collecting = True
        self.start_time = time.time()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_label.config(text="Status: Collecting...", fg="#00cc88")
        print("📝 Start collecting data")

    def stop_collect(self):
        self.is_collecting = False
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_label.config(text=f"Status: Stopped (Total {len(self.raw_data_lines)} records)", fg="#888888")
        print(f"📝 Collection stopped, total {len(self.raw_data_lines)} records")

    def clear_data(self):
        self.raw_data_lines.clear()
        self.output_text.delete(1.0, tk.END)
        self.count_label.config(text="Data Count: 0")
        self.status_label.config(text="Status: Not Collecting", fg="#888888")
        print("🗑 Data cleared")

    def add_raw_data(self, line):
        if not self.is_collecting:
            return

        timestamp = time.time() - self.start_time if self.start_time else 0
        full_line = f"{timestamp:.2f}|{line}|{self.current_manual_label}"

        self.raw_data_lines.append(full_line)
        self.output_text.insert(tk.END, full_line + "\n")
        self.output_text.see(tk.END)
        self.count_label.config(text=f"Data Count: {len(self.raw_data_lines)}")
        print(full_line)

    def export_to_file(self):
        if not self.raw_data_lines:
            messagebox.showwarning("No Data", "No data to export")
            return

        desktop = os.path.join(os.path.expanduser("~"), "Desktop")
        filename = os.path.join(desktop, f"dog_data_{time.strftime('%Y%m%d_%H%M%S')}.txt")

        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(
                    "Time(s)|Accel X(g)|Accel Y(g)|Accel Z(g)|Gyro X(°/s)|Gyro Y(°/s)|Gyro Z(°/s)|Temp(°C)|Algorithm Label|Manual Label\n")
                for line in self.raw_data_lines:
                    f.write(line + "\n")
            messagebox.showinfo("Export Successful", f"Data saved to:\n{filename}")
            print(f"✅ Data exported: {filename}")
        except Exception as e:
            messagebox.showerror("Export Failed", f"Failed to save file:\n{str(e)}")

    def on_close(self):
        if self.is_collecting:
            self.stop_collect()
        self.window.destroy()
        self.parent.collect_window = None


class WeightInputDialog(simpledialog.Dialog):
    def __init__(self, parent):
        self.weight = None
        super().__init__(parent, title="Enter Dog Information")

    def body(self, master):
        tk.Label(master, text="Enter dog weight (kg):", font=("Microsoft YaHei", 12)).grid(row=0, column=0, padx=10, pady=10)
        self.entry = tk.Entry(master, font=("Microsoft YaHei", 12), width=15)
        self.entry.grid(row=0, column=1, padx=10, pady=10)
        self.entry.insert(0, "10")
        self.entry.focus()
        return self.entry

    def apply(self):
        try:
            self.weight = float(self.entry.get())
            if self.weight <= 0 or self.weight > 100:
                messagebox.showerror("Error", "Weight must be between 1-100 kg")
                self.weight = 10.0
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid number")
            self.weight = 10.0


class DogMonitorApp:
    def __init__(self):
        self.window = tk.Tk()
        self.window.title("Canine Behavior Monitoring System")
        self.window.geometry("500x720")
        self.window.configure(bg="#1e1e2e")

        self.window.withdraw()
        self.weight_kg = self.get_weight()
        if self.weight_kg is None:
            self.weight_kg = 10.0
        self.window.deiconify()

        self.energy_calculator = EnergyCalculator(self.weight_kg)
        self.behavior_filter = BehaviorFilter(debounce_count=4, jump_hold_time=1.0, jump_cooldown=5.0)
        self.udp_commander = UDPCommander(port=8889)

        self.raw_behavior = "Unknown"
        self.filtered_behavior = "Standing"
        self.current_acc = 1.0
        self.current_roll = 0.0
        self.collect_window = None

        self.build_ui()

        self.udp_receiver = UDPReceiver(self.handle_udp_data, port=8888)
        self.udp_receiver.start()

        self.update_timer_display()
        self.update_energy_display()

    def get_weight(self):
        dialog = WeightInputDialog(self.window)
        return dialog.weight

    def build_ui(self):
        title_frame = tk.Frame(self.window, bg="#1e1e2e", height=50)
        title_frame.pack(fill="x", pady=(15, 10))
        title_frame.pack_propagate(False)
        tk.Label(title_frame, text="🐕 Canine Behavior Monitoring System", font=("Microsoft YaHei", 22, "bold"), fg="#ffffff",
                 bg="#1e1e2e").pack(expand=True)

        info_text = f"Weight: {self.weight_kg:.1f}kg  |  UDP: 8888"
        self.info_label = tk.Label(self.window, text=info_text, font=("Microsoft YaHei", 10), fg="#888888", bg="#1e1e2e")
        self.info_label.pack()

        ttk.Separator(self.window, orient="horizontal").pack(fill="x", padx=30, pady=5)

        self.status_label = tk.Label(self.window, text="🔌 Starting...", font=("Microsoft YaHei", 13), fg="#aaaaaa",
                                     bg="#1e1e2e")
        self.status_label.pack(pady=5)

        ttk.Separator(self.window, orient="horizontal").pack(fill="x", padx=30, pady=5)

        behavior_frame = tk.Frame(self.window, bg="#1e1e2e")
        behavior_frame.pack(fill="both", expand=True, pady=(10, 5))

        self.icon_label = tk.Label(behavior_frame, text="🔄", font=("Segoe UI Emoji", 70), bg="#1e1e2e")
        self.icon_label.pack(pady=(5, 0))

        self.behavior_label = tk.Label(behavior_frame, text="Waiting for data...", font=("Microsoft YaHei", 40, "bold"), fg="#00cc88",
                                       bg="#1e1e2e")
        self.behavior_label.pack(pady=(0, 5))

        self.raw_label = tk.Label(behavior_frame, text="", font=("Microsoft YaHei", 9), fg="#666666", bg="#1e1e2e")
        self.raw_label.pack()

        self.hold_timer_label = tk.Label(behavior_frame, text="", font=("Microsoft YaHei", 10), fg="#ffaa00", bg="#1e1e2e")
        self.hold_timer_label.pack()

        self.jump_count_label = tk.Label(behavior_frame, text="Jump Count: 0", font=("Microsoft YaHei", 10), fg="#888888",
                                         bg="#1e1e2e")
        self.jump_count_label.pack(pady=(5, 0))

        energy_frame = tk.Frame(self.window, bg="#1e1e2e")
        energy_frame.pack(fill="x", pady=5)
        self.energy_label = tk.Label(energy_frame, text="Total Consumption: 0.0 kcal", font=("Microsoft YaHei", 10), fg="#00aaff",
                                     bg="#1e1e2e")
        self.energy_label.pack()

        self.warning_label = tk.Label(self.window, text="", font=("Microsoft YaHei", 11, "bold"), fg="#ff4444", bg="#1e1e2e",
                                      wraplength=400)
        self.warning_label.pack(pady=5)

        detail_frame = tk.Frame(self.window, bg="#2a2a3e")
        detail_frame.pack(fill="x", padx=50, pady=5)
        detail_inner = tk.Frame(detail_frame, bg="#2a2a3e")
        detail_inner.pack(pady=8)
        self.roll_label = tk.Label(detail_inner, text="Roll Angle: --°", font=("Microsoft YaHei", 11), fg="#bbbbbb", bg="#2a2a3e")
        self.roll_label.pack(side="left", padx=20)
        self.acc_label = tk.Label(detail_inner, text="Acceleration: --g", font=("Microsoft YaHei", 11), fg="#bbbbbb", bg="#2a2a3e")
        self.acc_label.pack(side="right", padx=20)

        ttk.Separator(self.window, orient="horizontal").pack(fill="x", padx=30, pady=5)

        func_frame = tk.Frame(self.window, bg="#1e1e2e")
        func_frame.pack(fill="x", padx=30, pady=10)

        buzzer_frame = tk.Frame(func_frame, bg="#1e1e2e")
        buzzer_frame.pack(side="left", padx=10)
        tk.Label(buzzer_frame, text="📢 Recall", font=("Microsoft YaHei", 10, "bold"), fg="#ffffff", bg="#1e1e2e").pack()
        btn_frame = tk.Frame(buzzer_frame, bg="#1e1e2e")
        btn_frame.pack(pady=3)
        tk.Button(btn_frame, text="🔊 On", font=("Microsoft YaHei", 9), fg="#ffffff", bg="#4a4a6e", relief="flat", padx=10,
                  command=self.buzzer_on).pack(side="left", padx=2)
        tk.Button(btn_frame, text="🔇 Off", font=("Microsoft YaHei", 9), fg="#ffffff", bg="#6e4a4a", relief="flat", padx=10,
                  command=self.buzzer_off).pack(side="left", padx=2)

        collect_frame = tk.Frame(func_frame, bg="#1e1e2e")
        collect_frame.pack(side="left", padx=20)
        tk.Label(collect_frame, text="📊 Collect", font=("Microsoft YaHei", 10, "bold"), fg="#ffffff", bg="#1e1e2e").pack()
        tk.Button(collect_frame, text="📝 Open Collection Window", font=("Microsoft YaHei", 9), fg="#ffffff", bg="#3a5a3a", relief="flat",
                  padx=15, pady=3, command=self.open_collect_window).pack(pady=3)

        bottom_frame = tk.Frame(self.window, bg="#1e1e2e")
        bottom_frame.pack(fill="x", pady=10)
        tk.Button(bottom_frame, text="🔄 Restart Listening", font=("Microsoft YaHei", 9), fg="#ffffff", bg="#3a3a5e", relief="flat",
                  padx=15, pady=5, command=self.restart_udp).pack(side="left", padx=5)
        tk.Button(bottom_frame, text="🔄 Reset Warning", font=("Microsoft YaHei", 9), fg="#ffffff", bg="#5e3a3a", relief="flat",
                  padx=15, pady=5, command=self.reset_warning).pack(side="left", padx=5)

        self.window.protocol("WM_DELETE_WINDOW", self.on_close)

    def buzzer_on(self):
        self.udp_commander.send("BUZZER_ON")
        print("🔊 Buzzer on command sent")

    def buzzer_off(self):
        self.udp_commander.send("BUZZER_OFF")
        print("🔇 Buzzer off command sent")

    def open_collect_window(self):
        if self.collect_window is None or not tk.Toplevel.winfo_exists(self.collect_window.window):
            self.collect_window = DataCollectWindow(self)
        else:
            self.collect_window.window.lift()

    def restart_udp(self):
        self.udp_receiver.stop()
        self.window.after(300, lambda: self.udp_receiver.start())

    def reset_warning(self):
        self.energy_calculator.reset_warning()
        self.warning_label.config(text="")

    def handle_udp_data(self, data_type, content):
        self.window.after(0, lambda: self._update_ui(data_type, content))

    def _update_ui(self, data_type, content):
        if data_type == "status":
            color = "#00cc88" if "✅" in content else "#ff6666" if "❌" in content else "#aaaaaa"
            self.status_label.config(text=content, fg=color)
        elif data_type == "data":
            if content.startswith("RAW|"):
                raw_line = content[4:]
                if self.collect_window and tk.Toplevel.winfo_exists(self.collect_window.window):
                    self.collect_window.add_raw_data(raw_line)
                self.parse_raw_for_display(raw_line)
            else:
                self.parse_normal_data(content)

    def parse_raw_for_display(self, line):
        try:
            parts = line.split(',')
            if len(parts) >= 8:
                raw_behavior = parts[7].strip()
                ax, ay, az = float(parts[0]), float(parts[1]), float(parts[2])
                self.current_acc = math.sqrt(ax * ax + ay * ay + az * az)

                self.raw_behavior = raw_behavior
                filtered = self.behavior_filter.update(raw_behavior)
                self.filtered_behavior = filtered

                self.update_behavior_display(filtered, raw_behavior)
                self.jump_count_label.config(text=f"Jump Count: {self.behavior_filter.get_jump_count()}")

                try:
                    d = math.sqrt(ax * ax + az * az)
                    roll = math.atan2(ay, d) * 180 / math.pi if d != 0 else 0
                    self.current_roll = roll
                    self.roll_label.config(text=f"Roll Angle: {roll:.1f}°")
                except:
                    pass

                self.acc_label.config(text=f"Acceleration: {self.current_acc:.2f}g")
                self.energy_calculator.update(filtered, self.current_acc)
        except:
            pass

    def parse_normal_data(self, line):
        try:
            raw_behavior = "Unknown"
            for b in ["Standing", "Sitting", "Walking", "Jumping", "Lying Down", "Shaking Water", "Playing"]:
                if b in line:
                    raw_behavior = b
                    break
            self.raw_behavior = raw_behavior
            filtered = self.behavior_filter.update(raw_behavior)
            self.filtered_behavior = filtered
            self.update_behavior_display(filtered, raw_behavior)
            self.jump_count_label.config(text=f"Jump Count: {self.behavior_filter.get_jump_count()}")

            if "Roll" in line:
                try:
                    roll_str = line.split("Roll:")[1].split("°")[0].strip()
                    self.current_roll = float(roll_str)
                    self.roll_label.config(text=f"Roll Angle: {roll_str}°")
                except:
                    pass
            if "Accel" in line:
                try:
                    acc_str = line.split("Accel:")[1].split("g")[0].strip()
                    self.current_acc = float(acc_str)
                    self.acc_label.config(text=f"Acceleration: {acc_str}g")
                except:
                    pass
            self.energy_calculator.update(filtered, self.current_acc)
        except:
            pass

    def update_behavior_display(self, filtered_behavior, raw_behavior):
        icons = {"Standing": "🧍", "Sitting": "💺", "Walking": "🚶", "Jumping": "🦘", "Lying Down": "🛌", "Shaking Water": "💦", "Playing": "🎾", "Unknown": "❓"}
        colors = {"Standing": "#00cc88", "Sitting": "#ffaa00", "Walking": "#00aaff", "Jumping": "#ff4444", "Lying Down": "#aa66cc",
                  "Shaking Water": "#66ccff", "Playing": "#ff9966", "Unknown": "#888888"}
        self.icon_label.config(text=icons.get(filtered_behavior, "🔄"))
        self.behavior_label.config(text=filtered_behavior, fg=colors.get(filtered_behavior, "#888888"))
        if filtered_behavior != raw_behavior and raw_behavior != "Unknown":
            self.raw_label.config(text=f"Raw: {raw_behavior} (Filtered)")
        else:
            self.raw_label.config(text="")

    def update_timer_display(self):
        if self.behavior_filter.is_in_jump_hold:
            remaining = self.behavior_filter.jump_end_time - time.time()
            if remaining > 0:
                self.hold_timer_label.config(text=f"🦘 Jump Hold ({remaining:.1f}s)")
            else:
                self.hold_timer_label.config(text="")
        else:
            cooldown = self.behavior_filter.jump_cooldown - (time.time() - self.behavior_filter.last_jump_time)
            if cooldown > 0 and self.behavior_filter.last_jump_time > 0:
                self.hold_timer_label.config(text=f"⏳ Jump Cooldown ({cooldown:.1f}s)")
            else:
                self.hold_timer_label.config(text="")
        self.window.after(100, self.update_timer_display)

    def update_energy_display(self):
        total = self.energy_calculator.get_total_energy()
        self.energy_label.config(text=f"Total Consumption: {total:.1f} kcal")
        is_over, _ = self.energy_calculator.check_overexertion(self.filtered_behavior)
        if is_over:
            self.warning_label.config(text="⚠️ Dog overexerted!\nPlease observe!")
        self.window.after(500, self.update_energy_display)

    def on_close(self):
        if self.collect_window and tk.Toplevel.winfo_exists(self.collect_window.window):
            self.collect_window.on_close()
        self.udp_commander.send("BUZZER_OFF")
        self.udp_receiver.stop()
        self.window.destroy()

    def run(self):
        self.window.mainloop()


if __name__ == "__main__":
    print("UDP Enhanced Client Starting...")
    app = DogMonitorApp()
    app.run()
