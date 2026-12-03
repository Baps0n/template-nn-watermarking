import queue
import signal
import tkinter as tk
from datetime import datetime
from pathlib import Path

import mss
import numpy as np
from PIL import Image
from pynput import keyboard

import dwm


BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "screenshots"
OUTPUT.mkdir(exist_ok=True)

SIZE = 512
NETWORK_FILE = (BASE / "../dwm_networks.mat").resolve()
WATERMARK_TEXT = "PC-USER-0001"
WATERMARK_KEY = "SOME-SECRET-KEY"

actions = queue.Queue()
watermark_model = None

def apply_watermark(image):
    global watermark_model

    if watermark_model is None:
        if not NETWORK_FILE.is_file():
            raise FileNotFoundError(NETWORK_FILE)

        params = dwm.Params()
        params.net_path = str(NETWORK_FILE)
        encoder, _, c, _ = dwm.load_nets(params)
        watermark_model = (params, encoder, c)

    params, encoder, c = watermark_model
    image_array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    padded, _ = dwm.pad_image(image_array, params.SIZE)
    n_blocks = (padded.shape[0] // params.SIZE) * (padded.shape[1] // params.SIZE)
    message = dwm.text_to_payload(WATERMARK_TEXT, WATERMARK_KEY, n_blocks, params.L)
    # np.savetxt(BASE / "watermark.txt", message.flatten(order="F"), fmt="%d")

    if image_array.shape[:2] == (params.IMG_SIZE, params.IMG_SIZE):
        result, elapsed = dwm.embed(image_array, message, encoder, c, params)
    else:
        result, elapsed = dwm.embed_arbitrary(image_array, message, encoder, c, params)
    print(f"Встраивание ЦВЗ заняло {elapsed:.2f}s", flush=True)

    return Image.fromarray(result.astype(np.uint8), "RGB")


def save_screenshot(region=None):
    filename = OUTPUT / datetime.now().strftime("screenshot_%Y%m%d_%H%M%S_%f.png")

    with mss.MSS() as sct:
        shot = sct.grab(region or sct.monitors[0])
        image = Image.frombytes("RGB", shot.size, shot.rgb)

    apply_watermark(image).save(filename)
    print(f"Сохранено в: {filename}", flush=True)


class ScreenshotApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.overlay = None
        self.running = True

        hotkey = keyboard.HotKey(keyboard.HotKey.parse("<ctrl>+q"), lambda: actions.put("quit"))

        self.listener = keyboard.Listener(
            on_press=lambda key: self.on_press(key, hotkey),
            on_release=lambda key: self.on_release(key, hotkey)
        )
        self.listener.start()

        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        signal.signal(signal.SIGINT, lambda *_: actions.put("quit"))
        signal.signal(signal.SIGTERM, lambda *_: actions.put("quit"))

        print(f"F1: Полный экран\nF2: Произвольная область\nF3: {SIZE}x{SIZE} область\nEsc: Отмена действия\nCtrl+Q: Выключить программу")

        self.root.after(50, self.process_actions)

    def on_press(self, key, hotkey):
        try:
            hotkey.press(self.listener.canonical(key))
            shortcuts = {
                keyboard.Key.f1: "fullscreen",
                keyboard.Key.f2: "region",
                keyboard.Key.f3: "frame",
                keyboard.Key.esc: "cancel",
            }
            if key in shortcuts:
                actions.put(shortcuts[key])
        except Exception:
            pass

    def on_release(self, key, hotkey):
        try:
            hotkey.release(self.listener.canonical(key))
        except Exception:
            pass

    def process_actions(self):
        if not self.running:
            return

        while not actions.empty():
            action = actions.get()

            if action == "quit":
                self.quit()
                return

            self.close_overlay()

            if action == "fullscreen":
                save_screenshot()
            elif action == "region":
                self.show_region()
            elif action == "frame":
                self.show_frame()
            elif action == "cancel":
                self.close_overlay()

        self.root.after(50, self.process_actions)

    def close_overlay(self):
        if self.overlay:
            try:
                self.overlay.destroy()
            except tk.TclError:
                pass
            self.overlay = None

    def show_region(self):
        win = self.overlay = tk.Toplevel(self.root)
        win.attributes("-fullscreen", True)
        win.attributes("-alpha", 0.30)
        win.attributes("-topmost", True)
        win.configure(bg="black")

        canvas = tk.Canvas(win, cursor="cross", bg="black", highlightthickness=0)
        canvas.pack(fill="both", expand=True)

        start = None
        rectangle = None

        def press(e):
            nonlocal start, rectangle
            start = (e.x_root, e.y_root)
            rectangle = canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="red", width=2)

        def drag(e):
            if start and rectangle:
                canvas.coords(rectangle, start[0] - win.winfo_rootx(), start[1] - win.winfo_rooty(), e.x, e.y)

        def release(e):
            if not start:
                return

            x1, y1 = start
            x2, y2 = e.x_root, e.y_root
            self.close_overlay()

            if x1 != x2 and y1 != y2:
                save_screenshot({
                    "left": min(x1, x2),
                    "top": min(y1, y2),
                    "width": abs(x2 - x1),
                    "height": abs(y2 - y1)
                })

        canvas.bind("<ButtonPress-1>", press)
        canvas.bind("<B1-Motion>", drag)
        canvas.bind("<ButtonRelease-1>", release)
        win.bind("<Escape>", lambda e: self.close_overlay())
        win.focus_force()

    def show_frame(self):
        win = self.overlay = tk.Toplevel(self.root)
        win.geometry(f"{SIZE}x{SIZE}+200+200")
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.45)
        win.overrideredirect(True)
        win.configure(bg="red")

        drag = {}

        def press(e):
            drag["start"] = (e.x_root, e.y_root, win.winfo_x(), win.winfo_y())

        def move(e):
            if "start" in drag:
                x, y, wx, wy = drag["start"]
                win.geometry(f"+{wx + e.x_root - x}+{wy + e.y_root - y}")

        def capture(e=None):
            x, y = win.winfo_x(), win.winfo_y()
            self.close_overlay()
            save_screenshot({"left": x, "top": y, "width": SIZE, "height": SIZE})

        label = tk.Label(
            win,
            text=f"{SIZE} x {SIZE}\nЗахватываемая область\nМожно перемещать зажав ЛКМ\nEnter: Скриншот\nEsc: Отмена",
            bg="red", fg="white", font=("Arial", 13, "bold")
        )
        label.pack(fill="both", expand=True)

        for widget in (win, label):
            widget.bind("<ButtonPress-1>", press)
            widget.bind("<B1-Motion>", move)
            widget.bind("<Return>", capture)
            widget.bind("<Escape>", lambda e: self.close_overlay())

        win.focus_force()

    def quit(self):
        if not self.running:
            return

        self.running = False
        self.close_overlay()

        for window in self.root.winfo_children():
            try:
                window.destroy()
            except tk.TclError:
                pass

        self.listener.stop()

        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self):
        try:
            self.root.mainloop()
        finally:
            self.quit()


if __name__ == "__main__":
    ScreenshotApp().run()
