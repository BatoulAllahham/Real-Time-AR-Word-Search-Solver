
import os
import time
import cv2
import matplotlib.pyplot as plt
from .preprocess import (
    resize_to_width,
)
from .utils import get_image_path
class VideoSource:
    IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    def __init__(self, source):
        self.source = source
        self.is_image = False
        self.is_folder = False
        self.cap = None
        self.static_frame = None
        self.image_paths: list[str] = []
        self.folder_idx: int = 0

        if isinstance(source, str):
            if os.path.isdir(source):
                self.is_folder = True
                files = sorted(os.listdir(source))
                self.image_paths = [
                    os.path.join(source, fname)
                    for fname in files
                    if os.path.isfile(os.path.join(source, fname))
                    and os.path.splitext(fname)[1].lower() in self.IMAGE_EXTENSIONS]
                if not self.image_paths:
                    raise FileNotFoundError(f"No supported image files found in folder: {source}")
            else:
                _, ext = os.path.splitext(source)
                if ext.lower() in self.IMAGE_EXTENSIONS:
                    self.is_image = True
                    self.static_frame = cv2.imread(source)
                    if self.static_frame is None:
                        raise FileNotFoundError(f"Could not load the image at: {source}")
                else:
                    self.cap = cv2.VideoCapture(source)
        else:  # camera index
            self.cap = cv2.VideoCapture(source)

        if not self.is_image and not self.is_folder:
            if self.cap is None or not self.cap.isOpened():
                raise ConnectionError(f"Could not open video source: {source}. Check index or path.")

    def read(self):
        if self.is_image:
            return True, self.static_frame.copy()

        if self.is_folder:
            if self.folder_idx >= len(self.image_paths):
                return False, None
            img_path = self.image_paths[self.folder_idx]
            self.folder_idx += 1
            frame = cv2.imread(img_path)
            if frame is None:
                return False, None
            return True, frame

        return self.cap.read()

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            print("Source released.")
        self.image_paths = []
        self.folder_idx = 0

    def isOpened(self):
        if self.is_image:
            return self.static_frame is not None
        if self.is_folder:
            return len(self.image_paths) > 0
        return self.cap is not None and self.cap.isOpened()


def run_live_loop(
    source_input,
    preprocess_fn=None,          # معالجة الإطار الكامل (اختياري - للـ OCR لاحقاً)
    preprocess_small_fn=None,    # جديد: معالجة small_frame (للكشف)
    detect_fn=None,              # كشف الشبكة على small_frame
    draw_fn=None,                # جديد رسم النتائج على display_frame
    downscale_width: int = 640,max_frames: int = 2000,use_cv2_window: bool = True,snapshot_dir: str = "snapshots"):
    os.makedirs(snapshot_dir, exist_ok=True)
    pipeline_source = None

    try:
        pipeline_source = VideoSource(source_input)
        print(f"Initialized source: {source_input}")

        frame_count = 0
        paused = False
        last_frame = None
        processed_frame = None
        small_frame = None
        detection_results = None   # جديد: لتخزين نتائج الكشف
        scale = 1.0
        prev_loop_time = time.perf_counter()
        fps = 0.0

        stage_names = ["read", "prep", "prep_small", "downscale", "grid", "ar_draw", "ui"]
        smooth_ms = {name: 0.0 for name in stage_names}

        def update_stage_ms(name: str, elapsed_ms: float):
            if smooth_ms[name] == 0.0:
                smooth_ms[name] = elapsed_ms
            else:
                smooth_ms[name] = 0.9 * smooth_ms[name] + 0.1 * elapsed_ms

        while True:
            if max_frames is not None and frame_count >= max_frames:
                print("Reached max_frames limit.")
                break

            if not paused or last_frame is None:
                # 1) قراءة الإطار الكامل
                t0 = time.perf_counter()
                ret, frame = pipeline_source.read()
                t1 = time.perf_counter()
                update_stage_ms("read", (t1 - t0) * 1000.0)

                if not ret or frame is None:
                    print("End of video or failed to read frame.")
                    break

                last_frame = frame
                frame_count += 1

                # 2) معالجة الإطار الكامل (اختياري - للـ OCR لاحقاً)
                t0 = time.perf_counter()
                if preprocess_fn is not None:
                    processed_frame = preprocess_fn(last_frame)
                else:
                    processed_frame = last_frame
                t1 = time.perf_counter()
                update_stage_ms("prep", (t1 - t0) * 1000.0)

                # 3) تصغير نسخة مخصصة للكشف
                t0 = time.perf_counter()
                if downscale_width is not None and downscale_width > 0:
                    small_frame, scale = resize_to_width(last_frame, target_width=downscale_width)
                else:
                    small_frame, scale = last_frame.copy(), 1.0
                t1 = time.perf_counter()
                update_stage_ms("downscale", (t1 - t0) * 1000.0)

                #  4) معالجة small_frame قبل الكشف 
                t0 = time.perf_counter()
                if preprocess_small_fn is not None:
                    small_frame_processed = preprocess_small_fn(small_frame)
                else:
                    small_frame_processed = small_frame
                t1 = time.perf_counter()
                update_stage_ms("prep_small", (t1 - t0) * 1000.0)

                # 5) كشف الشبكة على small_frame المعالج
                t0 = time.perf_counter()
                if detect_fn is not None:
                    detection_results = detect_fn(small_frame_processed, scale)
                else:
                    detection_results = None
                t1 = time.perf_counter()
                update_stage_ms("grid", (t1 - t0) * 1000.0)

            # حساب FPS
            now = time.perf_counter()
            dt = now - prev_loop_time
            prev_loop_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)

            # 6) العرض والرسم
            t0 = time.perf_counter()
            display_frame = (
                processed_frame.copy() if processed_frame is not None else last_frame.copy()
            )
            if display_frame.ndim == 2:
                display_frame = cv2.cvtColor(display_frame, cv2.COLOR_GRAY2BGR)

            # 7) رسم نتائج الكشف على display_frame 
            if draw_fn is not None and detection_results is not None:
                display_frame = draw_fn(display_frame, detection_results, scale)

            fh, fw = last_frame.shape[:2]
            sh, sw = small_frame.shape[:2] if small_frame is not None else (fh, fw)

            info_text = (
                f"Src:{'IMG' if pipeline_source.is_image else 'STR'} | "
                f"Frm:{frame_count} | FPS:{fps:.1f} | "
                f"Full:{fw}x{fh} -> Small:{sw}x{sh} (s={scale:.2f}) | "
                f"[q]Quit [p]Pause [s]Snap"
            )
            stages_text = (
                f"ms -> read:{smooth_ms['read']:.1f} | "
                f"prep:{smooth_ms['prep']:.1f} | "
                f"prep_s:{smooth_ms['prep_small']:.1f} | "
                f"down:{smooth_ms['downscale']:.1f} | "
                f"grid:{smooth_ms['grid']:.1f} | "
                f"ui:{smooth_ms['ui']:.1f}"
            )

            cv2.putText(display_frame, info_text, (15, 28),cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(display_frame, stages_text, (15, 54),cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

            if use_cv2_window:
                cv2.imshow("Video Pipeline - T1", display_frame)
                t1 = time.perf_counter()
                update_stage_ms("ui", (t1 - t0) * 1000.0)

                key = cv2.waitKey(1 if not pipeline_source.is_image else 30) & 0xFF
                if key == ord("q") or key == 27:
                    print("Stopped by user ('q').")
                    break
                elif key == ord("p") or key == ord(" "):
                    paused = not paused
                    print("Paused." if paused else "Resumed.")
                elif key == ord("s"):
                    snap_path = os.path.join(snapshot_dir, f"snapshot_{frame_count:04d}.png")
                    cv2.imwrite(snap_path, last_frame)
                    print(f"Saved full-res snapshot: {snap_path}")
            else:
                t1 = time.perf_counter()
                update_stage_ms("ui", (t1 - t0) * 1000.0)

                frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                plt.figure(figsize=(8, 6))
                plt.imshow(frame_rgb)
                plt.axis("off")
                plt.title(f"Frame {frame_count} | {stages_text}")
                plt.show()

                if pipeline_source.is_image:
                    break

    except KeyboardInterrupt:
        print("Loop interrupted by user.")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if pipeline_source is not None:
            pipeline_source.release()
        if use_cv2_window:
            cv2.destroyAllWindows()