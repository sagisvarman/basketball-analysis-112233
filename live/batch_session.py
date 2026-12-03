"""
A module that analyzes a whole recorded video as fast as the hardware allows: no playback,
every frame, stats only.

Unlike LiveSession, which keeps up with the video's own pace and skips frames when it falls
behind, this reads every frame in order and runs the models on several frames at once.
The same files are recorded while it runs (events.csv, timeline.csv, summary.json), so a
run that is cut short still leaves everything up to that point.
"""

import csv
import os
import queue
import threading
import time
import traceback
from datetime import datetime

import cv2

from .live_session import LiveSession, EVENT_FIELDS, TIMELINE_FIELDS, MAX_EVENTS_IN_MEMORY, SUMMARY_EVERY_SECONDS
from .stream_reader import download_video

BATCH_SIZE = 16             # Frames per model call; more uses more GPU memory for little extra speed
BATCHES_READ_AHEAD = 3      # Frames are decoded on another thread while the models run
TIMELINE_EVERY_SECONDS = 1  # One timeline row per second of video, not per frame


class BatchSession(LiveSession):
    """
    Analyzes every frame of a recorded video on a background thread.

    Args:
        source (str): YouTube (or other) link, or local video file path. Links are
            downloaded first.
        team_names (dict): {1: "white shirt", 2: ""} jersey descriptions; empty strings to
            find the teams automatically.
        get_analyzer (callable): Returns the shared, already-loaded LiveAnalyzer (may block).
        output_root (str): Folder where this run's recording folder is created.
    """
    def __init__(self, source, team_names, get_analyzer, output_root):
        super().__init__(source, team_names, get_analyzer, output_root)
        self.duration = None
        self.total_frames = None
        self.frames_done = 0
        self.download_progress = None
        self.elapsed_seconds = 0.0

    def control(self, action, value=None):
        raise ValueError("There's no player while the whole video is processed.")

    def wait_for_frame(self, after_version, timeout=5.0):
        # No pictures are made; this only keeps the page's video feed request waiting
        self._stop_event.wait(timeout)
        return None, after_version

    def _run(self):
        try:
            self._set_status("loading", "Loading models (first run takes a minute)…")
            analyzer = self.get_analyzer()
            self.device = analyzer.device
            if self._stop_event.is_set():
                self._set_status("stopped", "Stopped")
                return

            path = self._get_video()
            if self._stop_event.is_set():
                self._set_status("stopped", "Stopped")
                return

            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open the video {path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.stream_fps = round(fps if 1 <= fps <= 120 else 30.0, 2)
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if frame_count > 0:
                self.total_frames = int(frame_count)
                self.duration = frame_count / self.stream_fps

            os.makedirs(self.output_dir, exist_ok=True)
            try:
                self._process(analyzer, cap)
            finally:
                cap.release()

            if self._stop_event.is_set():
                self._set_status("stopped", "Stopped")
            elif self.total_frames and self.frames_done < 0.98 * self.total_frames:
                # OpenCV reports a read error the same way as the end of the video
                self._set_status("finished", f"Stopped early: the video couldn't be read past "
                                             f"{self.frames_done / self.stream_fps / 60:.0f} min")
            else:
                self._set_status("finished", f"Done: the whole video in {format_duration(self.elapsed_seconds)}")
        except Exception as e:
            traceback.print_exc()
            self._set_status("error", str(e))
        finally:
            if self.stats is not None:
                self._write_summary()

    def _get_video(self):
        """The local video file to analyze, downloading the link first if needed."""
        if os.path.exists(self.source):
            self.title = os.path.basename(self.source)
            return self.source
        if "://" not in self.source:
            raise RuntimeError(f"There's no video file at {self.source}. Check the path, or paste a link.")

        def on_progress(share):
            self.download_progress = share
            self._set_status("connecting", f"Downloading the video… {share * 100:.0f}%")

        self._set_status("connecting", "Downloading the video…")
        try:
            path, self.title = download_video(self.source, on_progress=on_progress,
                                              should_stop=self._stop_event.is_set)
        except Exception:
            if self._stop_event.is_set():
                return None
            raise
        self.download_progress = 1.0
        return path

    def _process(self, analyzer, cap):
        analyzer.reset(self.team_names[1], self.team_names[2])
        batches = queue.Queue(maxsize=BATCHES_READ_AHEAD)
        reader = threading.Thread(target=self._read_batches, args=(cap, batches), daemon=True)
        reader.start()

        with open(os.path.join(self.output_dir, "events.csv"), "w", newline="") as events_file, \
             open(os.path.join(self.output_dir, "timeline.csv"), "w", newline="") as timeline_file:
            events_writer = csv.DictWriter(events_file, fieldnames=EVENT_FIELDS)
            timeline_writer = csv.DictWriter(timeline_file, fieldnames=TIMELINE_FIELDS)
            events_writer.writeheader()
            timeline_writer.writeheader()
            self._set_status("running", "Processing the whole video")

            started = time.monotonic()
            next_timeline_time = 0.0
            while not self._stop_event.is_set():
                batch = batches.get()
                if batch is None:
                    break
                first_frame, frames = batch
                video_times = [(first_frame + i) / self.stream_fps for i in range(len(frames))]
                events_per_frame = analyzer.process_batch(frames, video_times)
                stats = analyzer.get_stats()

                wall_clock = datetime.now().isoformat(timespec="seconds")
                new_events = []
                for events in events_per_frame:
                    for event in events:
                        events_writer.writerow({**event, "wall_clock": wall_clock,
                                                "team_name": self.team_names[event["team"]] or f"Team {event['team']}"})
                        new_events.append({**event, "wall_clock": wall_clock})
                events_file.flush()
                if video_times[-1] >= next_timeline_time:
                    timeline_writer.writerow(self._timeline_row(wall_clock, video_times[-1],
                                                                first_frame + len(frames) - 1, stats))
                    timeline_file.flush()
                    next_timeline_time = video_times[-1] + TIMELINE_EVERY_SECONDS

                elapsed = time.monotonic() - started
                with self._lock:
                    self.stats = stats
                    self.events = (self.events + new_events)[-MAX_EVENTS_IN_MEMORY:]
                    self.frames_done = first_frame + len(frames)
                    self.elapsed_seconds = elapsed
                    self.analysis_fps = self.frames_done / elapsed if elapsed > 0 else 0.0
                if time.monotonic() - self._last_summary >= SUMMARY_EVERY_SECONDS:
                    self._write_summary()
                    self._last_summary = time.monotonic()

        # Let the reader thread finish if stopped early
        while reader.is_alive():
            try:
                batches.get(timeout=0.1)
            except queue.Empty:
                pass

    def _read_batches(self, cap, batches):
        """Decode frames in order and queue them in batches; None marks the end."""
        frame_number = 0
        try:
            while not self._stop_event.is_set():
                frames = []
                while len(frames) < BATCH_SIZE:
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        break
                    frames.append(frame)
                if not frames:
                    break
                batches.put((frame_number, frames))
                frame_number += len(frames)
                if len(frames) < BATCH_SIZE:
                    break
        finally:
            batches.put(None)

    @staticmethod
    def _timeline_row(wall_clock, video_time, frame_number, stats):
        return {
            "wall_clock": wall_clock,
            "video_time": round(video_time, 2),
            "frame": frame_number,
            "players": stats["players_in_frame"],
            "ball_holder": stats["holder"]["player"],
            "ball_holder_team": stats["holder"]["team"],
            "team1_control_pct": stats["ball_control_pct"][1],
            "team2_control_pct": stats["ball_control_pct"][2],
            "team1_passes": stats["passes"][1],
            "team2_passes": stats["passes"][2],
            "team1_interceptions": stats["interceptions"][1],
            "team2_interceptions": stats["interceptions"][2],
        }

    def get_state(self):
        state = super().get_state()
        with self._lock:
            frames_per_second = self.analysis_fps
            remaining = None
            if self.total_frames and frames_per_second > 0:
                remaining = max(0, self.total_frames - self.frames_done) / frames_per_second
            state["seconds_per_frame"] = None   # There's no pace to keep up with
            state["batch"] = {
                "frames_done": self.frames_done,
                "total_frames": self.total_frames,
                "duration": round(self.duration, 2) if self.duration else None,
                "progress": (min(1.0, self.frames_done / self.total_frames) if self.total_frames else None),
                "download_progress": self.download_progress,
                "elapsed_seconds": round(self.elapsed_seconds, 1),
                "remaining_seconds": round(remaining, 1) if remaining is not None else None,
            }
        return state


def format_duration(seconds):
    seconds = int(seconds)
    hours, minutes = seconds // 3600, seconds // 60 % 60
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds % 60:02d}s"
    return f"{seconds}s"
