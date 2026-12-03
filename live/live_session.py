"""
A module that runs one live analysis: stream in, stats and annotated frames out.

Stats are recorded to disk while the session runs:
    events.csv    every pass and interception
    timeline.csv  running totals after every analyzed frame
    summary.json  latest totals, rewritten every few seconds
"""

import csv
import json
import os
import threading
import time
import traceback
from datetime import datetime

import cv2

from .stream_reader import StreamReader

SUMMARY_EVERY_SECONDS = 5
MAX_EVENTS_IN_MEMORY = 50
MIN_SPEED, MAX_SPEED = 0.1, 4.0

EVENT_FIELDS = ["wall_clock", "video_time", "type", "team", "team_name", "from_player", "to_player"]
TIMELINE_FIELDS = [
    "wall_clock", "video_time", "frame", "players", "ball_holder", "ball_holder_team",
    "team1_control_pct", "team2_control_pct", "team1_passes", "team2_passes",
    "team1_interceptions", "team2_interceptions",
]


class LiveSession:
    """
    Analyzes one stream on a background thread.

    Args:
        source (str): YouTube link, other video link, or local file path.
        team_names (dict): {1: "white shirt", 2: "dark blue shirt"} jersey descriptions;
            empty strings to find the teams automatically.
        get_analyzer (callable): Returns the shared, already-loaded LiveAnalyzer (may block).
        output_root (str): Folder where this session's recording folder is created.
    """
    mode = "live"

    def __init__(self, source, team_names, get_analyzer, output_root):
        self.source = source
        self.team_names = team_names
        self.get_analyzer = get_analyzer
        self.output_dir = os.path.join(output_root, datetime.now().strftime("%Y%m%d-%H%M%S"))

        self.status = "starting"
        self.message = "Starting…"
        self.title = source
        self.is_live = False
        self.device = None
        self.stream_fps = None
        self.analysis_fps = 0.0
        self.seconds_per_frame = None
        self.lag_seconds = 0.0
        self.stats = None
        self.events = []
        self._recent_durations = []
        self._last_summary = time.monotonic()

        self.jpeg = None
        self.frame_version = 0
        self._frame_condition = threading.Condition()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._reader = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self, wait=True):
        """Ask the session to stop; the frame being analyzed is finished first."""
        if self._thread.is_alive() and not self._stop_event.is_set():
            self._set_status("stopping", "Stopping after the current frame…")
        self._stop_event.set()
        if self._reader is not None:
            self._reader.stop()
        if wait and self._thread.ident is not None:
            self._thread.join()

    def is_active(self):
        return self._thread.is_alive()

    def _set_status(self, status, message):
        with self._lock:
            self.status = status
            self.message = message

    def _run(self):
        try:
            self._set_status("loading", "Loading models (first run takes a minute)…")
            analyzer = self.get_analyzer()
            self.device = analyzer.device
            if self._stop_event.is_set():
                self._set_status("stopped", "Stopped")
                return

            self._set_status("connecting", "Connecting to stream…")
            self._reader = StreamReader(self.source, on_status=lambda message: self._set_status("connecting", message))
            self._reader.open()
            self.title = self._reader.title
            self.is_live = self._reader.is_live
            self.stream_fps = round(self._reader.fps, 2)

            os.makedirs(self.output_dir, exist_ok=True)
            self._analyze(analyzer)

            if self._stop_event.is_set():
                self._set_status("stopped", "Stopped")
            elif self._reader.error:
                self._set_status("error", self._reader.error)
            else:
                self._set_status("finished", "Stream ended")
        except Exception as e:
            traceback.print_exc()
            self._set_status("error", str(e))
        finally:
            if self._reader is not None:
                self._reader.stop()
            if self.stats is not None:
                self._write_summary()

    def _analyze(self, analyzer):
        analyzer.reset(self.team_names[1], self.team_names[2])
        with open(os.path.join(self.output_dir, "events.csv"), "w", newline="") as events_file, \
             open(os.path.join(self.output_dir, "timeline.csv"), "w", newline="") as timeline_file:
            events_writer = csv.DictWriter(events_file, fieldnames=EVENT_FIELDS)
            timeline_writer = csv.DictWriter(timeline_file, fieldnames=TIMELINE_FIELDS)
            events_writer.writeheader()
            timeline_writer.writeheader()
            self._set_status("running", "Analyzing")

            for frame_idx, video_time, frame in self._frames():
                started = time.monotonic()
                annotated, events = analyzer.process(frame, video_time)
                seconds = time.monotonic() - started
                stats = analyzer.get_stats()

                wall_clock = datetime.now().isoformat(timespec="seconds")
                for event in events:
                    event = {**event, "wall_clock": wall_clock,
                             "team_name": self.team_names[event["team"]] or f"Team {event['team']}"}
                    events_writer.writerow(event)
                events_file.flush()
                timeline_writer.writerow({
                    "wall_clock": wall_clock,
                    "video_time": round(video_time, 2),
                    "frame": frame_idx,
                    "players": stats["players_in_frame"],
                    "ball_holder": stats["holder"]["player"],
                    "ball_holder_team": stats["holder"]["team"],
                    "team1_control_pct": stats["ball_control_pct"][1],
                    "team2_control_pct": stats["ball_control_pct"][2],
                    "team1_passes": stats["passes"][1],
                    "team2_passes": stats["passes"][2],
                    "team1_interceptions": stats["interceptions"][1],
                    "team2_interceptions": stats["interceptions"][2],
                })
                timeline_file.flush()

                with self._lock:
                    self.events = (self.events + [{**e, "wall_clock": wall_clock} for e in events])[-MAX_EVENTS_IN_MEMORY:]
                self._publish(annotated, stats, video_time, seconds)

    def _frames(self):
        """Yield (frame_idx, video_time, frame) for the newest frame each time, until the stream ends or stop()."""
        last_sequence = 0
        while not self._stop_event.is_set():
            item = self._reader.next_frame(last_sequence)
            if item is None:
                if self._reader.finished:
                    return
                continue
            last_sequence, frame_idx, video_time, frame = item
            yield frame_idx, video_time, frame

    def control(self, action, value=None):
        """
        Pause, play, seek (to `value` seconds), skip (by `value` seconds) or set the speed.

        Raises:
            ValueError: Nothing is playing, or the stream can't do it (live streams can't seek).
        """
        with self._lock:
            reader = self._reader if self.status == "running" else None
        if reader is None:
            raise ValueError("Nothing is playing right now.")
        if action == "pause":
            reader.pause()
        elif action == "play":
            reader.play()
        elif action == "seek":
            reader.seek(float(value))
        elif action == "skip":
            reader.seek(reader.current_time + float(value))
        elif action == "speed":
            reader.set_speed(min(max(float(value), MIN_SPEED), MAX_SPEED))
        else:
            raise ValueError(f"Unknown control: {action}")

    def _publish(self, annotated, stats, video_time, seconds):
        """Hand an analyzed frame and its stats to the web UI; `seconds` is how long the analysis took."""
        self._recent_durations = (self._recent_durations + [seconds])[-10:]
        seconds_per_frame = sum(self._recent_durations) / len(self._recent_durations)
        jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with self._lock:
            self.stats = stats
            self.seconds_per_frame = seconds_per_frame
            self.analysis_fps = 1 / seconds_per_frame if seconds_per_frame > 0 else 0
            self.lag_seconds = max(0.0, self._reader.current_time - video_time)
        with self._frame_condition:
            self.jpeg = jpeg
            self.frame_version += 1
            self._frame_condition.notify_all()

        if time.monotonic() - self._last_summary >= SUMMARY_EVERY_SECONDS:
            self._write_summary()
            self._last_summary = time.monotonic()

    def wait_for_frame(self, after_version, timeout=5.0):
        """Block until a frame newer than `after_version` exists. Returns (jpeg, version)."""
        with self._frame_condition:
            self._frame_condition.wait_for(lambda: self.frame_version > after_version, timeout)
            return self.jpeg, self.frame_version

    def get_state(self):
        with self._lock:
            return {
                "mode": self.mode,
                "status": self.status,
                "message": self.message,
                "source": self.source,
                "title": self.title,
                "is_live": self.is_live,
                "team_names": self.team_names,
                "device": self.device,
                "stream_fps": self.stream_fps,
                "analysis_fps": round(self.analysis_fps, 3),
                "seconds_per_frame": round(self.seconds_per_frame, 2) if self.seconds_per_frame else None,
                "lag_seconds": round(self.lag_seconds, 1),
                "playback": self._reader.playback() if self._reader is not None else None,
                "stats": self.stats,
                "events": list(reversed(self.events)),
                "output_dir": self.output_dir,
            }

    def _write_summary(self):
        state = self.get_state()
        state["saved_at"] = datetime.now().isoformat(timespec="seconds")
        path = os.path.join(self.output_dir, "summary.json")
        with open(path + ".tmp", "w") as f:
            json.dump(state, f, indent=2)
        os.replace(path + ".tmp", path)
