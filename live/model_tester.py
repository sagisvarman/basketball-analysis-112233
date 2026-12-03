"""
Dev mode: runs one of the live models on its own, to check what it detects and how long
each step takes on this computer.

What is drawn is the model's raw output: no tracking, and no filtering of impossible ball
jumps. The detectors show only the class the live analysis takes from them (Player or Ball)
unless all_classes is set. Court keypoints do go through the same proportion check as the
live analysis, and the ones it rejects are drawn grey.

A test records to its output folder:
    frames.csv    what was found and how long each step took, for every tested frame
    summary.json  latest totals, rewritten every few seconds
"""

import csv
import os
import time
from datetime import datetime

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image

from trackers import BallTracker
from court_keypoint_detector import CourtKeypointDetector
from configs import PLAYER_DETECTOR_PATH, BALL_DETECTOR_PATH, COURT_KEYPOINT_DETECTOR_PATH
from .live_analyzer import TEAM_1_COLOR, TEAM_2_COLOR
from .live_session import LiveSession

TEST_MODELS = {
    "players": "player detector",
    "ball": "ball detector",
    "court": "court keypoint model",
    "teams": "team classifier",
}
MODEL_PATHS = {"players": PLAYER_DETECTOR_PATH, "ball": BALL_DETECTOR_PATH, "court": COURT_KEYPOINT_DETECTOR_PATH}
HIT_LABELS = {"players": "Players seen", "ball": "Ball seen", "court": "Court seen", "teams": "Teams sorted"}
TARGET_CLASSES = {"players": "Player", "ball": "Ball"}    # What the live analysis uses from each detector
MIN_COURT_KEYPOINTS = 4          # TacticalViewConverter needs four points for its homography
MAX_DETECTIONS_LISTED = 20

KEPT_KEYPOINT_COLOR = sv.Color.from_hex("#ff2c2c")      # Same red as CourtKeypointDrawer
REJECTED_KEYPOINT_COLOR = sv.Color.from_hex("#8d8c86")
TEAM_COLORS = [sv.Color(r=c[2], g=c[1], b=c[0]) for c in (TEAM_1_COLOR, TEAM_2_COLOR)]   # BGR to RGB


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def column_name(step):
    return step.lower().replace(" ", "_") + "_ms"


def center_text(bbox):
    x1, y1, x2, y2 = bbox
    return f"{(x1 + x2) / 2:.0f}, {(y1 + y2) / 2:.0f}"


def summarize(labels, confidences, colors):
    """Count detections per label, most common first."""
    groups = {}
    for label, confidence, color in zip(labels, confidences, colors):
        group = groups.setdefault(label, {"label": label, "count": 0, "total": 0.0, "color": color})
        group["count"] += 1
        group["total"] += float(confidence)
    return [{"label": g["label"], "count": g["count"], "avg_confidence": round(g["total"] / g["count"], 2),
             "color": g["color"]} for g in sorted(groups.values(), key=lambda g: -g["count"])]


class ModelTester:
    """
    Runs a single model on one frame at a time and keeps timing and detection stats.

    Args:
        analyzer (LiveAnalyzer): Supplies the already-loaded models. Models that fast mode
            leaves out are loaded here and kept on the analyzer for the next test.
        model_name (str): One of TEST_MODELS.
        confidence (float): Minimum detection confidence.
        team_names (dict): {1: "white shirt", 2: "dark blue shirt"}, for the team classifier.
        all_classes (bool): Show every class a detector finds (hoops, refs, scoreboards...),
            not just the one the live analysis uses.
    """
    def __init__(self, analyzer, model_name, confidence=0.5, team_names=None, all_classes=False):
        self.analyzer = analyzer
        self.model_name = model_name
        self.confidence = confidence
        self.all_classes = all_classes
        self.team_names = team_names or {1: "white shirt", 2: "dark blue shirt"}
        self.device = analyzer.device

        if model_name == "ball" and not hasattr(analyzer, "ball_tracker"):
            analyzer.ball_tracker = BallTracker(BALL_DETECTOR_PATH)
        if model_name == "court" and not hasattr(analyzer, "court_keypoint_detector"):
            analyzer.court_keypoint_detector = CourtKeypointDetector(COURT_KEYPOINT_DETECTOR_PATH)

        if model_name == "teams":
            steps = ["Player detector", "CLIP preprocess", "CLIP inference", "Drawing"]
        else:
            steps = ["Preprocess", "Inference", "Postprocess", "Drawing"]
        # "Other" is the rest of the frame's time, such as YOLO setting itself up on its first call
        self.step_totals = dict.fromkeys(steps + ["Other", "Total"], 0.0)
        self.last_steps = dict.fromkeys(steps + ["Other", "Total"], 0.0)
        self.record_fields = ["found", "detections"] + [column_name(step) for step in self.step_totals]

        self.frames = 0
        self.hits = 0
        self.video_time = 0.0
        self.last_found = False
        self.last_count = 0
        self.counts = []
        self.detections = []
        self.info = self.describe()

        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(text_scale=0.45, text_padding=4)
        self.team_box_annotator = sv.BoxAnnotator(color=sv.ColorPalette(TEAM_COLORS), thickness=2)
        self.team_label_annotator = sv.LabelAnnotator(color=sv.ColorPalette(TEAM_COLORS), text_color=sv.Color.BLACK,
                                                      text_scale=0.45, text_padding=4)

    def model(self):
        """The YOLO model under test; the team classifier gets its player boxes from the player detector."""
        if self.model_name == "ball":
            return self.analyzer.ball_tracker.model
        if self.model_name == "court":
            return self.analyzer.court_keypoint_detector.model
        return self.analyzer.player_tracker.model

    def describe(self):
        """Facts about the model under test, for the web UI."""
        if self.model_name == "teams":
            clip = self.analyzer.team_assigner.model
            return [
                {"name": "Model", "value": clip.config._name_or_path},
                {"name": "Parameters", "value": f"{count_parameters(clip) / 1e6:.1f}M"},
                {"name": "Labels", "value": f"{self.team_names[1]} / {self.team_names[2]}"},
                {"name": "Player boxes", "value": f"{PLAYER_DETECTOR_PATH} (confidence ≥ {self.confidence:.2f})"},
                {"name": "Device", "value": self.device},
            ]

        model = self.model()
        path = MODEL_PATHS[self.model_name]
        if self.model_name == "court":
            outputs = [{"name": "Keypoints", "value": str(model.model.model[-1].kpt_shape[0])}]
        else:
            shown = "All of them" if self.all_classes else f"{TARGET_CLASSES[self.model_name]} only, like the live analysis"
            outputs = [{"name": "Classes", "value": ", ".join(model.names.values())},
                       {"name": "Showing", "value": shown}]
        return [
            {"name": "File", "value": path},
            {"name": "Size", "value": f"{os.path.getsize(path) / 1e6:.0f} MB"},
            {"name": "Parameters", "value": f"{count_parameters(model.model) / 1e6:.1f}M"},
            *outputs,
            {"name": "Input size", "value": f"{model.overrides.get('imgsz', 640)} px"},
            {"name": "Confidence", "value": f"≥ {self.confidence:.2f}"},
            {"name": "Device", "value": self.device},
        ]

    def process(self, frame, video_time):
        """
        Run the model on one frame.

        Returns:
            tuple: (annotated_frame, record) where record is this frame's row for frames.csv.
        """
        started = time.perf_counter()
        if self.model_name == "court":
            annotated, steps, found, count = self.test_court(frame)
        elif self.model_name == "teams":
            annotated, steps, found, count = self.test_teams(frame)
        else:
            annotated, steps, found, count = self.test_detector(frame)
        total = (time.perf_counter() - started) * 1000
        steps["Other"] = max(0.0, total - sum(steps.values()))
        steps["Total"] = total

        self.frames += 1
        self.hits += found
        self.last_found = found
        self.last_count = count
        self.video_time = video_time
        for step in self.step_totals:
            self.last_steps[step] = steps.get(step, 0.0)
            self.step_totals[step] += self.last_steps[step]

        record = {"found": int(found), "detections": count}
        record.update({column_name(step): round(ms, 1) for step, ms in self.last_steps.items()})
        return annotated, record

    def predict(self, model, frame):
        """Returns the YOLO result and the time it spent in each of its own steps, in ms."""
        result = model.predict(frame, conf=self.confidence, device=self.device, verbose=False)[0]
        return result, {"Preprocess": result.speed["preprocess"],
                        "Inference": result.speed["inference"],
                        "Postprocess": result.speed["postprocess"]}

    def test_detector(self, frame):
        result, steps = self.predict(self.model(), frame)

        started = time.perf_counter()
        detections = sv.Detections.from_ultralytics(result)
        target = TARGET_CLASSES[self.model_name]
        if not self.all_classes:
            target_class_id = {name: class_id for class_id, name in result.names.items()}[target]
            detections = detections[detections.class_id == target_class_id]
        labels = [result.names[int(class_id)] for class_id in detections.class_id]
        colors = [sv.ColorPalette.DEFAULT.by_idx(int(class_id)).as_hex() for class_id in detections.class_id]
        annotated = self.box_annotator.annotate(frame.copy(), detections)
        annotated = self.label_annotator.annotate(
            annotated, detections, [f"{label} {conf:.2f}" for label, conf in zip(labels, detections.confidence)])
        steps["Drawing"] = (time.perf_counter() - started) * 1000

        self.counts = summarize(labels, detections.confidence, colors)
        found = sorted(zip(detections.confidence, labels, detections.xyxy, colors), key=lambda d: -d[0])
        self.detections = [{"label": label, "confidence": round(float(conf), 2), "position": center_text(bbox),
                            "color": color} for conf, label, bbox, color in found[:MAX_DETECTIONS_LISTED]]
        return annotated, steps, target in labels, len(labels)

    def test_court(self, frame):
        result, steps = self.predict(self.model(), frame)

        started = time.perf_counter()
        points = []
        keypoints = result.keypoints
        if keypoints is not None and len(keypoints) > 0:
            # Like the live analysis: the first court found, and (0, 0) means not detected
            xy = keypoints.xy[0].tolist()
            checked = self.analyzer.tactical_view_converter.validate_keypoints([keypoints])[0].xy[0].tolist()
            confidences = keypoints.conf[0].tolist() if keypoints.conf is not None else [1.0] * len(xy)
            for index, ((x, y), (checked_x, checked_y), confidence) in enumerate(zip(xy, checked, confidences)):
                if x > 0 and y > 0:
                    points.append({"index": index, "x": x, "y": y, "confidence": confidence,
                                   "kept": checked_x > 0 and checked_y > 0})

        annotated = frame.copy()
        kept = [p for p in points if p["kept"]]
        rejected = [p for p in points if not p["kept"]]
        for group, color in ((rejected, REJECTED_KEYPOINT_COLOR), (kept, KEPT_KEYPOINT_COLOR)):
            if not group:
                continue
            key_points = sv.KeyPoints(xy=np.array([[[p["x"], p["y"]] for p in group]], dtype=np.float32))
            annotated = sv.VertexAnnotator(color=color, radius=8).annotate(annotated, key_points)
            annotated = sv.VertexLabelAnnotator(color=color, text_scale=0.5, text_thickness=1).annotate(
                annotated, key_points, labels=[str(p["index"]) for p in group])
        steps["Drawing"] = (time.perf_counter() - started) * 1000

        self.counts = [
            {"label": "Kept", "count": len(kept), "color": KEPT_KEYPOINT_COLOR.as_hex(),
             "avg_confidence": round(sum(p["confidence"] for p in kept) / len(kept), 2) if kept else None},
            {"label": "Rejected by checks", "count": len(rejected), "color": REJECTED_KEYPOINT_COLOR.as_hex(),
             "avg_confidence": round(sum(p["confidence"] for p in rejected) / len(rejected), 2) if rejected else None},
        ]
        self.detections = [{
            "label": f"Point {p['index']}" + ("" if p["kept"] else " (rejected)"),
            "confidence": round(p["confidence"], 2),
            "position": f"{p['x']:.0f}, {p['y']:.0f}",
            "color": (KEPT_KEYPOINT_COLOR if p["kept"] else REJECTED_KEYPOINT_COLOR).as_hex(),
        } for p in points]
        return annotated, steps, len(kept) >= MIN_COURT_KEYPOINTS, len(points)

    def test_teams(self, frame):
        result, player_steps = self.predict(self.analyzer.player_tracker.model, frame)
        steps = {"Player detector": sum(player_steps.values())}

        player_class_id = {name: class_id for class_id, name in result.names.items()}["Player"]
        detections = sv.Detections.from_ultralytics(result)
        detections = detections[detections.class_id == player_class_id]
        crops, has_crop = [], []
        for i, bbox in enumerate(detections.xyxy):
            x1, y1, x2, y2 = (max(0, int(v)) for v in bbox)
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                has_crop.append(i)
                crops.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        detections = detections[has_crop]

        teams, probabilities = [], []
        if crops:
            # Same CLIP call as LiveAnalyzer.assign_teams, but for every player on every frame
            assigner = self.analyzer.team_assigner
            started = time.perf_counter()
            inputs = assigner.processor(text=[self.team_names[1], self.team_names[2]], images=crops,
                                        return_tensors="pt", padding=True).to(self.device)
            steps["CLIP preprocess"] = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            with torch.no_grad():
                best = assigner.model(**inputs).logits_per_image.softmax(dim=1).max(dim=1)
            steps["CLIP inference"] = (time.perf_counter() - started) * 1000
            teams = [index + 1 for index in best.indices.tolist()]
            probabilities = best.values.tolist()

        started = time.perf_counter()
        detections.class_id = np.array([team - 1 for team in teams], dtype=int)
        annotated = self.team_box_annotator.annotate(frame.copy(), detections)
        annotated = self.team_label_annotator.annotate(
            annotated, detections, [f"Team {team} {p:.2f}" for team, p in zip(teams, probabilities)])
        steps["Drawing"] = (time.perf_counter() - started) * 1000

        colors = [TEAM_COLORS[team - 1].as_hex() for team in teams]
        self.counts = summarize([self.team_names[team] for team in teams], probabilities, colors)
        found = sorted(zip(probabilities, teams, detections.xyxy, colors), key=lambda d: -d[0])
        self.detections = [{"label": f"Team {team}", "confidence": round(p, 2), "position": center_text(bbox),
                            "color": color} for p, team, bbox, color in found[:MAX_DETECTIONS_LISTED]]
        return annotated, steps, bool(teams), len(teams)

    def get_stats(self):
        """Running totals for the web UI and the saved summary."""
        frames = max(self.frames, 1)
        return {
            "model": self.model_name,
            "video_time": round(self.video_time, 2),
            "frames_analyzed": self.frames,
            "hit_label": HIT_LABELS[self.model_name],
            "hit_rate_pct": round(100 * self.hits / frames, 1),
            "found": self.last_found,
            "detections_in_frame": self.last_count,
            "timing": [{"step": step, "last_ms": round(self.last_steps[step], 1), "avg_ms": round(total / frames, 1)}
                       for step, total in self.step_totals.items()],
            "counts": self.counts,
            "detections": self.detections,
            "info": self.info,
        }


class ModelTestSession(LiveSession):
    """
    A LiveSession that runs one model through a ModelTester instead of the full analysis.

    Args:
        model_name (str): One of TEST_MODELS.
        confidence (float): Minimum detection confidence.
        all_classes (bool): Show every class a detector finds, see ModelTester.
        Other arguments are the same as LiveSession.
    """
    mode = "dev"

    def __init__(self, source, team_names, get_analyzer, output_root, model_name, confidence, all_classes=False):
        super().__init__(source, team_names, get_analyzer, output_root)
        self.model_name = model_name
        self.confidence = confidence
        self.all_classes = all_classes

    def _analyze(self, analyzer):
        self._set_status("loading", f"Preparing the {TEST_MODELS[self.model_name]}…")
        tester = ModelTester(analyzer, self.model_name, self.confidence, self.team_names, self.all_classes)
        with self._lock:
            # Lets the web UI show the model's details while the first frame is still running
            self.stats = tester.get_stats()
        with open(os.path.join(self.output_dir, "frames.csv"), "w", newline="") as frames_file:
            writer = csv.DictWriter(frames_file, fieldnames=["wall_clock", "video_time", "frame", *tester.record_fields])
            writer.writeheader()
            self._set_status("running", "Testing")

            for frame_idx, video_time, frame in self._frames():
                started = time.monotonic()
                annotated, record = tester.process(frame, video_time)
                seconds = time.monotonic() - started
                writer.writerow({"wall_clock": datetime.now().isoformat(timespec="seconds"),
                                 "video_time": round(video_time, 2), "frame": frame_idx, **record})
                frames_file.flush()
                self._publish(annotated, tester.get_stats(), video_time, seconds)

    def get_state(self):
        state = super().get_state()
        state.update(model=self.model_name, confidence=self.confidence, all_classes=self.all_classes)
        return state
