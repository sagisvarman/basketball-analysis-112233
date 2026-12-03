"""
A frame-by-frame version of the main.py pipeline for live streams.

main.py sees the whole video up front (stubs, ball interpolation, look-ups across all
frames). Here every step only uses the current frame plus a little remembered state.
Thresholds are in seconds of video instead of frames, because frames are skipped
whenever the analyzer is slower than the stream.
"""

from collections import deque

import supervision as sv

from trackers import PlayerTracker, BallTracker, PlayerIdentityKeeper
from trackers.player_tracker import DETECTION_CONFIDENCE as PLAYER_DETECTION_CONFIDENCE
from trackers.ball_tracker import max_ball_pixels_per_second
from pass_and_interception_detector.pass_and_interception_detector import MAX_LOOSE_BALL_SECONDS
from court_keypoint_detector import CourtKeypointDetector
from team_assigner import TeamAssigner
from team_assigner.team_assigner import pick_device
from ball_aquisition import BallAquisitionDetector
from ball_aquisition.ball_aquisition_detector import MIN_POSSESSION_SECONDS, REFERENCE_FRAME_WIDTH
from tactical_view_converter import TacticalViewConverter
from speed_and_distance_calculator import SpeedAndDistanceCalculator
from speed_and_distance_calculator.speed_and_distance_calculator import (
    PositionSmoother, MAX_PLAYER_SPEED_KMH, SPEED_WINDOW_SECONDS)
from drawers import PlayerTracksDrawer, BallTracksDrawer, TacticalViewDrawer
from utils import get_center_of_bbox, measure_distance
from configs import PLAYER_DETECTOR_PATH, BALL_DETECTOR_PATH, COURT_KEYPOINT_DETECTOR_PATH

# The batch pipeline's frame-based thresholds were tuned on 30fps video
NEW_STRETCH_SECONDS = 1.0                # a player missing longer than this starts again: the jump isn't counted
MAX_TRACKING_GAP_SECONDS = 0.2           # ByteTrack matches by box overlap, which is gone after ~0.2s
DETECTION_CONFIDENCE = 0.5               # ball and court keypoints; players use PlayerTracker's lower one

# BGR; the web UI uses the same colors for each team
TEAM_1_COLOR = [11, 158, 245]
TEAM_2_COLOR = [248, 189, 56]


class LiveAnalyzer:
    """
    Runs detection, tracking, team assignment and stat keeping on one frame at a time.

    Models are loaded once; call reset() before each new stream.

    Fast mode is for computers without a GPU. It skips the ball model (the player model
    also detects the ball) and the court keypoint model, which leaves out the court map,
    distance and speed, and roughly halves the time per frame.
    """
    def __init__(self, device=None, fast=False):
        self.device = device or pick_device()
        self.fast = fast
        # Half precision roughly doubles YOLO's speed on NVIDIA GPUs; other devices don't benefit
        self.half = str(self.device).startswith("cuda")

        self.player_tracker = PlayerTracker(PLAYER_DETECTOR_PATH)
        if not fast:
            self.ball_tracker = BallTracker(BALL_DETECTOR_PATH)
            self.court_keypoint_detector = CourtKeypointDetector(COURT_KEYPOINT_DETECTOR_PATH)

        self.team_assigner = TeamAssigner(device=self.device)
        self.team_assigner.load_model()
        self.player_identity_keeper = PlayerIdentityKeeper(self.team_assigner)

        self.ball_aquisition_detector = BallAquisitionDetector()
        self.tactical_view_converter = TacticalViewConverter(court_image_path="./images/basketball_court.png")
        self.speed_and_distance_calculator = SpeedAndDistanceCalculator(
            self.tactical_view_converter.width,
            self.tactical_view_converter.height,
            self.tactical_view_converter.actual_width_in_meters,
            self.tactical_view_converter.actual_height_in_meters
        )

        self.player_tracks_drawer = PlayerTracksDrawer(team_1_color=TEAM_1_COLOR, team_2_color=TEAM_2_COLOR)
        self.ball_tracks_drawer = BallTracksDrawer()
        self.tactical_view_drawer = TacticalViewDrawer(team_1_color=TEAM_1_COLOR, team_2_color=TEAM_2_COLOR)

        self.reset()

    def reset(self, team_1_class_name=None, team_2_class_name=None):
        """
        Forget all tracking state and stats, and set the jersey descriptions for each team.
        Without descriptions the teams are found automatically once enough players are seen.
        """
        self.player_tracker.tracker = self.new_tracker()
        self.team_assigner.set_team_names(team_1_class_name, team_2_class_name)
        self.player_identity_keeper.reset()

        self.last_ball = None
        self.frame_width = REFERENCE_FRAME_WIDTH
        self.streak_player = -1
        self.streak_start = None
        self.last_holder = -1
        self.last_holder_team = -1
        self.last_holder_time = None
        self.holder = -1
        self.holder_team = -1

        self.player_positions = {}
        self.player_steps = {}
        self.player_distance = {}
        self.player_speed = {}
        self.player_team = {}
        self.player_last_seen = {}

        self.frames = 0
        self.players_in_frame = 0
        self.control_frames = {1: 0, 2: 0}
        self.passes = {1: 0, 2: 0}
        self.interceptions = {1: 0, 2: 0}
        self.video_time = 0.0

    def process(self, frame, video_time, draw=True):
        """
        Analyze one frame and update the running stats.

        Args:
            frame (numpy.ndarray): The video frame.
            video_time (float): Seconds since the stream started.
            draw (bool): False to skip drawing; the annotated frame is then None.

        Returns:
            tuple: (annotated_frame, events) where events is a list of pass/interception
                dicts that happened on this frame.
        """
        player_result = self.predict(self.player_tracker.model, frame, conf=PLAYER_DETECTION_CONFIDENCE)
        ball_result = player_result if self.fast else self.predict(self.ball_tracker.model, frame)
        court_result = None if self.fast else self.predict(self.court_keypoint_detector.model, frame)
        return self.process_detections(frame, video_time, player_result, ball_result, court_result, draw)

    def process_batch(self, frames, video_times):
        """
        Analyze consecutive frames, running each model on all of them at once (much faster
        on a GPU than one frame at a time). Nothing is drawn.

        Returns:
            list: For each frame, the pass/interception events that happened on it.
        """
        player_results = self.predict_batch(self.player_tracker.model, frames, conf=PLAYER_DETECTION_CONFIDENCE)
        ball_results = player_results if self.fast else self.predict_batch(self.ball_tracker.model, frames)
        court_results = ([None] * len(frames) if self.fast
                         else self.predict_batch(self.court_keypoint_detector.model, frames))
        return [self.process_detections(frame, video_time, player_result, ball_result, court_result, draw=False)[1]
                for frame, video_time, player_result, ball_result, court_result
                in zip(frames, video_times, player_results, ball_results, court_results)]

    def process_detections(self, frame, video_time, player_result, ball_result, court_result, draw=True):
        """Everything after the models: tracking, teams, possession and distance for one frame."""
        self.frame_width = frame.shape[1]
        # Seeking back: forget what assumes video time only moves forward (the ball's last
        # sighting would otherwise reject every ball until the video caught up again)
        if video_time < self.video_time:
            self.last_ball = None
            self.last_team_refresh = None
            self.player_positions = {}
            self.player_steps = {}
            self.player_last_seen = {}

        # When frames are too far apart (slow hardware, or a seek), players can't be followed from
        # one analyzed frame to the next: each frame is treated as an independent sample instead
        continuous = self.frames == 0 or 0 <= video_time - self.video_time <= MAX_TRACKING_GAP_SECONDS
        if not continuous:
            self.start_new_tracker()

        tracks = self.track_players(player_result)
        players, assignment = self.player_identity_keeper.update(frame, video_time, tracks)
        self.player_team.update(assignment)
        ball_bbox = self.detect_ball(ball_result, video_time)
        tactical_positions = {} if self.fast else self.get_tactical_positions(court_result, players)
        events = self.update_possession(players, ball_bbox, assignment, video_time, continuous)
        self.update_distances(tactical_positions, video_time)

        self.frames += 1
        self.players_in_frame = len(players)
        if self.holder_team in self.control_frames:
            self.control_frames[self.holder_team] += 1
        for player_id in players:
            self.player_last_seen[player_id] = video_time
        self.video_time = video_time

        annotated = self.draw(frame, players, ball_bbox, tactical_positions, assignment) if draw else None
        return annotated, events

    @staticmethod
    def new_tracker():
        # Every track gets an ID on its first frame: after a restart (below) the tracker
        # may only ever see one frame
        return PlayerTracker.new_tracker(minimum_consecutive_frames=1)

    def start_new_tracker(self):
        """
        Restart ByteTrack, which reports every player on its first frame. Its track IDs
        start over, and PlayerIdentityKeeper matches the new tracks to the players it
        remembers, so player IDs carry on.
        """
        self.player_tracker.tracker = self.new_tracker()
        self.player_identity_keeper.forget_tracks()
        self.streak_player = -1
        self.last_holder = -1

    def predict(self, model, frame, conf=DETECTION_CONFIDENCE):
        return model.predict(frame, conf=conf, device=self.device, half=self.half, verbose=False)[0]

    def predict_batch(self, model, frames, conf=DETECTION_CONFIDENCE):
        return model.predict(frames, conf=conf, device=self.device, half=self.half, verbose=False)

    def track_players(self, result):
        """ByteTrack tracks for this frame: {track_id: {"bbox": bbox}}."""
        detections = PlayerTracker.get_player_detections(result)
        detections = self.player_tracker.tracker.update_with_detections(detections)
        return {int(track_id): {"bbox": bbox.tolist()}
                for bbox, track_id in zip(detections.xyxy, detections.tracker_id)}

    def detect_ball(self, result, video_time):
        ball_class_id = {name: class_id for class_id, name in result.names.items()}['Ball']

        detections = sv.Detections.from_ultralytics(result)
        detections = detections[(detections.class_id == ball_class_id) & (detections.confidence >= DETECTION_CONFIDENCE)]
        if len(detections) == 0:
            return None
        bbox = detections.xyxy[detections.confidence.argmax()].tolist()

        # The ball can't have moved further than it could travel since the last good sighting
        if self.last_ball is not None:
            last_bbox, last_time = self.last_ball
            max_distance = max_ball_pixels_per_second(result.orig_shape[1]) * (video_time - last_time)
            if measure_distance(get_center_of_bbox(last_bbox), get_center_of_bbox(bbox)) > max_distance:
                return None
        self.last_ball = (bbox, video_time)
        return bbox

    def get_tactical_positions(self, court_result, players):
        keypoints = court_result.keypoints
        # Crowd shots, replays and ads have no court in view
        if keypoints is None or len(keypoints) == 0:
            return {}
        keypoints = self.tactical_view_converter.validate_keypoints([keypoints])
        return self.tactical_view_converter.transform_players_to_tactical_view(keypoints, [players])[0]

    def update_possession(self, players, ball_bbox, assignment, video_time, continuous=True):
        """
        Live port of BallAquisitionDetector.detect_ball_possession plus pass/interception detection.

        For a frame that isn't continuous with the previous one, the closest player counts as
        holding the ball (good enough for sampling ball control), but passes and interceptions
        are only detected when possession can be followed from frame to frame.
        """
        self.holder = -1
        self.holder_team = -1
        if ball_bbox is None:
            return []

        self.ball_aquisition_detector.set_video(frame_width=self.frame_width)
        candidate = self.ball_aquisition_detector.find_best_candidate_for_possession(
            get_center_of_bbox(ball_bbox), players, ball_bbox
        )
        if candidate == -1:
            self.streak_player = -1
            return []
        if not continuous:
            self.holder = candidate
            self.holder_team = assignment.get(candidate, -1)
            return []
        if candidate != self.streak_player:
            self.streak_player = candidate
            self.streak_start = video_time
        if video_time - self.streak_start < MIN_POSSESSION_SECONDS:
            return []

        self.holder = candidate
        self.holder_team = assignment.get(candidate, -1)

        events = []
        ball_was_loose_briefly = (self.last_holder_time is not None
                                  and video_time - self.last_holder_time <= MAX_LOOSE_BALL_SECONDS)
        if self.last_holder != -1 and self.holder != self.last_holder and ball_was_loose_briefly:
            if self.holder_team == self.last_holder_team and self.holder_team != -1:
                self.passes[self.holder_team] += 1
                events.append(self.make_event("pass", self.holder_team, video_time))
            elif self.holder_team != -1 and self.last_holder_team != -1:
                self.interceptions[self.holder_team] += 1
                events.append(self.make_event("interception", self.holder_team, video_time))

        self.last_holder = self.holder
        self.last_holder_team = self.holder_team
        self.last_holder_time = video_time
        return events

    def make_event(self, event_type, team, video_time):
        return {
            "type": event_type,
            "team": team,
            "video_time": round(video_time, 2),
            "from_player": self.last_holder,
            "to_player": self.holder,
        }

    def update_distances(self, tactical_positions, video_time):
        for player_id, position in tactical_positions.items():
            # Distance is measured between smoothed positions: raw ones jitter, and every
            # jitter would count as running (see SpeedAndDistanceCalculator)
            smoother = self.player_positions.get(player_id)
            if smoother is None or video_time - smoother.last_time > NEW_STRETCH_SECONDS:
                smoother = PositionSmoother()
                self.player_positions[player_id] = smoother
            previous_time, previous_position = smoother.last_time, smoother.last_position
            current_position = smoother.add(video_time, self.speed_and_distance_calculator.to_meters(position))
            if previous_time is None:
                continue

            elapsed = video_time - previous_time
            if elapsed <= 0:
                continue
            meters = measure_distance(current_position, previous_position)
            if meters / elapsed * 3.6 > MAX_PLAYER_SPEED_KMH:
                continue

            self.player_distance[player_id] = self.player_distance.get(player_id, 0) + meters
            steps = self.player_steps.setdefault(player_id, deque())
            steps.append((video_time, meters, elapsed))
            while video_time - steps[0][0] > SPEED_WINDOW_SECONDS:
                steps.popleft()
            self.player_speed[player_id] = sum(s[1] for s in steps) / sum(s[2] for s in steps) * 3.6

    def draw(self, frame, players, ball_bbox, tactical_positions, assignment):
        frame = self.player_tracks_drawer.draw([frame], [players], [assignment], [self.holder])[0]
        if ball_bbox is not None:
            frame = self.ball_tracks_drawer.draw([frame], [{1: {"bbox": ball_bbox}}])[0]
        if self.fast:
            return frame
        converter = self.tactical_view_converter
        return self.tactical_view_drawer.draw([frame],
                                              converter.court_image_path,
                                              converter.width,
                                              converter.height,
                                              converter.key_points,
                                              [tactical_positions],
                                              [assignment],
                                              [self.holder])[0]

    def get_stats(self, recent_seconds=5, max_players=12):
        """Running totals for the web UI and the saved summary."""
        frames = max(self.frames, 1)
        team_distance = {1: 0.0, 2: 0.0}
        for player_id, distance in self.player_distance.items():
            team = self.player_team.get(player_id)
            if team in team_distance:
                team_distance[team] += distance

        recent_players = [player_id for player_id, seen in self.player_last_seen.items()
                          if self.video_time - seen <= recent_seconds]
        recent_players.sort(key=lambda player_id: self.player_distance.get(player_id, 0), reverse=True)

        return {
            "fast_mode": self.fast,
            "video_time": round(self.video_time, 2),
            "frames_analyzed": self.frames,
            "players_in_frame": self.players_in_frame,
            "ball_control_pct": {team: round(100 * count / frames, 1) for team, count in self.control_frames.items()},
            "passes": dict(self.passes),
            "interceptions": dict(self.interceptions),
            "team_distance_m": {team: round(distance, 1) for team, distance in team_distance.items()},
            "holder": {"player": self.holder, "team": self.holder_team},
            "players": [{
                "id": player_id,
                "team": self.player_team.get(player_id, -1),
                "distance_m": round(self.player_distance.get(player_id, 0), 1),
                "speed_kmh": round(self.player_speed.get(player_id, 0), 1),
            } for player_id in recent_players[:max_players]],
        }
