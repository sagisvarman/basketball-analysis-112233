"""
A module for reading live (or recorded) video streams frame by frame.

YouTube links are resolved to a direct stream URL with yt-dlp and decoded with OpenCV
on a background thread. Only the newest frame is kept, so a slow analyzer always works
on what is happening now instead of falling further and further behind the stream.

Recorded videos (files and YouTube videos) can be paused, sought, and played slower or
faster. Live streams can be paused too: they keep being read in the background without
handing out frames, so playing again carries on from the live edge.
"""

import os
import tempfile
import threading
import time

import cv2
import yt_dlp

# The models and pixel thresholds were tuned on 720p broadcast footage; at lower
# resolutions most players go undetected. H.264 decodes everywhere OpenCV does.
STREAM_FORMAT = (
    'best[height<=720][vcodec^=avc1]/bestvideo[height<=720][vcodec^=avc1]/'
    'best[height<=720]/best'
)
MAX_RECONNECTS = 6          # Waits 2, 4, 8, 16, 30, 30s: rides out about 90s of network trouble
END_MARGIN_SECONDS = 0.5    # Seeking closer to the end than this lands past the last frame
# Where recorded videos OpenCV can't stream are downloaded to; kept and reused for the same video
DOWNLOAD_PATH = os.environ.get('VIDEO_DOWNLOAD_PATH') or os.path.join(tempfile.gettempdir(), 'courtside_videos')


def _extract(source, download=False, **options):
    """Run yt-dlp on `source` and return the info of the (first) video."""
    options = {'format': STREAM_FORMAT, 'quiet': True, 'no_warnings': True, 'noplaylist': True, **options}
    if os.environ.get('YTDLP_COOKIES'):
        # Cloud servers such as Colab often need a signed-in YouTube session, exported as cookies.txt
        options['cookiefile'] = os.environ['YTDLP_COOKIES']
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(source, download=download)
    except yt_dlp.utils.DownloadError as e:
        if 'Sign in to confirm' in str(e):
            raise RuntimeError(
                "YouTube is blocking this server (\"Sign in to confirm you're not a bot\"). Export your "
                "YouTube cookies as cookies.txt and point YTDLP_COOKIES at it; on Colab, put cookies.txt "
                "in My Drive/courtside and run the Start cell again.") from e
        raise
    if 'entries' in info:
        # Search results and playlists: use the first video
        info = next(iter(info['entries']))
    return info


def resolve_stream(source):
    """
    Turn a YouTube link (or any link yt-dlp understands) into a URL OpenCV can open.

    Args:
        source (str): YouTube link, other video link, or local video file path.

    Returns:
        tuple: (stream_url, title, is_live, duration_seconds), where the duration is None
            when it isn't known up front (local files, live streams).
    """
    if os.path.exists(source):
        return source, os.path.basename(source), False, None

    info = _extract(source)
    return info['url'], info.get('title') or source, bool(info.get('is_live')), info.get('duration')


def download_video(source, on_progress=None, should_stop=None):
    """
    Download a recorded video with yt-dlp: for streams OpenCV can't read itself (such as the
    HLS-only formats YouTube gives signed-in cloud servers), and for analyzing a whole video.
    An earlier download of the same video is reused.

    Args:
        source (str): YouTube (or other) link.
        on_progress (callable): Called with the share downloaded so far, 0 to 1, when known.
        should_stop (callable): Returns True to cancel the download.

    Returns:
        tuple: (path of the downloaded file, video title)
    """
    def hook(progress):
        if should_stop and should_stop():
            raise yt_dlp.utils.DownloadCancelled("Stopped")
        if not on_progress or progress.get('status') != 'downloading':
            return
        total = progress.get('total_bytes') or progress.get('total_bytes_estimate')
        if progress.get('fragment_count'):
            on_progress(min(1.0, (progress.get('fragment_index') or 0) / progress['fragment_count']))
        elif total:
            on_progress(min(1.0, progress.get('downloaded_bytes', 0) / total))

    os.makedirs(DOWNLOAD_PATH, exist_ok=True)
    info = _extract(source, download=True, concurrent_fragment_downloads=8, noprogress=True,
                    progress_hooks=[hook],
                    outtmpl=os.path.join(DOWNLOAD_PATH, '%(id)s.f%(format_id)s.%(ext)s'))
    return info['requested_downloads'][0]['filepath'], info.get('title') or source


def _can_read(cap, rewind=True):
    """Whether a capture hands out real frames; recorded videos are rewound after checking."""
    if not cap.isOpened():
        return False
    ok, frame = cap.read()
    if rewind:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return ok and frame is not None and frame.size > 0


class StreamReader:
    """
    Reads a video stream on a background thread, keeping only the most recent frame.

    Frames are released at real-time speed (times `speed` for recorded videos) for every
    kind of source: recorded videos would otherwise be read as fast as they decode, and
    live HLS streams arrive in segment-sized bursts.

    pause(), play(), seek() and set_speed() can be called from any thread; the reading
    thread carries them out, since an OpenCV capture can't be shared between threads.
    """
    def __init__(self, source, on_status=None):
        self.source = source
        self.on_status = on_status  # Called with a message for the user while opening takes long
        self.downloaded_path = None
        self.title = source
        self.is_live = False
        self.is_remote = not os.path.exists(source)
        self.fps = 30.0
        self.duration = None
        self.finished = False
        self.error = None
        self.current_time = 0.0
        self.paused = False
        self.speed = 1.0

        self._cap = None
        self._latest = None
        self._sequence = 0          # Frames handed out so far: tells new frames from old ones after seeking back
        self._frame_number = 0      # Position in the video of the next frame to read
        self._seek_to = None
        self._repace = False        # Restart real-time pacing from the current frame
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._thread = None

    def open(self):
        """Resolve and open the stream, then start reading. Raises on failure."""
        self._cap = self._open_capture()
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 120 else 30.0
        frame_count = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if self.duration is None and not self.is_live and frame_count > 0:
            self.duration = frame_count / self.fps
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _open_capture(self):
        if self.downloaded_path:
            return cv2.VideoCapture(self.downloaded_path)
        url, self.title, self.is_live, duration = resolve_stream(self.source)
        if duration:
            self.duration = float(duration)
        cap = cv2.VideoCapture(url)
        if _can_read(cap, rewind=not self.is_live):
            return cap
        cap.release()
        if not self.is_remote or self.is_live:
            raise RuntimeError(f"Could not open video stream for {self.source}")

        # A recorded video OpenCV can't stream: download it, then play the file
        if self.on_status:
            self.on_status("Downloading the video first (it can't be streamed here)…")
        self.downloaded_path, _ = download_video(self.source)
        self.is_remote = False
        cap = cv2.VideoCapture(self.downloaded_path)
        if not _can_read(cap):
            raise RuntimeError(f"Could not read the downloaded video {self.downloaded_path}")
        return cap

    def pause(self):
        with self._condition:
            self.paused = True
            self._condition.notify_all()

    def play(self):
        with self._condition:
            self.paused = False
            self._repace = True
            self._condition.notify_all()

    def seek(self, seconds):
        """Jump to `seconds` into a recorded video. While paused, the frame there is still handed out."""
        if self.is_live:
            raise ValueError("Live streams can't skip; press play to return to the live edge.")
        if self.duration:
            seconds = min(seconds, self.duration - END_MARGIN_SECONDS)
        with self._condition:
            self._seek_to = max(0.0, seconds)
            self.current_time = self._seek_to
            self._condition.notify_all()

    def set_speed(self, speed):
        if self.is_live:
            raise ValueError("Live streams only play at normal speed.")
        with self._condition:
            self.speed = speed
            self._repace = True
            self._condition.notify_all()

    def playback(self):
        """Where playback is, for the web UI."""
        with self._condition:
            return {
                "paused": self.paused,
                "position": round(self.current_time, 2),
                "duration": round(self.duration, 2) if self.duration and not self.is_live else None,
                "speed": self.speed,
                "can_seek": not self.is_live,
            }

    def _read_loop(self):
        reconnects = 0
        anchor = None               # (wall clock, video time) that real-time pacing counts from

        while not self._stop_event.is_set():
            with self._condition:
                seek_to, self._seek_to = self._seek_to, None
                if self._repace:
                    anchor, self._repace = None, False
                if self.paused and not self.is_live and seek_to is None:
                    # Nothing to read until play, seek or stop
                    self._condition.wait(timeout=0.5)
                    anchor = None
                    continue
            if seek_to is not None:
                self._seek(seek_to)
                anchor = None

            ok, frame = self._cap.read()
            if not ok or frame is None or frame.size == 0:
                if not self._reconnect(reconnects):
                    break
                reconnects += 1
                anchor = None
                continue
            reconnects = 0

            frame_number = self._frame_number
            self._frame_number += 1
            video_time = frame_number / self.fps
            if anchor is None:
                anchor = (time.monotonic(), video_time)
            delay = anchor[0] + (video_time - anchor[1]) / self.speed - time.monotonic()
            if delay > 0:
                self._stop_event.wait(delay)
            if self.paused and self.is_live:
                continue    # Keep reading to stay at the live edge, but hand nothing out

            with self._condition:
                self._sequence += 1
                self._latest = (self._sequence, frame_number, video_time, frame)
                self.current_time = video_time
                self._condition.notify_all()

        self._cap.release()
        with self._condition:
            self.finished = True
            self._condition.notify_all()

    def _seek(self, seconds):
        self._cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
        position = self._cap.get(cv2.CAP_PROP_POS_FRAMES)
        self._frame_number = int(position) if position >= 0 else round(seconds * self.fps)

    def _reconnect(self, attempts):
        """
        After a failed read, reopen a live stream that dropped, or a remote recording whose
        connection closed (during a long pause, say) at the same position.

        Returns:
            bool: False when the video has simply ended, or reconnecting keeps failing.
        """
        position = self._frame_number / self.fps
        ended = not self.is_live and (not self.is_remote or not self.duration or position >= self.duration - 1)
        if ended or attempts >= MAX_RECONNECTS or self._stop_event.is_set():
            return False

        self._cap.release()
        if self._stop_event.wait(min(2 ** (attempts + 1), 30)):
            return False
        was_live = self.is_live
        try:
            self._cap = self._open_capture()
        except Exception as e:
            self.error = f"Lost connection to the stream: {e}"
            return True     # The next read fails too, which tries again
        self.error = None
        if was_live and not self.is_live:
            # The broadcast is over; don't replay the recording from the start
            return False
        if not was_live:
            self._seek(position)
        return True

    def next_frame(self, after, timeout=1.0):
        """
        Get the newest frame handed out after `after`.

        Args:
            after (int): Sequence number of the last frame the caller has seen, 0 for none.
            timeout (float): Seconds to wait for a newer frame.

        Returns:
            tuple: (sequence, frame_number, video_time_seconds, frame), or None if nothing
                newer arrived.
        """
        def has_new_frame():
            return self._latest is not None and self._latest[0] > after

        with self._condition:
            self._condition.wait_for(lambda: self.finished or has_new_frame(), timeout)
            return self._latest if has_new_frame() else None

    def stop(self):
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)
