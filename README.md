# 🏀 Basketball Video Analysis

Analyze basketball footage with automated detection of players, ball, team assignment, and more. This repository integrates object tracking, zero-shot classification, and custom keypoint detection for a fully annotated basketball game experience.

Leveraging the convenience of Roboflow for dataset management and Ultralytics' YOLO models for both training and inference, this project provides a robust framework for basketball video analysis.

Training notebooks are included to help you customize and fine-tune models to suit your specific needs, ensuring a seamless and efficient workflow.

## 📁 Table of Contents

1.  [Features](#-features)
2.  [Prerequisites](#-prerequisites)
3.  [Demo Video](#-demo-video)
4.  [Installation](#-installation)
5.  [Training the Models](#-training-the-models)
6.  [Usage](#-usage)
7.  [Project Structure](#-project-structure)
8.  [Future Work](#-future-work)
9.  [Contributing](#-contributing)
10. [License](#-license)

---

## ✨ Features

- Player and ball detection/tracking using pretrained models.
- Court keypoint detection for visualizing important zones.
- Team assignment with jersey color classification.
- Ball possession detection, pass detection, and interception detection.
- Easy stubbing to skip repeated computation for fast iteration.
- Various “drawers” to overlay detected elements onto frames.

---

## 🎮 Demo Video

Below is the final annotated output video.

[![BasketBall Analysis Demo Video](https://img.youtube.com/vi/xWpP0LjEUng/0.jpg)](https://youtu.be/xWpP0LjEUng)

## 🔧 Prerequisites

- Python 3.8+
- (Optional) Docker

---

## ⚙️ Installation

Setup your environment locally or via Docker.

### Python Environment

1. Create a virtual environment (e.g., venv/conda).
2. Install the required packages:

```bash
pip install -r requirements.txt
```

### Docker

#### Build the Docker image:

```bash
docker build -t basketball-analysis .
```

#### Verify the image:

```bash
docker images
```

## 🎓 Training the Models

Harnessing the powerful tools offered by Roboflow and Ultralytics makes it straightforward to manage datasets, handle annotations, and train advanced object detection models. Roboflow provides an intuitive platform for dataset preprocessing and augmentation, while Ultralytics’ YOLO architectures (v5, v8, and beyond) deliver state-of-the-art detection performance.

This repository relies on trained models for detecting basketballs, players, and court keypoints. You have two options to get these models:

1. Download the Pretrained Weights

   - ball_detector_model.pt  
     (https://drive.google.com/file/d/1KejdrcEnto2AKjdgdo1U1syr5gODp6EL/view?usp=sharing)
   - court_keypoint_detector.pt  
     (https://drive.google.com/file/d/1nGoG-pUkSg4bWAUIeQ8aN6n7O1fOkXU0/view?usp=sharing)
   - player_detector.pt  
     (https://drive.google.com/file/d/1fVBLZtPy9Yu6Tf186oS4siotkioHBLHy/view?usp=sharing)

   Simply download these files and place them into the `models/` folder in your project. This allows you to run the pipelines without manually retraining.

2. Train Your Own Models  
   The training scripts are provided in the `training_notebooks/` folder. These Jupyter notebooks use Roboflow datasets and the Ultralytics YOLO frameworks to train various detection tasks:

   - `basketball_ball_training.ipynb`: Trains a basketball ball detector (using YOLOv5). Incorporates motion blur augmentations to improve ball detection accuracy on fast-moving game footage.
   - `basketball_court_keypoint_training.ipynb`: Uses YOLOv8 to detect keypoints on the court (e.g., lines, corners, key zones).
   - `basketball_player_detection_training.ipynb`: Trains a player detection model (using YOLO v11) to identify players in each frame.

   You can easily run these notebooks in Google Colab or another environment with GPU access. After training, download the newly generated `.pt` files and place them in the `models/` folder.

## Once you have your models in place, you may proceed with the usage steps described above. If you want to retrain or fine-tune for your specific dataset, remember to adjust the paths in the notebooks and in `main.py` to point to the newly generated models.

## 🚀 Usage

You can run this repository’s core functionality (analysis pipeline) with Python or Docker.

### 1) Using Python Directly

Run the main entry point with your chosen video file:

```bash
python main.py path_to_input_video.mp4 --output_video output_videos/output_result.avi
```

- Teams are found automatically: players are split into the two groups whose jerseys look most different, numbered Team 1 and Team 2. To choose which one is Team 1, describe the jerseys, e.g. `--team1 "white shirt" --team2 "red shirt"`.
- By default, intermediate “stubs” (pickled detection results) are used if found, allowing you to skip repeated detection/tracking. Each video gets its own stub folder (`stubs/<video name>/`).
- Use the `--stub_path` flag to specify a custom stub folder, or `--no_stubs` to run everything fresh.

#### How players keep their ID and team

ByteTrack follows players by box overlap from frame to frame, so on its own it gives a player a new ID whenever they're hidden behind someone or leave the picture. `trackers/player_identity.py` sits on top of it: a new track is matched to a player who went missing recently (same team, close to where they were last seen, similar-looking jersey from the CLIP embedding) and keeps that player's ID. The two teams are found by grouping jersey embeddings (the torso only, not the floor or other players) into the two most different-looking groups; for a whole video this is done up front from jerseys sampled across all of it. Each player's team is then decided from all the looks at their jersey, not from a single frame, and a track that ByteTrack swapped onto a player of the other team is detected and corrected. The thresholds are constants at the top of that file and of `trackers/player_tracker.py`.

If players are missed altogether on your own footage (a different camera angle, an amateur court), the player model needs examples like it: upload a few hundred frames from your videos to the Roboflow project, label them and fine-tune with `training_notebooks/basketball_player_detection_training.ipynb`.

### 2) Live YouTube Analysis (Web UI)

Analyze a YouTube live stream (or any YouTube video) while it plays:

```bash
python live_app.py
```

Open http://127.0.0.1:8000, paste a YouTube link and press **Start**. Teams are found automatically a few seconds in; optionally describe each team's jersey (e.g. "white shirt", "red shirt") to choose which is Team 1. The page shows the annotated video with ball control, passes, interceptions, distance and speed updating live. Every run is recorded to `output_live/<date-time>/`:

- `events.csv` – every pass and interception with its time
- `timeline.csv` – running totals after every analyzed frame
- `summary.json` – latest totals

You can also open or drag in a video from your computer. It is uploaded once, to `output_live/_uploads/`, and reused the next time you pick the same file; nothing there is deleted automatically, so remove old copies by hand when you're done with them. Pasting the file's full path into the link box skips the copy entirely.

Options: `--port`, `--host 0.0.0.0` (open it from other devices), `--device cuda:0|mps|cpu`, and `--fast`, which roughly halves the time per frame without a GPU by skipping the ball and court models (the player model also detects the ball). Fast mode has no court map, distance or speed.

Under the video are media controls: play/pause, back and forward 10 seconds, a seek bar and speed (0.25× to 2×), with keyboard shortcuts Space or K to pause and ←/→ or J/L to skip. YouTube videos and local files support all of them. Live streams can be paused; playing again jumps back to the live edge. Slower speeds give the analyzer more frames per second of game, which helps on slow hardware.

The analyzer always works on the newest frame and skips the rest, so it never falls behind the stream, but stats are only as good as the number of frames it gets through. Possession and passes need several analyzed frames per second, which means a CUDA GPU; on a laptop CPU it manages one frame every several seconds.

**Process the whole video** (tick box under the jerseys) skips the player instead: a YouTube video is downloaded first (to the system temp folder, reused for the same video), then every frame is analyzed in order, 16 at a time on the GPU in half precision, with nothing drawn. The page shows progress, speed and time left, and the stats fill in as it goes; `events.csv`, `timeline.csv` (one row per second of video) and `summary.json` are written while it runs, so a run that is cut short keeps everything up to that point. It only works for recorded videos, not live streams.

**Dev mode** (switch at the top of the page) runs a single model on a video so you can check what it detects and how long it takes: the player detector, the ball detector, the court keypoint model (keypoints the court check rejects are drawn grey), or the CLIP team classifier. It shows the model's output with no tracking, its time per step, and every detection in the current frame. The player and ball detectors show only the class the live analysis uses from them (Player, Ball) unless "Show every class" is ticked; both models also detect hoops, refs, the scoreboard, the clock and overlays. Runs are recorded to `output_live/_dev/<date-time>/` as `frames.csv` (what was found and each step's time, per frame) and `summary.json`.

#### Run it on Google Colab (free GPU)

Without an NVIDIA GPU the analysis manages one frame every several seconds. Google Colab lends a free GPU, and [colab/courtside_live.ipynb](colab/courtside_live.ipynb) runs the app there:

1. Zip the project's code (without `venv`, `models`, `input_videos` and `output_live`) as `courtside_live_code.zip` and put it in a `courtside` folder in My Drive.
2. Open the notebook in Colab (File → Upload notebook) and choose Runtime → Change runtime type → T4 GPU.
3. Run all cells and open the link the last step prints.

The notebook downloads the models into `My Drive/courtside/models` once and saves recordings to `My Drive/courtside/output_live`. If YouTube refuses Colab ("Sign in to confirm you're not a bot"), put a `cookies.txt` exported from your browser in `My Drive/courtside`; the app passes it to yt-dlp through the `YTDLP_COOKIES` environment variable.

### 3) Using Docker

#### Build the container if not built already:

```bash
docker build -t basketball-analysis .
```

#### Run the container, mounting your local input video folder:

```bash
docker run \
  -v $(pwd)/videos:/app/videos \
  -v $(pwd)/output_videos:/app/output_videos \
  basketball-analysis \
  python main.py videos/input_video.mp4 --output_video output_videos/output_result.avi
```

---

## 🏰 Project Structure

- `main.py`  
  – Orchestrates the entire pipeline: reading video frames, running detection/tracking, team assignment, drawing results, and saving the output video.

- `trackers/`  
  – Houses `PlayerTracker` and `BallTracker`, which use detection models to generate bounding boxes and track objects across frames.

- `utils/`  
  – Contains helper functions like `bbox_utils.py` for geometric calculations, `stubs_utils.py` for reading and saving intermediate results, and `video_utils.py` for reading/saving videos.

- `drawers/`  
  – Contains classes that overlay bounding boxes, court lines, passes, etc., onto frames.

- `ball_aquisition/`  
  – Logic for identifying which player is in possession of the ball.

- `pass_and_interception_detector/`  
  – Identifies passing events and interceptions.

- `court_keypoint_detector/`  
  – Detects lines and keypoints on the court using the specified model.

- `team_assigner/`  
  – Uses zero-shot classification (Hugging Face or similar) to assign players to teams based on jersey color.

- `configs/`  
  – Holds default paths for models, stubs, and output video.

---

## 🔮 Future Work

As we continue to enhance the capabilities of this basketball video analysis tool, several areas for future development have been identified:

1. **Integrating a Pose Model for Advanced Rule Detection**  
   Incorporating a pose detection model could enable the identification of complex basketball rules such as double dribbling and traveling. By analyzing player movements and positions, the system could automatically flag these infractions, adding another layer of analysis to the video footage.

These enhancements will further refine the analysis capabilities and provide users with more comprehensive insights into basketball games.

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a new branch for your feature or bug fix.
3. Submit a pull request with a clear explanation of your changes.

---

## 🐜 License

This project is licensed under the MIT License.  
See `LICENSE` for details.

---

## 💬 Questions or Feedback?

Feel free to open an issue or reach out via email if you have questions about the project, suggestions for improvements, or just want to say hi!

Enjoy analyzing basketball footage with automatic detection and tracking!
