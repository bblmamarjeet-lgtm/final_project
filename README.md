# Shoplifting AI Project

## Project structure

- `videos/normal/`: normal video examples
- `videos/theft/`: theft video examples
- `dataset/train/normal`, `dataset/train/theft`: organized training set
- `dataset/val/normal`, `dataset/val/theft`: organized validation set
- `clips/live/`: theft clips saved during live detection
- `clips/screenshots/`: screenshots saved when theft is detected

## Setup

Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

Create and activate a virtual environment (Windows PowerShell example):

```powershell
python -m venv .venv
(.venv) .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Or on Windows CMD:

```cmd
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Scripts

- `prepare_dataset.py`: split videos into `dataset/train` and `dataset/val`
- `rename_videos.py`: rename dataset videos to organized normal/theft filenames
- `train_classifier.py`: train an image classifier on the frame dataset
- `cameradedection.py`: run theft detection on saved videos or webcam input and save clips/screenshots
- `live_theft_detector.py`: alternate live theft detector for webcam or video input
- `working_test.py`: flexible detection test with camera, video, or screen capture modes
- `test_pose.py`: existing pose-based theft video processor

## Usage

1. Organize your source videos under `videos/normal/` and `videos/theft/`.
2. Rename dataset videos for cleaner filenames:

```bash
python rename_videos.py --videos-dir videos
```

3. Split the dataset into train/validation:

```bash
python prepare_dataset.py --videos-dir videos --dataset-dir dataset --split-ratio 0.8
```

4. Extract frames from dataset videos for frame-based training:

```bash
python extract_frames.py --dataset-dir dataset --output-dir frames --frame-skip 10
```

5. Build frame metadata for the extracted image dataset:

```bash
python build_frame_metadata.py --frames-dir frames --output-csv frames_metadata.csv
```

6. Inspect the metadata dataset with a CSV loader:

```bash
python csv_dataset_loader.py --csv frames_metadata.csv --batch-size 16 --img-size 224 --sample
```

7. (Optional) Train a frame classifier using the extracted frames or CSV metadata:

```bash
python train_classifier.py --data-dir dataset --epochs 5 --batch-size 16 --model-out theft_classifier.pth
```

or with CSV metadata:

```bash
python train_classifier.py --csv frames_metadata.csv --epochs 5 --batch-size 16 --model-out theft_classifier.pth
```

8. Evaluate the saved classifier:

```bash
python evaluate_classifier.py --model-path theft_classifier.pth --csv frames_metadata.csv --batch-size 32
```

9. Generate a report with confusion matrix plot:

```bash
python evaluate_report.py --model-path theft_classifier.pth --csv frames_metadata.csv --batch-size 32 --output confusion_matrix.png
```

10. Run live theft detection from camera with `live_theft_detector.py`:

```bash
python live_theft_detector.py --source 0 --model yolov8n-pose.pt --video-save --screenshot
```

11. Run theft detection from camera with `cameradedection.py`:

```bash
python cameradedection.py --camera-index 0 --save-clips --save-screenshots --show
```

12. Run theft detection from a saved video file with `cameradedection.py`:

```bash
python cameradedection.py --video-source videos/theft/your_video.mp4 --save-clips --save-screenshots --show
```

13. Run the flexible detection test script `working_test.py`:

- Webcam mode:
```bash
python working_test.py --mode camera --show
```
- Video file mode:
```bash
python working_test.py --mode video --video-path videos/theft/your_video.mp4 --show
```
- Screen capture mode (requires `mss`):
```bash
python working_test.py --mode screen --show
```

## Notes

- The live detector uses a simple hand/hip distance heuristic to classify `normal` vs `theft`.
- `--video-save` saves a short clip once theft is detected.
- `--screenshot` saves a screenshot at the theft detection frame.
- `yolov8n-pose.pt` must be available in the project root.
- For webcam use, set `--camera-index 0` or the correct device index and make sure the camera is not in use by another app.
- If a source path fails, verify the file exists and the extension is one of `.mp4`, `.avi`, `.mov`, or `.mkv`.
- For `working_test.py`, the default classifier path is `C:\action_training\runs\classify\train\weights\best.pt`; if it is missing the script will still run without classification.
- If `working_test.py` cannot load `mss` for screen capture mode, install it with `pip install mss` or use `--mode camera` / `--mode video`.

## Install screen capture dependency
```bash
pip install mss
```
