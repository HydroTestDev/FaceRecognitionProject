# Face Recognition Learning Project

This is a learning project for experimenting with face detection, face recognition, and basic
face analytics (emotion/age/gender) using OpenCV. It is intended for educational use only.

## What This Does
- Detects faces from a webcam feed
- Recognizes known faces (if trained)
- Optional emotion/age/gender inference (offline, local models only)
- Includes live registration, retraining, snapshots, and attendance logging

## Important Notes
- This project is **not** production-ready.
- Recognition quality depends heavily on the training data you provide.
- Emotion/age/gender models are optional and run only if you supply local model files.

## Quick Start
1. Create a virtual environment and install dependencies.
2. (Optional) Download or add local models for emotion/age/gender.
3. Run the app:
```
python app.py
```

## Controls
- `q` quit
- `f` fullscreen
- `s` snapshot
- `r` register person
- `t` retrain from `data/`
- `c` cycle camera

## Training Data
You can either:
- Add images to `data/<Name>/` and press `t` to train, or
- Use live registration (`r`) to capture samples.

## Offline Models
Set paths in `config.json` for any optional models:
- `emotion_model` (ONNX)
- `age_model` and `age_model_config` (Caffe)
- `gender_model` and `gender_model_config` (Caffe)

## Project Structure
- `app.py` main app
- `train.py` offline trainer from `data/`
- `download_models.py` helper to fetch model files
- `data/` training images (ignored in git)
- `models/` offline model files (ignored in git)

## License
Educational use only.
