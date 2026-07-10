# Gesture Meme 🙈

A Python project that recognizes facial expressions and hand gestures in real time and displays the matching meme image.

## Installation

```bash
pip install mediapipe opencv-python pandas scikit-learn
```

## Usage — 3 Steps

### 1. Collect Data

```bash
python collect_data.py
```

- Stand in front of the camera for each pose.
- Once the countdown ends, perform the pose and hold it still.
- 200-300 samples are collected for each pose, creating `dataset.csv`.

**Available Poses:** `thinking`, `neutral`, `happy`, `sticking_tongue`, `scared`, `flirty`, `confused`

### 2. Train the Model

```bash
python train_model.py
```

- Reads `dataset.csv` and trains a k-NN classifier.
- Prints the test accuracy.
- Saves the trained model as `model.pkl`.

### 3. Run the Application

```bash
python main.py
```

- Opens the webcam and starts real-time pose recognition.
- Press `q` to quit.

## Meme Images

Create a `memes/` folder and add your meme images using the following filenames:

```
memes/
├── thinking.jpg
├── neutral.jpg
├── happy.jpg
├── sticking_tongue.jpg
├── scared.jpg
├── flirty.jpg
└── confused.jpg
```

JPG, PNG, and WEBP image formats are supported.

## Project Structure

```
project/
├── collect_data.py
├── train_model.py
├── main.py
├── dataset.csv        ← Created after data collection
├── model.pkl          ← Created after training
└── memes/
    └── *.jpg
```

## Tips

- **For better accuracy:** Collect data under different lighting conditions and from multiple camera angles for each pose.
- **Recognition is too slow:** Decrease the `CONFIRM_MIN` value in `main.py`.
- **Incorrect predictions:** Increase `SAMPLES_PER_POSE` and collect more training data.
- **Add a new pose:** Add it to the `POSES` list in `collect_data.py`, update `POSE_CONFIG` in `main.py`, then retrain the model.
- **For a better result:**  If capturing 200–300 shots does not yield sufficient results, try again by increasing the number of photos to create a new dataset; in some cases, the system may fail to make distinctions with a 200-photo dataset, making it necessary to increase the count.
