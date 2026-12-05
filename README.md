# fivean

Communicate with your hands: fivean turns fingerspelling, your own signs and air drawings
into captions and speech, using computer vision and neural networks that run entirely on
your device.

**Try it in your browser: https://erick-6.github.io/fivean/** (laptop with a webcam; Chrome, Edge or Safari)

![fivean start page: "Say it with your hands." next to a hand drawn in blue lines](docs/start.jpg)

## Web app

| Sign Alphabet | Teach It Live | Air Draw |
|---|---|---|
| ![Fingerspelling O completes the word HELLO in the caption](docs/sign-alphabet.jpg) | ![A taught sign is recognized and its phrase, I need help, is captioned](docs/teach-it-live.jpg) | ![A sun drawn in the air is recognized; How it works shows the network's input and feature maps](docs/air-draw.jpg) |

<sub>Screenshots use hand skeletons on a blank camera feed. NZSL beta: ![Pointing at the index fingertip types the NZSL vowel E](docs/sign-nzsl.jpg)</sub>

| Mode | What it does | How it works |
|------|--------------|--------------|
| **1 Sign Alphabet** | Fingerspell in **ASL**, or **NZSL (beta)**. Hold a letter until its underline fills to type it; lower your hand to end a word, which is spoken. Enter speaks the sentence, Tab completes a word. | ASL: an MLP (63→256→256→64→26) trained in PyTorch on 2,122 letters that several people signed into webcams ([ASLNow!](https://huggingface.co/datasets/sid220/asl-now-fingerspelling), MIT License), run in plain JavaScript. 98.7% on held-out samples; expect less for hands unlike the dataset's, which is what recording your own letters fixes. NZSL uses the two-handed British manual alphabet: vowels are detected from geometry (which fingertip of the open hand the index finger touches); other letters are taught by each signer and matched against their own examples. In both languages you can record your own version of any letter. |
| **2 Teach It Live** | Teach your own signs and give each a phrase ("I need help", "Water"). Make the sign and fivean captions and says the phrase. | A 65k-parameter neural network trained from scratch in the browser, in about a second, on the frames you recorded. Signs are saved in your browser. |
| **3 Air Draw** | Pinch to draw in the air; the app guesses the sketch, captions it and says it. Press G for a timed challenge. | CNN trained in PyTorch on 312k Google Quick, Draw! sketches (26 classes, 95.3% validation accuracy), exported to TensorFlow.js. |

- **Captions first:** whatever your hands say appears as a large caption under the camera and is spoken aloud. Press **S** to show it full screen to the person you're talking with.
- **Private:** video and all models stay in the browser. Fonts and libraries are bundled, so the page makes no third-party requests.
- **No install:** open the link and allow the camera.
- **How it works** (X): see the steps, the 28×28 picture the CNN sees, its feature maps and the live training curve.

Design: warm paper and ink with one ballpoint-blue accent for anything live, set in Newsreader (captions, headings)
and Instrument Sans (interface). It follows your system's light or dark mode and respects reduced motion.

The web app is plain HTML/JavaScript with no build step. It lives in [`web/`](web), and
GitHub Actions publishes it to GitHub Pages on every push to `main`. To run it locally:

```bash
cd web && python3 -m http.server 8000    # then open http://localhost:8000
```

To update the web models after retraining (`train/train_sketch.py`, `train/train_asl.py`): `python tools/export_web.py`.

NZSL support is a beta. NZSL fingerspelling is mostly used for names of people and places; the
full alphabet is on [NZSL Online](https://www.nzsl.nz/alphabet).

## Desktop app (Python)

The original Python + PyTorch + OpenCV app, with four demos and offline training. It runs on a laptop without a browser.

| Key | Demo | What the audience sees | The deep learning inside |
|-----|------|-----------------------|--------------------------|
| 1 | **Sign Language** | Fingerspell ASL letters. They're typed into a sentence and spoken aloud. | Same ASL network as the web app (ASLNow! webcam data). |
| 2 | **Teach It Live** | A volunteer invents 2+ gestures (static or moving). The network learns them in seconds. | GRU sequence model trained from scratch on the laptop, with a live loss curve. |
| 3 | **Air Draw** | Pinch to draw in the air. The AI guesses the sketch. Press G for a timed challenge. | CNN trained on 312k Google Quick, Draw! sketches (26 classes). |
| 4 | **Rock Paper Scissors** | Play against an AI that learns your habits. Press C for "cheat mode". | GRU predicts your next move from your history and fine-tunes after every round. |

The bottom bar always shows the keys for the current demo. Press **X** in any mode for **Under the hood**. It shows the pipeline, the 63 numbers the
network sees, a live map of the network's embedding space, the CNN's feature maps, and
the training curves.

## Run it

```bash
./run.sh                 # first run does setup automatically
./run.sh --fullscreen    # for presenting (or double-click fivean.command)
./run.sh --mode 3        # start in Air Draw
./run.sh --list-cameras     # see cameras (the built-in one is used by default)
./run.sh --camera 1        # force a specific camera, e.g. an iPhone via Continuity Camera
./run.sh --video clip.mov  # no camera available? replay a recording
```

The desktop app uses your Mac's built-in camera even when an iPhone is nearby (Continuity Camera).

The Python environment and datasets live in `.venv.nosync/` and `data.nosync/`: the `.nosync`
suffix stops iCloud Drive from syncing them (if Desktop is in iCloud, syncing 1.5 GB made
imports stall for minutes).

First launch: macOS asks for camera access for the app you launch from
(Terminal, iTerm or VS Code). If you missed the prompt, go to System Settings >
Privacy & Security > Camera, enable it, and restart that app.

### Keys

| Everywhere | |
|---|---|
| 1–4 or click a tab | switch demo |
| X | under the hood |
| H | help for the current demo |
| F | fullscreen |
| Q | quit |

| Sign Language | |
|---|---|
| hold a letter | types it when the ring fills (~0.65 s) |
| hide your hand for 1 s | word break (the word is spoken) |
| Tab | autocomplete suggestion |
| Enter | speak the sentence |
| Backspace / C | delete / clear |
| G | ASL alphabet chart (drawn from the training data; your current letter is highlighted) |
| V | voice on/off |
| R, then a letter key | record 3 s of **your** version of that letter |
| T | retrain on public data + your recordings (~20 s, runs in background) |

| Teach It Live | |
|---|---|
| N | new gesture: 2 s countdown, 4 s recording, then type a name and press Enter |
| A | add more samples to the last gesture |
| Backspace / R | remove the last gesture / reset |
| S | speak predictions on/off |

| Air Draw | |
|---|---|
| pinch thumb + index | pen down |
| open palm held 1 s / C | clear |
| Z | undo stroke |
| G | challenge game ("Draw a …" in 25 s) |

| Rock Paper Scissors | |
|---|---|
| hold a fist / Space | start a round |
| C | cheat mode (AI waits for your hand, then counters within milliseconds) |
| R | reset score |

## Demo tips

- **Lighting:** face a window or lamp; avoid strong light behind you. The models use
  hand-joint positions, not pixels, so background and skin tone matter much less than
  for image-based models.
- **Distance:** keep your hand about 40–80 cm from the camera, palm facing it.
- **Before a demo, record your own letters.** Press R and then a letter key for any letter
  that misfires on your hand, then press T. A few seconds per letter makes a big
  difference. Similar letters (M/N/S/T/E, which differ by thumb position) benefit most.
- **Story arc that works:** start with 3 (Air Draw, instant wow), then 2 (teach it with
  a volunteer, so they see learning happen), then 1 (sign language), then 4 (finish
  with cheat mode). Press X during each to explain what's going on.
- J and Z are recognized by their final hand shape (ASL signs them with motion).

## How it works

```
camera ─► MediaPipe hand landmarker ─► 21 joints (x,y,z)
            │
            ├─► normalize: wrist-centered, palm-scaled, left hands mirrored ─► 63 numbers
            │     ├─► MLP ─► 26 letters            (Sign Language)
            │     └─► GRU over 12 frames ─► yours  (Teach It Live)
            ├─► pinch distance ─► strokes ─► 28×28 raster ─► CNN ─► 26 sketches  (Air Draw)
            └─► finger states ─► rock/paper/scissors; GRU predicts your next move (RPS)
```

```
fivean/
  app.py        main loop, camera thread, tabs, X-ray panel, help
  tracker.py    MediaPipe wrapper -> Hand objects (pixels, features, finger states, pinch)
  features.py   pose normalization + augmentation
  models.py     LandmarkMLP, GestureGRU, SketchCNN, MovePredictor
  training.py   training loop, background trainer, PCA embedding maps
  asl.py        ASL dataset assembly / training / loading
  ui.py         system-font text, panels, bars, rings, hand drawing
  modes/        sign.py, teach.py, draw.py, rps.py
train/          train_asl.py, train_sketch.py
tools/          prepare_aslnow.py (dataset -> features), export_web.py (PyTorch -> web)
tests/          selftest.py (headless end-to-end test, no camera needed)
```

## Retraining from scratch

```bash
.venv.nosync/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('sid220/asl-now-fingerspelling', repo_type='dataset', local_dir='data.nosync/raw/aslnow')"
.venv.nosync/bin/python tools/prepare_aslnow.py         # landmarks -> features (aspect + mirror variants)
.venv.nosync/bin/python train/train_asl.py               # ~10 s
.venv.nosync/bin/python train/train_sketch.py            # downloads ~245 MB, ~10 min on M-series GPU
.venv.nosync/bin/python tools/export_web.py              # update the web app's models
```

`tests/selftest.py` drives the desktop app headlessly; it needs a folder of hand photos for
input, which isn't included in this repository.

## Licenses and credits

fivean's own code is MIT licensed (see [LICENSE](LICENSE)). It builds on:

| What | Source | License |
|---|---|---|
| ASL letter training data | [ASLNow!](https://huggingface.co/datasets/sid220/asl-now-fingerspelling) by sid220 | MIT |
| Sketch training data | [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) by Google | CC BY 4.0 |
| Hand tracking | [MediaPipe](https://github.com/google-ai-edge/mediapipe) hand landmarker (`web/vendor/`, `models/hand_landmarker.task`) | Apache 2.0 |
| In-browser CNN | [TensorFlow.js](https://github.com/tensorflow/tfjs) (`web/vendor/`) | Apache 2.0 |
| Fonts | [Newsreader](https://github.com/productiontype/Newsreader), [Instrument Sans](https://github.com/Instrument/instrument-sans) (`web/fonts/`) | SIL OFL 1.1 |
| NZSL alphabet reference | [NZSL Online](https://www.nzsl.nz/alphabet), linked, not copied | — |
