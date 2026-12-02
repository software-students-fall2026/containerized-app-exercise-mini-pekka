# Gesture Piano

[![ML client CI](https://github.com/software-students-fall2026/containerized-app-exercise-mini-pekka/actions/workflows/ml-client.yml/badge.svg)](https://github.com/software-students-fall2026/containerized-app-exercise-mini-pekka/actions/workflows/ml-client.yml)
[![Web app CI](https://github.com/software-students-fall2026/containerized-app-exercise-mini-pekka/actions/workflows/web-app.yml/badge.svg)](https://github.com/software-students-fall2026/containerized-app-exercise-mini-pekka/actions/workflows/web-app.yml)

Gesture Piano is a browser-based musical instrument that turns webcam-tracked hand gestures into chords and melody notes. The browser captures camera frames, a Python machine-learning service analyzes hand landmarks with [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) and OpenCV, and the browser plays the resulting chords and melody notes using Tone.js. Sessions and musical events are stored in MongoDB and displayed in a history dashboard.

The project is a three-service containerized application: a Flask web app, a Flask machine-learning client, and MongoDB. The camera remains in the browser; it is not attached to a container.

## Team

- [Alissa Wu](https://github.com/alissawu)
- [Pope Cruz](https://github.com/pope-cruz)
- [Khidir Ahmed](https://github.com/khidirahmed)
- [Adil Inayat](https://github.com/ai2652-png)

## Current features

- Capture webcam frames in the browser and send them to the backend for analysis.
- Select a supported key and a major or minor scale.
- Play scale-based chords by holding a left-hand finger pose. A pose must remain stable briefly before it changes the chord.
- See hand-tracking information in the play-page overlay. A fist or a sufficiently long loss of the left hand silences the chord.
- Play melody notes by pinching the right thumb and index finger.
- Move the right hand across eight labeled musical lanes to select notes.
- Play left-hand chords and right-hand melodies simultaneously.
- Start and stop a session. The app stores the session's key, scale, start and end times, and dropout count.
- Record chord and stop events in MongoDB when the musical state changes, rather than storing every frame.
- View saved sessions, chord history, replay, and session statistics on the history page.

The supported keys are `C`, `Db`, `D`, `Eb`, `E`, `F`, `F#`, `G`, `Ab`, `A`, `Bb`, and `B`. The supported scales are `major` and `minor`.

### Left-hand chord poses

The following table shows the mapping in C major. Other keys and scales use the corresponding chord for the selected scale degree.

| Fingers raised | Scale degree | Chord in C major |
| --- | ---: | --- |
| Index | 1 | C |
| Index and middle | 2 | Dm |
| Index, middle, and ring | 3 | Em |
| Index, middle, ring, and pinky | 4 | F |
| All five | 5 | G |
| Thumb | 6 | Am |
| Thumb and index | 7 | Bdim |
| Thumb, index, and middle | 8 | C (higher octave) |
| Fist | — | Silence |

### Right-hand melody controls

| Gesture | Action |
| --- | --- |
| Move across the eight lanes | Select a scale degree |
| Pinch thumb and index finger | Play the selected note |
| Move while pinching | Change the melody note |
| Release pinch | Stop the melody note |
| Fist | Silence |

The eight lanes correspond to the selected key and scale.
In C major, they represent C, D, E, F, G, A, B, and the higher C.

## How to play

1. Open <http://localhost:8000> and allow webcam access.
2. Open **Settings** and choose a key, a major or minor scale, and which hand plays chords (left by default).
3. Press **Start** to begin a session.
4. Hold one of the supported left-hand poses until the chord appears and plays.
5. Move your right hand across the musical lanes and pinch to play melody notes.
6. Release the pinch to silence the melody, or make a left-hand fist to silence the chord.
7. Press **Stop** to end and save the session.
8. Open **History** to review its chord timeline or replay it.

### Known limitations

- Right-hand melody notes are played live but are not persisted in MongoDB.
- Saved sessions currently replay left-hand chords only.
- Independent volume controls for each hand are planned.

## Architecture and data flow

1. The play page requests webcam access and captures a JPEG frame in the browser.
2. The browser sends the frame and active session ID to the Flask web app.
3. The web app forwards the image and the session's stored key and scale to the ML client at `http://ml-client:5001/analyze`.
4. The ML client uses MediaPipe hand landmarks and OpenCV image handling to identify left-hand poses, right-hand pinch gestures, and musical lanes.
5. The web app returns the ML response to the browser, which updates the overlay and plays chords and melody notes independently.
6. The ML client records chord and stop events in MongoDB when the left-hand musical state changes. The web app stores session records and reads the saved data for the history page.

Docker Compose starts these services:

- **`web-app`** — Flask pages and API, including session management, frame forwarding, and the history dashboard. It is the only service published to the host, on port `8000`.
- **`ml-client`** — Internal Flask API on port `5001`. It runs MediaPipe/OpenCV analysis and records musical events.
- **`mongodb`** — The official MongoDB image, storing the `sessions` and `events` collections in the `mongo-data` persistent volume.

Containers connect to one another using Compose service names such as `mongodb` and `ml-client`. These names resolve inside the Compose network; `localhost` inside a container would refer to that same container, not its peers.

## Run with Docker Compose

### Prerequisites

- Docker Desktop with Docker Compose on Windows or macOS, or Docker Engine with the Compose plugin on Linux.
- Git.
- A webcam and a modern browser that supports webcam access.
- Internet access for the initial image/model build and browser audio assets.

The Docker setup is intended to provide a consistent way to run the services. It has not been verified on every operating system, CPU architecture, or Docker installation.

The ML client depends on MediaPipe and OpenCV, so native installation can vary by operating system and CPU architecture. On Intel Macs, check current MediaPipe wheel support before relying on a native Pipenv installation. The Dockerfile installs the required Linux libraries, but Docker Desktop may use host-native or emulated architectures; verify that the image builds on your machine rather than assuming compatibility.

### Setup and start

1. Clone the team repository and enter its root directory:

   ```shell
   git clone https://github.com/software-students-fall2026/containerized-app-exercise-mini-pekka.git
   cd containerized-app-exercise-mini-pekka
   ```

2. Copy `env.example` to `.env`.

   **Windows PowerShell**

   ```powershell
   Copy-Item env.example .env
   ```

   **macOS or Linux**

   ```shell
   cp env.example .env
   ```

3. Review `.env`. The example contains dummy development credentials; replace them if needed and keep the MongoDB credentials in `MONGO_URI` consistent with the MongoDB initialization username and password.
4. Build and start the services:

   ```shell
   docker compose up --build
   ```

   The first build downloads the MediaPipe model and may take longer than subsequent starts.
5. Open <http://localhost:8000> and allow the browser to use the webcam. Use `localhost` rather than a machine IP address: browsers generally restrict webcam access to secure contexts such as `localhost` or HTTPS.

The web app uses host port `8000` to avoid conflicts with macOS AirPlay Receiver, which may occupy port `5000`.

### Stop, restart, and view logs

Press `Ctrl+C` in the Compose terminal, then stop and remove the containers:

```shell
docker compose down
```

The named `mongo-data` volume is retained, so saved sessions remain available when the services are started again:

```shell
docker compose up -d
```

To follow service logs:

```shell
docker compose logs -f web-app ml-client mongodb
```

Do not use `docker compose down -v` unless you intend to delete the MongoDB volume and its saved sessions.

## Environment variables

The Compose services read the root `.env` file. `.env` is ignored by Git; commit only the dummy values in `env.example`, never personal or production credentials.

| Variable | Purpose | Example |
| --- | --- | --- |
| `MONGO_INITDB_ROOT_USERNAME` | MongoDB root username created when the database volume is initialized. | `admin` |
| `MONGO_INITDB_ROOT_PASSWORD` | Password for that MongoDB root user. | `secret` |
| `MONGO_URI` | Connection string used by the Flask services. It uses the Compose hostname `mongodb`, not `localhost`. | `mongodb://admin:secret@mongodb:27017/?authSource=admin` |
| `MONGO_DBNAME` | MongoDB database name used by the application. | `gesture_piano` |
| `ML_CLIENT_URL` | Base URL the web app uses to reach the ML client on the internal Compose network. | `http://ml-client:5001` |

The example username and password are for local development only. If you change them, update `MONGO_URI` to match. MongoDB applies its initialization credentials when its data directory is first created; changing credentials for an existing volume may require a deliberate database reset. Resetting with `docker compose down -v` deletes saved data.

By the due date, provide course admins the actual values for `MONGO_INITDB_ROOT_USERNAME`, `MONGO_INITDB_ROOT_PASSWORD`, `MONGO_URI`, `MONGO_DBNAME`, and `ML_CLIENT_URL` through the instructor-approved private channel. Keep real credentials out of the repository and use dummy values in `env.example`; confirm with the team that the configuration has been delivered.

## Database and starter data

The `sessions` collection stores the session ID, UTC start time, nullable end time, selected key and scale, and dropout count. The `events` collection stores musical changes, including chord and stop events, with their session ID and timestamp. The ML client records events; the web app manages sessions and reads the stored information for history.

To load demo sessions and replayable chord events, run this from the repository
root while Docker Compose is running:

```shell
docker compose exec ml-client python seed.py
```

Open [History](http://localhost:8000/history) to see the demo sessions. Running
the seed command again keeps one copy of each demo session. To remove the demo
data and keep recorded sessions, run:

```shell
docker compose exec ml-client python seed.py --clear
```

## Development and tests

Each Python subsystem has its own `Pipfile` and lock file. Install Python 3.12 and [Pipenv](https://pipenv.pypa.io/en/latest/installation.html). The commands below are run separately from each subsystem directory.

### Web app

```shell
cd web-app
pipenv sync --dev
pipenv run pytest --cov=app --cov=history_data --cov-report=term-missing --cov-fail-under=80
pipenv run black --check .
pipenv run pylint *.py tests/*.py
```

### Machine-learning client

```shell
cd machine-learning-client
pipenv sync --dev
pipenv run pytest --cov=app --cov=hands --cov=logic --cov=music --cov-report=term-missing --cov-fail-under=80
pipenv run black --check .
pipenv run pylint *.py tests/*.py
```

The coverage commands measure the named production modules rather than test files and enforce the assignment's 80% minimum for each subsystem. The tests use fakes and an in-memory MongoDB implementation where appropriate; they do not require a webcam, a running database, or a live ML service.

## Continuous integration

- **ML client:** [`.github/workflows/ml-client.yml`](.github/workflows/ml-client.yml) runs the ML-client tests with an 80% coverage threshold and then builds its Docker image.
- **Web app:** [`.github/workflows/web-app.yml`](.github/workflows/web-app.yml) runs the web-app tests with an 80% coverage threshold and then builds its Docker image.
- **Formatting and linting:** [`.github/workflows/lint.yml`](.github/workflows/lint.yml) runs Black and Pylint for both Python subsystems.
