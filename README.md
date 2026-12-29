# Odor Source Localization Simulation (Free Environment)

A Python simulation of odor source localization based on the stereotyped behavior of the silkworm moth (surge, zigzag, and loop).
A virtual agent with two antennae moves through recorded smoke videos and searches for the odor source in an obstacle-free environment.
The brightness of the smoke is used as the odor signal.

![Screenshot of the simulation](docs/screenshot.png)

## Files

| Path | Description |
|---|---|
| `Virenv_free.py` | Simulation code |
| `smokevideo/free/` | Smoke videos (5 files, 512 x 640 px, 33 fps, 260 s each) |
| `requirements.txt` | Required Python packages |
| `LICENSE` | License of the code (MIT) |
| `smokevideo/LICENSE.md` | License of the videos (CC BY 4.0) |

## Usage

```bash
pip install -r requirements.txt
python Virenv_free.py
```

Run the script from the top directory of this repository, because the video path is relative.
A display is required. Press `q` in the simulation window to quit.

The script runs 10 trials. In each trial, the videos are played in random order.
A trial succeeds when the agent comes within 55 mm of the odor source. It fails when 180 s have passed, when the agent reaches the left or right edge of the frame, or when all videos have ended.
The success rate is printed at the end.

The time step is taken from the frame rate of each video (1/33 s for the included videos). The smoke, the agent, and the clock all advance by one video frame per loop, so they stay synchronized regardless of the processing speed.

## Output

Each trial is saved as `trial0.csv`, `trial1.csv`, and so on, without a header row.

| Column | Content |
|---|---|
| 1 | Time [s] |
| 2 | x [mm] (origin at the odor source) |
| 3 | y [mm] (positive upward) |
| 4 | Heading [rad] (0: upwind, facing left on the screen; clockwise positive) |
| 5 | Brightness at the left antenna (0-255) |
| 6 | Brightness at the right antenna (0-255) |

Results are appended to existing files. Move or delete old CSV files before running the script again.

## Main parameters

| Name | Meaning | Default |
|---|---|---|
| `intxx`, `intyy` | Initial position [mm] | 450, 0 |
| `intdig` | Initial heading [rad] | 0 |
| `threshold` | Brightness threshold for odor detection | 10 |
| `timelim` | Time limit of one trial [s] | 180 |
| `V_SURGE` | Surge speed [mm/s] | -20 (toward the source) |
| `AV_SURGE` | Angular velocity during surge [rad/s] | 0.57 |
| `AV_TURN` | Angular velocity during zigzag and loop [rad/s] | 1 |

## License

- Code: [MIT License](LICENSE)
- Smoke videos (`smokevideo/`): [Creative Commons Attribution 4.0 International (CC BY 4.0)](smokevideo/LICENSE.md)
