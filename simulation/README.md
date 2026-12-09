# SWaT plant simulation

A 3D model of the six SWaT stages that shows the trained GDN detecting attacks live. Run it from the project root with `make start`; see the main `README.md`.

## How it connects

```
browser  ──SSE /api/stream──▶  server.mjs  ──proxy──▶  python -m swatad.serve (:8000)
         ──POST /api/live/*─▶
```

`swatad.serve` replays the SWaT test recording, 2 steps per second by default. Each step is 10 s of plant time, so it runs at 20× real time. It scores every step with the trained GDN using rolling normalisation, family-wise stage thresholds and 3-of-5 persistence, all updated one step at a time. `tests/test_serve.py` checks that the live alarms match batch scoring of the whole recording.

- **Recorded attacks** are mapped to equipment through the root-cause tags in `localise.py`. An attack counts as detected when its stage alarm starts after the attack began. A stage that was already alarming must clear and alarm again first.
- **Injected attacks** tamper with the component's first SWaT signal: a step change to the other end of the normal range, a frozen reading, or an oscillation. The rest of the plant does not react. PLCs tamper with their stage's actuators. The stage-6 tanks have no SWaT sensor, so they use FIT601, P602 and P603.
- **False alarms** on stages with no attack are logged as VERIFY rows and then dismissed. A stage that just had an attack is excluded for 10 minutes of plant time while it settles.

## What the model catches

| Injected attack | Result |
|---|---|
| Step change or oscillation on a signal that rarely changes: standby pumps, UV401, P401, P501, the stage-6 pumps, most PLCs | usually caught |
| The same on a signal that moves all the time: tank levels, P101, dosing pumps | usually missed |
| Frozen reading | never caught; GDN forecasts from the last 5 steps, so a held value looks normal |

From about 40% of the way through the recording, several stage 4–5 sensors leave their training range. Their forecast errors become very large and hide injected faults.

## Without the trained model

```sh
npm ci && npm run build && npm start
```

With no `DETECTOR_URL` set, the server uses a dummy detector that flags each attack with probability 0.8. It needs no dataset and is meant for working on the 3D scene only. `GET /api/status` reports `gdn-live` or `dummy`.

## Tests

```sh
npm test
```

The tests cover the attack controller, the live feed client, false-alarm verification, repair timers, pipe routing and the server API.

The equipment layout follows the [official SWaT process diagram](https://www.sutd.edu.sg/itrust/wp-content/uploads/sites/15/2025/10/Block-Diagram-of-SWaT-Physical-Process.png). It is an illustration: dimensions and pipe routes are not surveyed, and it does not simulate fluid physics.
