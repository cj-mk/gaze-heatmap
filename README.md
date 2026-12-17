# Gaze Heatmap 👁

**Webcam eye tracking in the browser. Calibrate, read a passage or look at any image, and see a heatmap of where your eyes went. Then replay it.**

**Live demo:** https://cj-mk.github.io/gaze-heatmap. No install, and video never leaves your device.
No camera? Choose *"Try without a camera"*. A simulated 3-D face follows your mouse with its eyes, you can move its head with the keyboard, and the full tracking pipeline runs on it.

![Reading heatmap with numbered fixations](docs/heatmap.png)

## Features
- **Head-movement-robust tracking:** a 3-D head pose (perspective-n-point) plus a geometric gaze ray, so leaning back or turning your head doesn't break calibration.
- **13-point calibration + 5-point validation.** The accuracy you're shown comes from dots the model never trained on.
- **Click-to-correct:** while the live gaze dot is on, clicking something you're looking at adds a labelled sample and refits the model.
- **Drift check** before each test: one dot, a robust (median) intercept correction.
- **Head-position guide:** a live indicator that warns before you drift out of the comfortable zone.
- **Reading analytics:** fixations (I-DT), regressions, return sweeps, fixation rate.
- **Test your own image:** upload a poster, landing page or photo and see where attention goes.
- **Replay:** scrub or play back the gaze trail over the stimulus.
- **A synthetic face simulator** (`src/simulator.js`) with known ground truth, used for tests, benchmarks and the no-camera demo.

## v1 → v2: diagnosing and fixing "it goes crazy when I move my head"

Version 1 regressed screen pixels directly on eye features *and* head-position features. When I used it, small head movements wrecked it. To find out why, I built a **simulator** first: a real 478-point MediaPipe face mesh that can be posed in 3-D, with eyeballs that rotate to look at a known screen point, eyelids that follow, a pinhole camera, landmark jitter and blinks. With ground truth available, I benchmarked both versions on identical frames:

![Benchmark: v1 vs v2 error under head movements](docs/benchmark.svg)

I found three separate problems:
1. **Standardising near-constant inputs.** During calibration the head barely moves, so the head features had tiny standard deviations. Dividing by them turned any later head movement into an enormous, meaningless input (a z-score of 50+). **Fix:** head movement no longer goes into the regression at all; it's handled by geometry.
2. **Parallax.** The iris sits ~1 cm in front of the eye corners, so when the head turns, the iris *appears* to slide relative to the corners even if the eye doesn't move. For a 10° turn that's as large as the whole gaze signal. **Fix:** measure the iris in 3-D (ray–plane intersection; see below).
3. **Perspective.** A head that slides sideways looks slightly *turned* to the camera. A naive landmark alignment reported a phantom 3° rotation for a 10 cm slide. **Fix:** full perspective-n-point head pose.

The benchmark is reproducible: `npm run bench`. With roughly 3× heavier iris jitter (1 px), v2 stays under ~60 px in every condition, while v1 reaches 300–650 px.

## How it works (the maths)

### 1. Head pose: perspective-n-point (`src/headpose.js`)
During calibration, ~450 frames are averaged into a 3-D model of *your* face. Depth comes from the eye span: $Z = f \cdot 6.3\,\text{cm} / \text{span}_{px}$. Each later frame solves

$$\min_{R,\,T}\; \sum_{i \in \text{rigid}} \big\lVert \pi(R M_i + T) - m_i \big\rVert^2, \qquad \pi(X) = \Big(f\tfrac{X_1}{X_3} + c_x,\; f\tfrac{X_2}{X_3} + c_y\Big)$$

over 46 landmarks that move with the skull but not with expressions. I solve it with Gauss–Newton, parametrising rotation updates as $R \leftarrow \exp([\delta]_\times) R$. The Jacobian of a rotated point is then $-[RM_i]_\times$, and each step is a 6×6 linear solve (Cholesky). It's warm-started from the previous frame and converges in a few iterations.

**The focal length doesn't matter (much).** Laptop cameras vary (55–75° field of view) and the browser won't say which yours is. A wrong $f$ scales every depth by the same factor $k$. That factor cancels in the gaze model, because the calibrated gaze slopes absorb $1/k$ (see 3). The tests deliberately run with the wrong field of view.

### 2. Eye-in-head features without parallax (`src/features.js`)
Cast the camera ray through the observed iris pixel, $\mathbf r(\lambda) = \lambda K^{-1}(u, v, 1)^\top$. Transform it into the face-model frame with $R^\top(\mathbf r - T)$, and intersect it with the plane where the iris normally sits. Measure that point relative to the model's (rigid, de-noised) eye corners, in eye widths:

$$u = \frac{(I - m)\cdot e_x}{w}, \quad v = \frac{(I - m)\cdot e_y}{w}$$

I average both eyes, and the iris centre is the mean of MediaPipe's 5 iris points. Lid aperture is a third feature: lids follow vertical gaze, and they collapse in a blink (so blink frames get rejected).

### 3. Gaze ray → screen (`src/gazemodel.js`)
The regression predicts a **direction in the head's frame**, not pixels:

$$\mathbf d_{\text{head}} = (s_x, s_y, -1), \qquad (s_x, s_y) = M\,\phi(u, v, \text{open})$$

where $\phi$ adds the quadratic terms $u^2, v^2, uv$ (the eye is a sphere). The direction is rotated into camera space, $\mathbf d = R\,\mathbf d_{\text{head}}$, and the ray from the eyes $E$ is intersected with the screen plane $z = 0$ (the webcam sits in the screen plane, at the top centre):

$$P = E + \frac{E_z}{-d_z}\,\mathbf d$$

Then $P$ (cm) is converted to page pixels using the screen size and the window's position on screen. For training, each calibration frame's target is turned into the slopes that *would* hit it from that frame's head pose, so $M$ is fitted by ordinary (ridge) least squares.

### 4. Ridge regression and choosing λ
$$\min_{b, w}\; \sum_k \omega_k \big(y_k - b - w^\top z_k\big)^2 + \lambda n \lVert w\rVert^2$$

with standardised $z$, an unpenalised intercept and sample weights $\omega$ (click corrections get extra weight). It's solved through $(Z^\top Z + \lambda n I) w = Z^\top (y - \bar y)$ by Cholesky. I pick $\lambda$ by **leave-one-target-out** cross-validation. The ~36 frames from one dot are nearly identical, so leaving out single frames would leak information and flatter the model.

### 5. Robustness
- **Blinks** are rejected when lid aperture falls below half its calibration median. **Saccade samples** are trimmed per dot with a robust z-score, $|x - \text{med}| > 3 \cdot 1.4826\,\text{MAD}$.
- **Drift correction** takes the *median* intercept shift over a second of frames, and refuses shifts above ~7°. (A bug where one blink frame could throw the whole model off-page was caught by the browser tests; there's now a unit test for it.)
- The **One Euro filter** smooths gaze adaptively: cutoff $f_c = f_{\min} + \beta |\dot{\hat x}|$. That gives heavy smoothing during fixations and little lag during saccades.

### 6. Fixations, reading stats, heatmap
I-DT fixation detection (dispersion ≤ 70 px for ≥ 100 ms). Regressions are backward jumps on the same line; return sweeps are long down-left jumps. The heatmap is a Gaussian kernel density estimate, computed with a separable blur ($O(k)$ per cell instead of $O(k^2)$).

![Accuracy report](docs/calibration-report.png)

## The simulator (`src/simulator.js`)
- The face template is MediaPipe FaceMesh output on a public-domain NASA portrait (`skimage.data.astronaut`), scaled so the irises are 6.3 cm apart.
- Eyeball centres sit 1 cm behind each iris. Each eye rotates so its *visual* axis hits the target, with a per-user κ angle (4–6°) between the visual and optical axes.
- Lids move with vertical gaze (upper 0.8×, lower 0.35×), and blinks happen at ~0.25/s.
- Projection uses a pinhole camera with a randomised field of view. MediaPipe-style relative depth is emulated.
- Jitter is temporally correlated (AR(1), ρ = 0.6): face ~0.5 px, irises ~0.35 px.

## Honest limitations
- **The simulator is optimistic.** It shares v2's assumptions (a rigid face, a spherical eye, a pinhole camera), and real MediaPipe landmarks have biases it doesn't model. The v1-vs-v2 *comparison* is meaningful. The absolute numbers are not what you'll get with a real webcam: expect roughly 1.5–4° (a few words of text).
- The 6.3 cm eye-span prior and the screen-size setting affect absolute geometry. Calibration absorbs most of the error, but not all of it once you move a lot.
- Glasses glare, dim light and backlighting all hurt the iris landmarks.

## Project layout
```
index.html, style.css      UI (no framework, no build step)
src/app.js                 screen flow, drawing, replay
src/headpose.js            perspective-n-point head pose (Gauss–Newton)
src/features.js            eye features: 2-D, and 3-D via ray–plane intersection
src/gazemodel.js           GazeTracker: calibration, gaze rays, corrections, head status
src/calibration.js         targets, weighted ridge, MAD trimming, cross-validation
src/geometry.js            rotations, Jacobi eigen, Horn's absolute orientation (used in the diagnosis)
src/linalg.js              Gram matrix, Cholesky solve
src/screen.js              physical screen geometry, viewport offset
src/simulator.js           synthetic face with ground truth (+ face-template.js)
src/filters.js             One Euro filter
src/fixations.js           I-DT fixations, reading statistics
src/heatmap.js             binning, separable Gaussian blur, colour map
src/sources.js             webcam (MediaPipe) and simulated sources
bench/                     v1-vs-v2 benchmark, chart generator, frozen v1 code
tests/                     65 unit + end-to-end tests (node --test), run in CI
```

## Run it locally
```bash
python3 -m http.server 8000    # open http://localhost:8000
npm test                       # Node 18+, no dependencies
npm run bench                  # regenerate docs/benchmark.json + .svg
```

## What I'd do next
- Personal eye-model calibration: fit κ and the eyeball radius per user (needs calibration at two distances).
- Word-level reading measures (first-fixation duration, skipping rate) by mapping fixations to word boxes.
- A Kalman filter on head pose for smoother tracking through brief face loss.
- A small user study comparing validation error against the simulator's predictions, to quantify how optimistic it is.

## Built with AI assistance
I built this with Claude Code as a pair programmer. I directed the approach and the debugging: reproducing the head-movement failure in a simulator, isolating the three causes, and choosing PnP, ray-plane eye features and geometric gaze rays. I reviewed and tested the code, and the maths above is what I can explain and defend.

## References
- Casiez, Roussel & Vogel (2012). *1€ Filter.* CHI.
- Salvucci & Goldberg (2000). *Identifying Fixations and Saccades in Eye-Tracking Protocols.* ETRA.
- Horn (1987). *Closed-form solution of absolute orientation using unit quaternions.* JOSA A.
- Hansen & Ji (2010). *In the Eye of the Beholder: A Survey of Models for Eyes and Gaze.* IEEE TPAMI.
- Papoutsaki et al. (2016). *WebGazer: Scalable Webcam Eye Tracking Using User Interactions.* IJCAI.
- Rayner (1998). *Eye Movements in Reading and Information Processing.* Psychological Bulletin.
