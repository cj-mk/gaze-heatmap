# Gaze Heatmap 👁

**Webcam eye tracking in the browser: calibrate on nine dots, read a passage, and see a heatmap of where your eyes went.**

**Live demo:** https://cj-mk.github.io/gaze-heatmap — no install. Video never leaves your device.
No camera? Click *"Try without a camera"*: simulated eyes driven by your mouse run through the same calibration and analysis code.

![Reading heatmap with numbered fixations](docs/heatmap.png)

## What it does

1. **Tracks your eyes** with Google's MediaPipe FaceLandmarker (478 face landmarks, including the irises), running locally via WebAssembly.
2. **Calibrates** a mapping from eye/head features to screen pixels. You look at 9 dots, and it fits a ridge regression, choosing the penalty by cross-validation.
3. **Reports honest accuracy:** each dot is predicted by a model that *never saw it* (leave-one-target-out), shown in pixels and in degrees of visual angle.
4. **Records a reading session**, smooths the gaze with a One Euro filter, detects **fixations** (I-DT algorithm), and counts **regressions** (re-reading) and **return sweeps** (line changes).
5. **Draws a heatmap** (a Gaussian kernel density estimate), with optional numbered fixations and scanpath, and lets you download the raw data as JSON.

![Cross-validated calibration accuracy](docs/calibration-report.png)

## The maths

### 1. Features from landmarks
For each eye, let $c_1, c_2$ be the eye corners and $i$ the iris centre. Define the eye axis $e_x = (c_2 - c_1)/\lVert c_2 - c_1\rVert$, its perpendicular $e_y$, and eye width $w = \lVert c_2-c_1\rVert$. The iris offset in the eye's own frame is

$$u = \frac{(i - m)\cdot e_x}{w}, \qquad v = \frac{(i - m)\cdot e_y}{w}, \qquad m = \tfrac{1}{2}(c_1+c_2).$$

Dividing by $w$ makes the features invariant to distance from the camera, and using the eye's own axis makes them invariant to head roll. I also use the lid aperture (it changes when you look down), the head position in the frame, nose-offset proxies for yaw and pitch, and the inter-ocular distance as a scale proxy.

### 2. Ridge regression
The iris moves on a sphere, so its image position is a non-linear function of gaze angle. I expand the eye features quadratically, $\phi(f) = (u, v, \text{open}, u^2, v^2, uv, \text{head terms})$, standardise each column to $z$, and fit each screen coordinate separately:

$$\min_{b,\,w}\; \sum_{k=1}^{n} \big(y_k - b - w^\top z_k\big)^2 + \lambda n \lVert w\rVert^2 .$$

Because $z$ is centred, $b = \bar y$ and

$$(Z^\top Z + \lambda n I)\,w = Z^\top (y - \bar y).$$

The matrix is symmetric positive definite for $\lambda > 0$, so I solve it with a **Cholesky factorisation** (`src/linalg.js`) instead of inverting it. Standardising first means one $\lambda$ penalises every feature on the same scale, and the intercept is left unpenalised.

### 3. Choosing λ: leave-one-*target*-out cross-validation
Each dot yields ~30 highly correlated frames. Ordinary leave-one-*sample*-out CV would leak, because a sample's near-identical neighbours stay in the training set, so it would overstate accuracy. Instead I hold out **all samples from one dot**, fit on the other 8, and measure how far the mean prediction lands from the held-out dot. I average over the 9 dots and pick $\lambda$ from a log grid $10^{-4}\dots 1$. This also tests *extrapolation*: corner dots are predicted from a model that never saw that corner.

### 4. Robust outlier removal
Blinks and late saccades produce wild samples. For each dot and each of $u, v$, I drop samples with $|x - \text{median}| > 3 \times 1.4826 \cdot \text{MAD}$. (The factor 1.4826 makes the MAD a consistent estimator of $\sigma$ under normality.) I use median and MAD rather than mean and SD because they aren't dragged around by the outliers they're meant to catch.

### 5. One Euro filter
Gaze is jittery when still and must be responsive during saccades. The [One Euro filter](https://gery.casiez.net/1euro/) is exponential smoothing $\hat x_t = \hat x_{t-1} + \alpha(x_t - \hat x_{t-1})$ with

$$\alpha = \frac{1}{1 + \tau/\Delta t},\quad \tau = \frac{1}{2\pi f_c},\quad f_c = f_{\min} + \beta\,|\dot{\hat x}|,$$

so the cutoff frequency rises with speed. This gives heavy smoothing during fixations and little lag during jumps. The tests check that jitter falls and that higher $\beta$ reduces lag.

### 6. Fixations (I-DT) and reading statistics
A window of at least 100 ms is a fixation if its dispersion $(\max x - \min x) + (\max y - \min y)$ is under a threshold; the window grows while it stays compact (Salvucci & Goldberg, 2000). A backward jump on the same line is a **regression**; a long down-left jump is a **return sweep**.

### 7. Heatmap = kernel density estimate
Gaze points are binned on a grid and convolved with a Gaussian. A 2-D Gaussian factorises, $G(x,y) = g(x)\,g(y)$, so I blur rows then columns. That costs $O(k)$ per cell instead of $O(k^2)$.

### 8. Pixels to degrees
Accuracy is reported as visual angle $\theta = \arctan(d_{\text{px}} / \text{px per cm} / D)$, assuming $D = 60$ cm and CSS pixels of 1/96 inch.

## Honest limitations
- Webcam eye tracking is much coarser than infrared lab trackers. Expect an error of a few degrees, roughly a word or two of text, not single letters.
- Calibration assumes your head stays roughly where it was. Big movements need a recalibration (the head features only partly compensate).
- Glasses reflections, dim light and backlighting all hurt accuracy.
- The 9-point grid with a quadratic model is a deliberate choice: more terms would overfit 9 targets, and that's exactly what the cross-validation guards against.

## Project layout
```
index.html, style.css     UI (no framework, no build step)
src/features.js           landmarks -> gaze features
src/calibration.js        ridge regression, outlier trimming, cross-validation
src/linalg.js             Gram matrix, Cholesky solve
src/filters.js            One Euro filter
src/fixations.js          I-DT fixation detection, reading statistics
src/heatmap.js            binning, separable Gaussian blur, colour map
src/sources.js            webcam (MediaPipe) and simulated gaze sources
src/app.js                screen flow and drawing
tests/                    39 unit tests (node --test), run in CI
```

## Run it locally
```bash
python3 -m http.server 8000      # then open http://localhost:8000
npm test                          # Node 18+; no dependencies to install
```
The camera needs `localhost` or HTTPS (GitHub Pages is HTTPS).

## What I'd do next
- A **9-point validation pass** on new positions after calibration, plus drift correction from a single dot between tasks.
- **Word-level analysis:** map fixations to words to measure first-fixation duration and skipping rate, then check the "short words get skipped" effect.
- Replace head-pose proxies with the **facial transformation matrix** to handle head movement properly.
- Compare ridge against a small **Gaussian-process** or kernel ridge model, using the same cross-validation.

## Built with AI assistance
I built this with Claude Code as a pair programmer. I chose the approach (feature design, ridge + target-wise cross-validation, One Euro filtering, I-DT), directed the build, and reviewed and tested the code. The maths above is what I'd expect to be able to explain and defend.

## References
- Casiez, Roussel & Vogel (2012). *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems.* CHI.
- Salvucci & Goldberg (2000). *Identifying Fixations and Saccades in Eye-Tracking Protocols.* ETRA.
- Papoutsaki et al. (2016). *WebGazer: Scalable Webcam Eye Tracking Using User Interactions.* IJCAI.
- Rayner (1998). *Eye Movements in Reading and Information Processing: 20 Years of Research.* Psychological Bulletin.
