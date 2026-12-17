// Physical screen geometry: converting between page pixels and centimetres in camera space.
//
// Assumption (true for almost every laptop): the webcam sits at the top-centre of the screen,
// in the same plane as the display. Camera coordinates: x right, y down, z towards the user.
// Small errors here (camera a bit off-centre, bezel height) are soaked up by calibration.

/** Common screen sizes (diagonal inches) for the settings menu. */
export const SCREEN_SIZES = [11.6, 13.3, 13.6, 14, 15.3, 16, 17, 21.5, 24, 27, 32];

/** Best guess of the diagonal from the CSS screen size (Mac laptops have recognisable defaults). */
export function guessDiagonal(cssWidth, cssHeight) {
  const known = { "1280x800": 13.3, "1440x900": 13.3, "1470x956": 13.6, "1512x982": 14, "1710x1107": 15.3, "1728x1117": 16, "1536x960": 15.3, "2560x1440": 27 };
  const key = `${cssWidth}x${cssHeight}`;
  if (known[key]) return known[key];
  if (cssWidth <= 1366) return 13.3;
  if (cssWidth <= 1536) return 14;
  if (cssWidth <= 1920) return 15.6;
  return 24;
}

export class Screen {
  /**
   * @param cssWidth,cssHeight  screen size in CSS pixels (window.screen.width/height)
   * @param diagonalInches      physical diagonal of the display area
   * @param cameraAboveCm       gap between the camera and the top edge of the display area
   */
  constructor({ cssWidth, cssHeight, diagonalInches, cameraAboveCm = 0.8 }) {
    Object.assign(this, { cssWidth, cssHeight, diagonalInches, cameraAboveCm });
    this.cmPerPx = (diagonalInches * 2.54) / Math.hypot(cssWidth, cssHeight);
  }

  /** Screen pixel (relative to the screen's top-left) -> camera-space point in cm (z = 0). */
  toCamera({ x, y }) {
    return [(x - this.cssWidth / 2) * this.cmPerPx, y * this.cmPerPx + this.cameraAboveCm, 0];
  }

  /** Camera-space point in the screen plane -> screen pixel. */
  toScreen([X, Y]) {
    return { x: X / this.cmPerPx + this.cssWidth / 2, y: (Y - this.cameraAboveCm) / this.cmPerPx };
  }
}

/**
 * Where the page's viewport sits on the physical screen. Browsers report the window position
 * (screenX/Y) and the size of their toolbars (outerHeight - innerHeight), which is enough to
 * convert page coordinates to screen coordinates.
 */
export function viewportOffset(win = globalThis) {
  if (!win.screenX && win.screenX !== 0) return { x: 0, y: 0 };
  const toolbar = Math.max(0, (win.outerHeight ?? win.innerHeight) - win.innerHeight);
  const border = Math.max(0, ((win.outerWidth ?? win.innerWidth) - win.innerWidth) / 2);
  return { x: win.screenX + border, y: win.screenY + toolbar };
}
