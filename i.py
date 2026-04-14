# ─────────────────────────────────────────────────
# SECTION 1 — Environment setup (MUST be before import cv2)
# ─────────────────────────────────────────────────

import os

# Tell Windows to use DirectShow instead of MSMF (Media Foundation).
# MSMF sometimes causes the Qt thread ownership warnings on Windows 11.
# "1" means "yes, prefer DirectShow".
os.environ["OPENCV_VIDEOIO_PRIORITY_DSHOW"] = "1"

# Silence noisy Qt debug messages that flood the console.
# "*=false" turns off ALL Qt log categories.
os.environ["QT_LOGGING_RULES"] = "*.debug=false"


# ─────────────────────────────────────────────────
# SECTION 2 — Imports (after env vars)
# ─────────────────────────────────────────────────

import cv2        # OpenCV — camera, image processing, GUI windows
import numpy as np # NumPy — fast array math for pixel operations
import sys        # sys.exit() for clean shutdown, sys.platform for OS checks
import threading  # Run camera capture on a separate thread
import queue      # Thread-safe pipe to pass frames from camera → display

# ─────────────────────────────────────────────────
# SECTION 3 — Shared state between threads
# ─────────────────────────────────────────────────

# A thread-safe queue that holds at most 2 frame-pairs.
# maxsize=2 means: if the display thread is slow, the camera thread
# drops old frames instead of buffering them forever (avoids lag).
frame_queue = queue.Queue(maxsize=2)

# An event flag both threads watch. When set() is called,
# both threads know it's time to stop their loops.
stop_event = threading.Event()


# ─────────────────────────────────────────────────
# SECTION 4 — Camera open helper
# ─────────────────────────────────────────────────

def open_camera():
    # On Windows we try DirectShow (CAP_DSHOW) first — it's more stable
    # than MSMF and avoids Qt threading conflicts.
    # CAP_ANY is the fallback if DirectShow doesn't work.
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]

    for backend in backends:
        for index in range(3):   # Try camera slots 0, 1, 2
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():   # isOpened() returns True if camera found
                print(f"[camera] opened index={index}, backend={backend}")
                return cap       # Return immediately on first success

    return None  # All attempts failed
# ─────────────────────────────────────────────────
# SECTION 5 — Skin detection mask
# ─────────────────────────────────────────────────

def get_skin_mask(hsv_frame):
    # HSV = Hue, Saturation, Value. Better than RGB for color filtering
    # because lighting changes mostly affect V (brightness), not H (color).

    # Range 1: covers lighter and medium skin tones (reddish hues, 0–20°)
    lower1 = np.array([0,   20,  70], dtype=np.uint8)
    upper1 = np.array([20, 255, 255], dtype=np.uint8)

    # Range 2: catches deeper/olive tones that wrap around the hue wheel
    # near 170–180° (HSV hue is circular, so deep reds appear near both
    # 0° and 180°).
    lower2 = np.array([170,  20,  70], dtype=np.uint8)
    upper2 = np.array([180, 255, 255], dtype=np.uint8)

    # inRange() returns a binary mask: 255 (white) where color matches,
    # 0 (black) everywhere else.
    mask1 = cv2.inRange(hsv_frame, lower1, upper1)
    mask2 = cv2.inRange(hsv_frame, lower2, upper2)

    # Combine both masks — a pixel is "skin" if it's in EITHER range.
    combined = cv2.bitwise_or(mask1, mask2)

    # Create a small ellipse-shaped structuring element for morphology ops.
    # (5, 5) is the kernel size — bigger = more aggressive smoothing.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # MORPH_OPEN = erode then dilate.
    # Erode shrinks white blobs → removes tiny noise specks.
    # Dilate grows them back → restores the real skin regions.
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)

    # MORPH_DILATE grows the remaining white regions outward.
    # Fills small gaps inside the hand and makes the mask more solid.
    combined = cv2.morphologyEx(combined, cv2.MORPH_DILATE, kernel, iterations=2)

    return combined


# ─────────────────────────────────────────────────
# SECTION 6 — Background thread: capture + process
# ─────────────────────────────────────────────────

def capture_loop():
    cap = open_camera()
    if cap is None:
        print("[camera] ERROR: no webcam found.")
        stop_event.set()   # Signal main thread to quit too
        return

    # Loop until the main thread signals us to stop
    while not stop_event.is_set():
        ret, frame = cap.read()
        # ret = True/False (did we get a frame?)
        # frame = the actual BGR image as a NumPy array (H x W x 3)

        if not ret:
            print("[camera] failed to grab frame.")
            break

        # Convert BGR → HSV so our skin ranges work correctly.
        # OpenCV reads cameras in BGR order (not RGB).
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Get the binary skin mask
        mask = get_skin_mask(hsv)

        # Apply mask to original frame — keeps only skin-colored pixels,
        # turns everything else black (bitwise AND with the mask).
        result = cv2.bitwise_and(frame, frame, mask=mask)

        # Find the outlines of all white blobs in the mask.
        # RETR_EXTERNAL = only outermost contours (ignores holes inside).
        # CHAIN_APPROX_SIMPLE = compress straight lines to just endpoints
        #                       (saves memory vs storing every pixel).
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            # Pick the largest contour — most likely the hand
            max_contour = max(contours, key=cv2.contourArea)

            # Ignore tiny blobs (noise, reflections).
            # 500 pixels² is a good minimum for a hand.
            if cv2.contourArea(max_contour) > 500:

                # Get the axis-aligned bounding box:
                # x,y = top-left corner, w,h = width and height
                x, y, w, h = cv2.boundingRect(max_contour)

                # Draw a green rectangle around the detected hand.
                # (0,255,0) = green in BGR, 2 = line thickness
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Calculate the center of the bounding box
                cx = x + w // 2
                cy = y + h // 2

                # Draw a red filled circle at the center.
                # (0,0,255) = red in BGR, -1 = filled circle
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

                # Show the contour area as text above the bounding box.
                # Useful for tuning the 500-pixel threshold.
                cv2.putText(
                    frame,
                    f"Area: {int(cv2.contourArea(max_contour))}",
                    (x, y - 10),              # Position: just above the box
                    cv2.FONT_HERSHEY_SIMPLEX, # Clean sans-serif font
                    0.5,                      # Font scale
                    (0, 255, 0),              # Green color
                    1                         # Line thickness
                )

        # Push frames to the queue for the display thread.
        # We use put_nowait (non-blocking) with a try/except
        # so a slow display never stalls the camera.
        try:
            frame_queue.put_nowait((frame, result))
        except queue.Full:
            pass  # Drop this frame — display will catch the next one

    cap.release()   # Always release the camera when done
    stop_event.set()


# ─────────────────────────────────────────────────
# SECTION 7 — Main thread: display only
# ─────────────────────────────────────────────────

def main():
    print("Starting hand detection. Press 'q' to quit.")

    # daemon=True means this thread dies automatically when main() exits,
    # even if capture_loop() is stuck waiting. Prevents zombie threads.
    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()   # Launches capture_loop() in the background

    while not stop_event.is_set():
        try:
            # Wait up to 0.1s for a frame.
            # timeout prevents blocking forever if the camera dies.
            original, filtered = frame_queue.get(timeout=0.1)

        except queue.Empty:
            # No frame yet — still pump the event loop so the window stays
            # responsive (can detect 'q' keypress even without new frames).
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue  # Go back to waiting

        # imshow and waitKey MUST run on the main thread.
        # This is what fixes the Qt thread ownership error.
        cv2.imshow("Original Frame", original)
        cv2.imshow("Filtered Frame", filtered)

        # waitKey(1) waits 1ms for a keypress.
        # & 0xFF masks to 8 bits (needed on some 64-bit systems).
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        # Detect if the user closed the window via the X button.
        # WND_PROP_VISIBLE returns < 1 when the window is gone.
        # The try/except handles the case where the window never existed.
        try:
            if cv2.getWindowProperty("Original Frame", cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

    # ── Cleanup ──────────────────────────────────
    stop_event.set()          # Tell the camera thread to stop
    t.join(timeout=2)         # Wait up to 2s for it to finish cleanly
    cv2.destroyAllWindows()   # Close all OpenCV windows
# ─────────────────────────────────────────────────
# SECTION 8 — Entry point
# ─────────────────────────────────────────────────

# This guard ensures main() only runs when you execute this file directly,
# NOT when another file imports it (e.g. for testing or reuse).
if __name__ == "__main__":
    main()