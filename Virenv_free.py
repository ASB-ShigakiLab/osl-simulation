import cv2
import math
import time
import os
import sys
import random as rd
import csv
import numpy as np

# Odor source localization simulation in the free (obstacle-free) environment

# Conversion factor to real distance [mm/px]
px2mm = 1.18

# Path to the directory containing the video files
video_dir = 'smokevideo/free/'  # Change this to match your environment

# Extensions of the video files to load (add more if needed)
video_extensions = ['.mp4', '.avi']

# Get the video files in the directory
video_files = [
    os.path.join(video_dir, f)
    for f in os.listdir(video_dir)
    if os.path.splitext(f)[1].lower() in video_extensions
]
if not video_files:
    print("No video files found.")
    sys.exit()

# Color settings (BGR)
normal_color = (255, 255, 255)  # Normal color (white)
highlight_color = (0, 0, 255)   # Color when odor is detected (red)

# Information panel at the bottom of the window
PANEL_H = 66                          # Panel height [px]
PANEL_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Initial position and heading
intxx, intyy = 450, 0  # Initial position [mm] (origin at the odor source)
intdig = 0             # Initial heading [rad] (0: facing left on the screen, i.e., upwind)

radius = 8      # Body circle radius [px]
threshold = 10  # Brightness threshold (range: 0-255)

# ===== Antenna sensor settings (same specification as AgentManager.AddAgentsSensor in the C# version) =====
# Specified in a right-handed frame (counterclockwise positive, + is left), with the agent facing the +x direction.
#   l           : distance from the body center to the sensor center [mm] (polar coordinates)
#   theta       : azimuth of the sensor position [rad] (polar coordinates, + is left, - is right)
#   slope       : sensor tilt [rad] (rotates the whole detection area by this angle)
#   rangeRadius : radius of the detection area [mm] (0 means only the single center pixel)
#   rangeAngle  : angular range of the detection area (start, end) [rad]
#                 (-math.pi/2, math.pi/2) gives a semicircle in front of the sensor
# The highest brightness within the sector-shaped detection area is used as the sensor value.
# Registration order: index 0 = left antenna, index 1 = right antenna
SENSORS = []
def add_sensor(l, theta, slope, rangeRadius, rangeAngle):
    SENSORS.append({
        'l': l,
        'theta': theta,
        'radius': rangeRadius,
        'angle': (rangeAngle[0] + slope, rangeAngle[1] + slope),
    })

SENSOR_L = (radius + 3) * px2mm   # Approx. 13 mm
add_sensor(SENSOR_L,  0.523,  0.523, 6.0, (-math.pi/2, math.pi/2))  # Left antenna
add_sensor(SENSOR_L, -0.523, -0.523, 6.0, (-math.pi/2, math.pi/2))  # Right antenna
# =========================================================================

# Radius of the goal circle drawn on the screen (50 mm = 43 px)
goalR = 43

# Time limit of one trial [s]
timelim = 180

# States of the stereotyped behavior of the silkworm moth
STATE0 = 0  # stay
STATE1 = 1  # surge
STATE2 = 2  # zigzag
STATE3 = 3  # zigzag
STATE4 = 4  # zigzag
STATE5 = 5  # loop

V_SURGE = -20    # Surge speed [mm/s] (negative because heading 0 faces -x)
AV_SURGE = 0.57  # Angular velocity during surge [rad/s]
AV_TURN = 1      # Angular velocity during zigzag and loop [rad/s]

# Upwind heading [rad] (the wind always blows toward +x in the free environment)
bias = 0

success = 0

def fit_pi_rad(a):
    """Wrap an angle to the range from -pi to pi."""
    return (a + math.pi) % (2*math.pi) - math.pi

def mm2px(mm):
    """Convert mm to px (rounded to the nearest integer, as in the C# version)."""
    return int(round(mm / px2mm))

def sensor_geometry(x, y, dig, s):
    """For body position (x, y) [px, image coordinates] and heading dig, return the
    sensor center [px] and the angular range of the detection area (absolute angles, right-handed)."""
    # In this simulator, dig=0 faces left on the screen (-x), and increasing dig rotates clockwise.
    # Convert to the heading in the right-handed frame (y up, counterclockwise positive).
    phi = math.pi - dig
    l = s['l'] / px2mm
    sx = x + l * math.cos(phi + s['theta'])
    sy = y - l * math.sin(phi + s['theta'])   # Sign is flipped because the image y axis points down
    a1 = phi + s['angle'][0]
    a2 = phi + s['angle'][1]
    return sx, sy, min(a1, a2), max(a1, a2)

def sector_brightness(gray, sx, sy, a_min, a_max, R):
    """Return the maximum brightness in the sector with center (sx, sy) [px], radius R [px],
    and angles a_min to a_max (right-handed)."""
    h, w = gray.shape
    cx, cy = int(sx), int(sy)
    center = int(gray[cy, cx]) if (0 <= cx < w and 0 <= cy < h) else 0
    if R <= 0:
        return center
    x0, x1 = max(cx - R, 0), min(cx + R + 1, w)
    y0, y1 = max(cy - R, 0), min(cy + R + 1, h)
    if x0 >= x1 or y0 >= y1:
        return center
    ys, xs = np.mgrid[y0:y1, x0:x1]
    ddx = xs - cx
    ddy = -(ys - cy)                           # Convert to the right-handed frame (y up)
    mask = ddx * ddx + ddy * ddy <= R * R
    span = a_max - a_min
    if span < 2 * math.pi:
        rel = (np.arctan2(ddy, ddx) - a_min) % (2 * math.pi)
        mask &= rel <= span
    vals = gray[y0:y1, x0:x1][mask]
    return max(center, int(vals.max())) if vals.size else center

# Repeat n trials
for ite in range(10):
    # Reset all trial variables so that nothing carries over from the previous trial
    xx, yy = intxx, intyy  # Position [mm] (y is positive downward here)
    dig = intdig           # Heading [rad]
    ttime = 0              # Elapsed time of the trial [s]
    mtime = 0              # Elapsed time in the current state [s]
    mstate = STATE0        # Behavior state
    mdir = 0               # Turn direction (-1: right, 0: center, 1: left)
    trial_end = False      # True when the trial is finished

    # CSV file for the simulation results
    name1 = 'trial' + str(ite) + '.csv'
    print('---------------------------')
    print('simulation_number=' + str(ite))

    # Shuffle the video files
    rd.shuffle(video_files)

    for video_path in video_files:
        print(f"Playing: {video_path}")
        cap = cv2.VideoCapture(video_path)

        # Time step per frame [s], taken from the frame rate of the video so that the smoke flows at its original speed
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            print("Skipped: the video could not be opened or its frame rate is unknown.")
            cap.release()
            continue
        interval = 1/fps

        while True:
            bt = time.perf_counter()

            # Read one frame
            ret, frame = cap.read()

            # When the video has ended, continue with the next one
            if not ret:
                break

            # Convert to grayscale
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Convert real distance to px
            x = xx/px2mm
            y = yy/px2mm + 325

            # End the trial as a failure when the agent reaches the left or right edge of the frame
            frame_width = frame.shape[1]
            if x + radius >= frame_width or x - radius <= 0:
                trial_end = True
                break

            # Compute the sensor positions and detection areas (sectors)
            Left_x, Left_y, angL_min, angL_max = sensor_geometry(x, y, dig, SENSORS[0])
            Right_x, Right_y, angR_min, angR_max = sensor_geometry(x, y, dig, SENSORS[1])

            # Use the highest brightness within the sector as the sensor value
            brightnessL = sector_brightness(gray_frame, Left_x, Left_y, angL_min, angL_max, mm2px(SENSORS[0]['radius']))
            brightnessR = sector_brightness(gray_frame, Right_x, Right_y, angR_min, angR_max, mm2px(SENSORS[1]['radius']))

            # Odor is detected only when the brightness is at or above the threshold
            # while the agent is facing upwind (within +/-90 deg)
            upwind = abs(fit_pi_rad(dig - bias)) < math.pi/2
            detectL = brightnessL >= threshold and upwind
            detectR = brightnessR >= threshold and upwind
            circle_colorL = highlight_color if detectL else normal_color
            circle_colorR = highlight_color if detectR else normal_color

            # Update the turn direction (kept unchanged when neither antenna detects odor)
            if detectL and detectR:
                mdir = 0
            elif detectL:
                mdir = 1
            elif detectR:
                mdir = -1

            # Any detection (re)starts the surge
            if detectL or detectR:
                mstate = STATE1
                mtime = 0

            # State transitions
            if mstate == STATE1:
                if mtime > 0.5:
                    mstate = STATE2
                    mtime = 0
                    if mdir == 0:
                        # Both antennas detected odor: choose left or right with equal probability
                        mdir = rd.choice([-1, 1])
                    else:
                        mdir = -mdir
            elif mstate == STATE2:
                if mtime > 1.2:
                    mstate = STATE3
                    mdir = -mdir
                    mtime = 0
            elif mstate == STATE3:
                if mtime > 1.9:
                    mstate = STATE4
                    mdir = -mdir
                    mtime = 0
            elif mstate == STATE4:
                if mtime > 2.1:
                    mstate = STATE5
                    mdir = -mdir
                    mtime = 0

            # Motion command of each state (v [px/s], do [rad/s])
            if mstate == STATE0:
                v = 0
                do = 0
            elif mstate == STATE1:
                v = V_SURGE/px2mm
                do = -AV_SURGE * mdir
            else:
                v = 0
                do = -AV_TURN * mdir

            # Update the position and heading
            x += v*interval * math.cos(fit_pi_rad(dig))
            y += v*interval * math.sin(fit_pi_rad(dig))
            dig += do*interval

            # Convert px to real distance
            xx = x*px2mm
            yy = (y-325)*px2mm

            # CSV output: time, x, y, heading, left brightness, right brightness
            with open(name1, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([ttime, xx, -yy, dig, brightnessL, brightnessR])

            # Success when the agent comes within 55 mm of the odor source
            dist = math.sqrt(xx*xx + yy*yy)
            if dist <= 55:
                success += 1
                trial_end = True
                break

            # Failure when the time limit is reached
            if ttime >= timelim:
                trial_end = True
                break

            # Draw the agent body (on the color image)
            cv2.circle(frame, (int(x), int(y)), radius, normal_color, 2)
            # Draw the sensor detection areas (sectors). Signs are flipped because OpenCV angles are clockwise
            for (sx, sy, a_min, a_max, s, col) in [
                    (Left_x, Left_y, angL_min, angL_max, SENSORS[0], circle_colorL),
                    (Right_x, Right_y, angR_min, angR_max, SENSORS[1], circle_colorR)]:
                R = mm2px(s['radius'])
                if R > 0:
                    cv2.ellipse(frame, (int(sx), int(sy)), (R, R), 0,
                                -math.degrees(a_min), -math.degrees(a_max), col, -1)
            # Sensor center positions (drawn afterwards because they overlap the detection areas)
            cv2.circle(frame, (int(Left_x), int(Left_y)), 1, (0, 0, 255), -1)
            cv2.circle(frame, (int(Right_x), int(Right_y)), 1, (0, 0, 255), -1)

            # Goal circle
            cv2.circle(frame, (0, 325), goalR, normal_color, 1)

            # Information panel (shown below the simulation view)
            #   Coordinates are in [mm] as in the CSV, with y positive upward. Brightness is shown in red on detection
            panel = np.zeros((PANEL_H, frame.shape[1], 3), np.uint8)
            cv2.line(panel, (0, 0), (frame.shape[1], 0), (90, 90, 90), 1)   # Separator line from the simulation view
            cv2.putText(panel, f"x = {xx:7.1f} mm    y = {-yy + 0.0:7.1f} mm",   # +0.0 prevents displaying -0.0
                        (10, 24), PANEL_FONT, 0.6, normal_color, 1, cv2.LINE_AA)
            cv2.putText(panel, f"Left  = {brightnessL:3d}",
                        (10, 52), PANEL_FONT, 0.6, circle_colorL, 1, cv2.LINE_AA)
            cv2.putText(panel, f"Right = {brightnessR:3d}",
                        (180, 52), PANEL_FONT, 0.6, circle_colorR, 1, cv2.LINE_AA)
            cv2.putText(panel, f"(threshold = {threshold})",
                        (350, 52), PANEL_FONT, 0.5, (160, 160, 160), 1, cv2.LINE_AA)

            # Display the frame
            cv2.imshow('OSL Simulation', np.vstack([frame, panel]))

            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                sys.exit()

            # Wait until the frame interval has passed (real-time playback)
            while time.perf_counter() - bt < interval:
                pass

            # Advance the simulation time by one video frame. The smoke, the agent, and the clock
            # therefore stay synchronized even if the processing is slower than real time
            ttime += interval
            mtime += interval

        # Post-processing of each video
        cap.release()
        if trial_end:
            break

print(f"Success rate: {success/(ite+1)}")

cv2.destroyAllWindows()
