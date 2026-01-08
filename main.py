import warp as wp
import warp.render as rp
import numpy as np
from camera_controls import Orbit_Camera_Controller
from satellite import *

wp.init()

# 1. Setup the Renderer
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

renderer = rp.OpenGLRenderer(title="Warp", scaling=1.0, 
                             fps=60, up_axis="Y",
                             screen_width=WINDOW_WIDTH, screen_height=WINDOW_HEIGHT,
                             draw_grid=True, background_color=(0.01, 0.01, 0.01),
                             enable_keyboard_interaction=False, enable_mouse_interaction=False)

# 1. Create Satellites 
num_sats = 1
satelliteBuilder = SatelliteBuilder(1)
data = satelliteBuilder.dictionary()
satelliteBuilder.set_central_body()
satellites = satelliteBuilder.build()

# 2. Camera
DEFAULT_IDX = 0
current_focus_idx = DEFAULT_IDX
target_pos = data["pos"][DEFAULT_IDX]
target_radius = data["size"][DEFAULT_IDX]
camera_controller = Orbit_Camera_Controller(renderer, target_pos, target_radius=target_radius, initial_radius_mult=4.0)

# 3. Scene parameters
radius = data["size"][0]
quat = data["quat"][0]


# Main Render Loop
frame = 0
while renderer.is_running():

    camera_controller.update()

    renderer.begin_frame(frame / 60.0)

    renderer.render_sphere(
        pos = target_pos,
        radius = radius,
        rot = quat,
        name = "Sphere 1",
        color=(0.2, 0.6, 0.9), # Blueish
        visible=True
    )

    renderer.end_frame()
    frame += 1