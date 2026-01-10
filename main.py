import warp as wp
import warp.render as rp
import pandas as pd
import numpy as np
from camera_controls import Orbit_Camera_Controller
from satellite import *
from Starlink_Data.database import *
from skyfield.api import load, EarthSatellite

wp.init()

@wp.kernel
def extract_sat_positions(
    satellites: wp.array(dtype=Satellite),
    positions: wp.array(dtype=wp.vec3)):

    tid = wp.tid()
    positions[tid] = satellites[tid].pos

# 1. Setup the Renderer
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

# 1. Create Satellites 
# METHOD 1
# df_sat, num_sats = kepler_df("TLE.txt")
# satelliteBuilder = SatelliteBuilder(num_sats)
# satellites = satelliteBuilder.build_from_TLE(df_sat)
# METHOD 2
tle_dict, num_sats = tle_dictionary("TLE.txt")
satelliteBuilder = SatelliteBuilder(num_sats)
satellites = satelliteBuilder.build_from_TLE_sgp4(tle_lines=tle_dict)

# 2. Camera and Renderer
target_pos = (0.0, 0.0, 0.0)
target_radius = (6371.0*10**3)
positions = wp.zeros(shape=num_sats, dtype=wp.vec3, device='cuda')

renderer = rp.OpenGLRenderer(title="Warp", scaling=1.0, 
                             fps=60, up_axis="Y",
                             screen_width=WINDOW_WIDTH, screen_height=WINDOW_HEIGHT,
                             draw_grid=True, background_color=(0.01, 0.01, 0.01), draw_sky=False,
                             enable_keyboard_interaction=False, enable_mouse_interaction=False,
                             near_plane= target_radius * 0.01, far_plane = target_radius * 10.0)

camera_controller = Orbit_Camera_Controller(renderer, target_pos, target_radius=target_radius, initial_radius_mult=4.0)

# Main Render Loop
frame = 0
while renderer.is_running():

    camera_controller.update()

    renderer.begin_frame(frame / 60.0)

    renderer.render_sphere(
        pos = target_pos,
        radius = target_radius,
        rot = (0.0, 0.0, 0.0, 1.0),
        name = "Earth",
        color=(0.2, 0.6, 0.9), # Blueish
        visible=False
    )

    wp.launch(extract_sat_positions, dim=num_sats, inputs=[satellites, positions])

    renderer.render_points(
        points = positions,
        radius = 20000,
        colors=(1.0, 1.0, 0.0), 
        name="satellites"   
    )

    renderer.end_frame()
    frame += 1

