import math
from pyglet.window import mouse, key

# ISSUES: Eleveation doesn't Flip but reverses direction of mouse drag

class Orbit_Camera_Controller:
    def __init__(self,
                 renderer, 
                 initial_target,
                 target_radius,  
                 initial_radius_mult= 2.0,
                 initial_azimuth= 0.0,
                 initial_elevation = 0.0,
                 sensitivity = 0.005,
                 zoom_speed = 1.0):
        
        self.renderer = renderer
        self.target= initial_target # Position of Object

        self.camera_radius =  target_radius * initial_radius_mult # Starting Cam Radius
        self.camera_azimuth = initial_azimuth
        self.camera_elevation = initial_elevation

        self.sensitivity = sensitivity
        self.zoom_speed = zoom_speed
        
        self.default_radius_mult = initial_radius_mult
        self.default_azimuth = initial_azimuth
        self.default_elevation = initial_elevation

        # Rendering Parameters
        # self.renderer.camera_near_plane = target_radius * 0.01
        # self.renderer.camera_far_plane = target_radius * 10.0

        # Mouse Dragging State
        self._dragging = False
        self._last_x = 0
        self._last_y = 0

        # Registering Event Handlers
        self._register_events()

    def _register_events(self):
        window = self.renderer.window

        @window.event
        def on_mouse_press(x, y, button, modifiers):
            if button == mouse.LEFT:
                self._dragging = True
                self._last_x = x
                self._last_y = y
        
        @window.event
        def on_mouse_release(x, y, button, modifiers):
            if button == mouse.LEFT:
                self._dragging = False

        @window.event
        def on_mouse_drag(x, y, dx, dy, buttons, modifiers):
            if self._dragging and (buttons & mouse.LEFT):
                delta_x = x - self._last_x
                delta_y = y - self._last_y

                self.camera_azimuth -= delta_x * self.sensitivity
                self.camera_elevation -= delta_y * self.sensitivity

                # Clamping Elevation to prevent Flipping
                self.elevation = max(-math.pi / 2 + 0.01, min (math.pi / 2 - 0.01, self.camera_elevation))

                self._last_x = x
                self._last_y = y

        @window.event
        def on_key_press(symbol, modifiers):
            if symbol == key.W or symbol == key.UP:
                self.camera_radius = self.camera_radius - self.zoom_speed
            if symbol == key.S or symbol == key.DOWN:
                self.camera_radius = self.camera_radius + self.zoom_speed
    def update(self):

        # Add body switching functionality (import possible index from data dict?)

        # ---------- CAMERA ORBIT UPDATE -----------

        # Sphereical to Cartesion Conversion
        cam_x = self.target[0] + self.camera_radius * math.cos(self.camera_elevation) * math.sin(self.camera_azimuth)
        cam_y = self.target[1] + self.camera_radius * math.sin(self.camera_elevation)
        cam_z = self.target[2] + self.camera_radius * math.cos(self.camera_elevation) * math.cos(self.camera_azimuth)

        new_pos = (cam_x, cam_y, cam_z)

        # ---------- CAMERA NORMAL CALCULATION -----------

        front = (
        self.target[0] - cam_x,
        self.target[1] - cam_y,
        self.target[2] - cam_z
        )

        front_len = math.sqrt(front[0]**2 + front[1]**2 + front[2]**2)
        front = (front[0]/front_len, front[1]/front_len, front[2]/front_len)

        # ---------- FINAL RENDER UPDATE -----------
        self.renderer.camera_pos = new_pos
        self.renderer.camera_front = front
