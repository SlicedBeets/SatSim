import warp as wp
import numpy as np

satellite_np_dtype = np.dtype([
    ('pos', np.float32, 3),
    ('vel', np.float32, 3),
    ('quat', np.float32, 4),
    ('ang_vel', np.float32, 3),
    ('mass', np.float32),
    ('size', np.float32),
    ('inertia', np.float32, 9),
    ('inv_inertia', np.float32, 9),
    ('cmd_torque', np.float32, 3),
    ('cmd_gimbal_rates', np.float32, 3)
])

@wp.struct
class Satellite:

    # Orbital State
    pos: wp.vec3 # Position in Inert. Frame # type: ignore 
    vel: wp.vec3 # Velocity in Inert. Frame # type: ignore 

    # Attitude State
    quat: wp.quat # Orienation as Quaternion # type: ignore 
    ang_vel: wp.vec3 # Angular velocity in body frame # type: ignore 

    # Physical Parameters
    mass: float
    size: float   
    inertia: wp.mat33 # Body Inertia Tensor # type: ignore
    inv_inertia: wp.mat33 # Pre-computed Inverse # type: ignore

    # Control Inputs / Commands
    cmd_torque: wp.vec3 # type: ignore
    cmd_gimbal_rates: wp.vec3 # type: ignore

class SatelliteBuilder:
    def __init__(self, num_sats: int):
        """
        Initializes dictionary for satellite parameters to
        pass into warp array using 'build' function.

        :param num_sats: Number of Satellites
        :type num_sats: int
        """
        self.num_sats = num_sats
        self.data = {
        # Orbital State
        "pos": np.zeros((num_sats, 3), dtype=np.float32),
        "vel": np.zeros((num_sats, 3), dtype=np.float32),

        # Rotational State
        "quat": np.tile([0.0, 0.0, 0.0, 1.0], (num_sats, 1)).astype(np.float32),
        "ang_vel": np.zeros((num_sats, 3), dtype=np.float32),

        # Physical Parameters for CUBE-like Sat (diag inertia)
        "mass": np.zeros(num_sats, dtype=np.float32),
        "size": np.zeros(num_sats, dtype=np.float32),
        "inertia": np.zeros((num_sats, 3, 3), dtype=np.float32),
        "inv_inertia": np.zeros((num_sats, 3, 3), dtype=np.float32),

        # Control Inputs / Commands
        "cmd_torque": np.zeros((num_sats, 3), dtype=np.float32),
        "cmd_gimbal_rates": np.zeros((num_sats, 3), dtype=np.float32)
        }

    def dictionary(self):
        return self.data
        
    def set_central_body(self, idx: int = 0, mass: float = 5.972e24, size: float = 10.0):
        """
        Set central body such as sun or earth.

        :param idx: Index for central body
        :type idx: int
        :param mass: Mass for central body
        :type mass: float
        :param size: Radius of central body
        :type size: float
        """
        self.data["pos"][idx] = [0.0, 0.0, 0.0]
        self.data["vel"][idx] = [0.0, 0.0, 0.0]
        self.data["mass"][idx] = mass
        self.data["size"][idx] = size
        return self

    def build(self, device: str = "cuda") -> wp.array:
        """
        Return the Warp array of satellites
        """
        warp_np_dtype = Satellite.numpy_dtype()
        structured_array = np.empty(self.num_sats, dtype=warp_np_dtype)

        for field_name in self.data:
            structured_array[field_name] = self.data[field_name]

        return wp.array(
            data=structured_array,
            dtype=Satellite,
            device=device
        )
