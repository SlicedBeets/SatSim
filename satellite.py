import warp as wp
import numpy as np
import pandas as pd
from skyfield.api import load, EarthSatellite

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
        "inertia": np.zeros((num_sats, 9), dtype=np.float32),
        "inv_inertia": np.zeros((num_sats, 9), dtype=np.float32),

        # Control Inputs / Commands
        "cmd_torque": np.zeros((num_sats, 3), dtype=np.float32),
        "cmd_gimbal_rates": np.zeros((num_sats, 3), dtype=np.float32)
        }

    def dictionary(self):
        return self.data

    def build_from_TLE(self, df : pd.DataFrame, device: str = "cuda") -> wp.array:
        """
        Return the Warp array of satellites from TLE pandas df.
        """
        warp_np_dtype = Satellite.numpy_dtype()
        satellites = np.empty(self.num_sats, dtype=warp_np_dtype)
        
        mu = 398600.4418  # km³/s²
        
        # Calculate semi-major axis
        n = df['Mean Motion'].values * 2 * np.pi / 86400  # rad/s
        a = (mu / n**2) ** (1/3)
        
        # Convert to radians
        i = np.radians(df['Inclination'].values)
        raan = np.radians(df['RAAN'].values)
        aop = np.radians(df['AOP'].values)
        M = np.radians(df['Mean Anomaly'].values)
        e = df['Eccentricity'].values
        
        # Solve Kepler's equation (vectorized)
        E = M.copy()
        for _ in range(10):
            E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        
        # True anomaly
        nu = 2 * np.arctan2(
            np.sqrt(1 + e) * np.sin(E / 2),
            np.sqrt(1 - e) * np.cos(E / 2)
        )
        
        # Distance
        r_norm = a * (1 - e * np.cos(E))
        
        # Position in orbital plane
        r_orb_x = r_norm * np.cos(nu)
        r_orb_y = r_norm * np.sin(nu)
        
        # Velocity in orbital plane
        # h = np.sqrt(mu * a * (1 - e**2))
        # v_orb_x = -mu / h * np.sin(nu)
        # v_orb_y = mu / h * (e + np.cos(nu))
        
        # Rotation to inertial frame (vectorized)
        cos_raan, sin_raan = np.cos(raan), np.sin(raan)
        cos_i, sin_i = np.cos(i), np.sin(i)
        cos_aop, sin_aop = np.cos(aop), np.sin(aop)
        
        # Position transformation

        x = (cos_raan * cos_aop - sin_raan * sin_aop * cos_i) * r_orb_x + \
                (-cos_raan * sin_aop - sin_raan * cos_aop * cos_i) * r_orb_y
        
        y = (sin_raan * cos_aop + cos_raan * sin_aop * cos_i) * r_orb_x + \
                (-sin_raan * sin_aop + cos_raan * cos_aop * cos_i) * r_orb_y
        
        z = (sin_aop * sin_i) * r_orb_x + (cos_aop * sin_i) * r_orb_y
        
        # Velocity transformation
        # vx = (cos_raan * cos_aop - sin_raan * sin_aop * cos_i) * v_orb_x + \
        #         (-cos_raan * sin_aop - sin_raan * cos_aop * cos_i) * v_orb_y
        
        # vy = (sin_raan * cos_aop + cos_raan * sin_aop * cos_i) * v_orb_x + \
        #         (-sin_raan * sin_aop + cos_raan * cos_aop * cos_i) * v_orb_y
        
        # vz = (sin_aop * sin_i) * v_orb_x + (cos_aop * sin_i) * v_orb_y
        
        # Populate structured array
        satellites['pos'][:, 0] = x.astype(np.float32)
        satellites['pos'][:, 1] = y.astype(np.float32)
        satellites['pos'][:, 2] = z.astype(np.float32)
        
        # satellites['vel'][:, 0] = vx.astype(np.float32)
        # satellites['vel'][:, 1] = vy.astype(np.float32)
        # satellites['vel'][:, 2] = vz.astype(np.float32)
        
        # Initialize quaternions (identity quaternion = no rotation)
        satellites['quat'][:, 0] = 0.0  # x
        satellites['quat'][:, 1] = 0.0  # y
        satellites['quat'][:, 2] = 0.0  # z
        satellites['quat'][:, 3] = 1.0  # w (scalar part)
        
        # Zero angular velocity initially
        satellites['ang_vel'][:] = 0.0

        # Default Mass 0 while using SGP4 Propogation
        satellites['mass'] = 0.0

        # Default Size
        satellites['size'] = 0.003  # ~3 meters diameter for Starlink

        # No commands
        satellites['cmd_torque'] = 0.0
        satellites['cmd_gimbal_rates'] = 0.0

        return wp.array(
            data=satellites,
            dtype=Satellite,
            device=device
        )

    def build_from_TLE_sgp4(self, tle_lines: dict, device: str = "cuda") -> wp.array:
        """
        Propagate using SGP4
        
        Args:
            df: DataFrame with satellite data
            tle_lines: Dict mapping satellite names to (line1, line2) tuples
            time: Skyfield Time object for propagation epoch
        """

        warp_np_dtype = Satellite.numpy_dtype()
        satellites = np.empty(self.num_sats, dtype=warp_np_dtype)
        
        ts = load.timescale()
        time = ts.now()
        
        for i, (name, (line1, line2)) in enumerate(tle_lines.items()):
            sat = EarthSatellite(line1, line2, name, ts)
            geocentric = sat.at(time)
            
            pos = geocentric.position.km
            vel = geocentric.velocity.km_per_s
            # Create satellite and propagate
            sat = EarthSatellite(line1, line2, name, ts)
            geocentric = sat.at(time)
            
            # Get position and velocity in km and km/s
            pos = geocentric.position.m
            vel = geocentric.velocity.m_per_s
            
            # Populate
            satellites[i]['pos'] = (pos[0], pos[1], pos[2])
            satellites[i]['vel'] = (vel[0], vel[1], vel[2])
            satellites[i]['quat'] = (0.0, 0.0, 0.0, 1.0)
            satellites[i]['ang_vel'] = (0.0, 0.0, 0.0)
            satellites[i]['mass'] = 0.0
            satellites[i]['size'] = 0.003
            satellites[i]['cmd_torque'] = (0.0, 0.0, 0.0)
            satellites[i]['cmd_gimbal_rates'] = (0.0, 0.0, 0.0)
        
        return wp.array(data=satellites, dtype=Satellite, device=device)