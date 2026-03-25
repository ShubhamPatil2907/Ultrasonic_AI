import math
import numpy as np

def rotation_matrix(alpha, beta): # input is in radians
    """Yaw (alpha around Z) then pitch (beta around Y)."""
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    Rz = np.array([[ca, -sa, 0],
                   [sa,  ca, 0],
                   [ 0,   0, 1]])
    Ry = np.array([[ cb, 0, sb],
                   [  0, 1,  0],
                   [-sb, 0, cb]])
    return Rz @ Ry

def compute_echo_points(tx, rx, total_path_m, geometry, sensor_mounts, angle_step=5):
    """Return sampled 3D points for one echo locus."""
    
    if rx == 'ROL' or tx == 'ROL':
        print(f"→ compute_echo_points called with tx={tx}, rx={rx}, geometry={geometry}, total_path={total_path_m:.2f}m")
    
    if geometry == 'sphere':
        sensor = rx
        radius = total_path_m       # already one-way for direct (handled earlier)
        alpha = sensor_mounts[sensor]['alpha']
        beta  = sensor_mounts[sensor]['beta']
        R = rotation_matrix(alpha, beta)
        sensor_pos = sensor_mounts[sensor]['pos']
        # δ = np.deg2rad(np.arange(0, 91, angle_step))
        # φ = np.deg2rad(np.arange(-90, 91, angle_step))
        
        δ = np.deg2rad(np.arange(0, 181, angle_step))
        φ = np.deg2rad(np.arange(-180, 181, angle_step))

        d, p = np.meshgrid(δ, φ, indexing='ij')
        x = np.cos(d)*radius
        r = np.sin(d)*radius
        y = r*np.cos(p)
        z = r*np.sin(p)
        pts_local = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
        return pts_local @ R.T + sensor_pos

    # ---- ellipsoid ----
    pos_tx = sensor_mounts[tx]['pos']
    pos_rx = sensor_mounts[rx]['pos']
    L = np.linalg.norm(pos_rx - pos_tx)
    if total_path_m < L:  # physically impossible
        return np.empty((0,3))
    a = total_path_m/2
    c = L/2
    b = math.sqrt(max(a**2 - c**2, 0))
    M = (pos_tx + pos_rx)/2
    e1 = (pos_rx - pos_tx)/L
    ref = np.array([0,0,1]) if abs(e1[2]) < 0.9 else np.array([1,0,0])
    e2 = np.cross(e1, ref); e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    Rloc = np.stack([e1,e2,e3],axis=1)
    θ = np.deg2rad(np.arange(0,181,angle_step))
    ψ = np.deg2rad(np.arange(0,361,angle_step))
    th, ps = np.meshgrid(θ, ψ, indexing='ij')
    x = a*np.cos(th)
    r = b*np.sin(th)
    y = r*np.cos(ps)
    z = r*np.sin(ps)
    pts_local = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    return pts_local @ Rloc.T + M