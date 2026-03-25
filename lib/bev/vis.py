import numpy as np
import matplotlib.pyplot as plt

ECHO_VMIN, ECHO_VMAX = 0, 10
AMP_VMIN,  AMP_VMAX  = 0, 100
            
def _draw_fov_arrows(ax, sensor_mounts, names, length=0.6):
    for name in names:
        sm = sensor_mounts[name]
        sx, sy = sm['pos'][:2]
        a = sm['alpha']   # radians (after normalize_rear_yaws for rear)
        ax.quiver(sx, sy, np.cos(a), np.sin(a), angles='xy', scale_units='xy',
                  scale=1/length, color='w', width=0.005)
            
def visualize_bev(bev, points=None, save_path=None,
                  sensor_mounts=None, sensor_positions=None,
                  extent=[-5,5,-5,5], min_echoes=5):
    """
    Combined visualization:
      – Top row: 4 BEV maps (Echo count, height Δ, Azimuth, Mean Amp)
      – Bottom row: Side view (X–Z echo density)
    """
    titles = ['Echo Count', 'height Δ (max-min)', 'Average Azimuth (°)', 'Mean height']
    cmap = plt.cm.viridis
    cmap.set_under(color='lightgray')

    vmins = [0, 0, -90, 0]
    vmaxs = [10, 50, 90, 100]

    # ---------------- Top-row prep ----------------
    mask = bev[:, :, 0] >= min_echoes
    if np.count_nonzero(mask) < 5: return # nothing to show
    bev_masked = np.copy(bev)
    bev_masked[~mask, :] = 0

    # Front/rear bumper lines
    front_x = rear_x = None
    if sensor_mounts:
        xs_front = [sm['pos'][0] for n, sm in sensor_mounts.items() if n.upper().startswith('F')]
        xs_rear  = [sm['pos'][0] for n, sm in sensor_mounts.items() if n.upper().startswith('R')]
        if xs_front: front_x = float(np.mean(xs_front))
        if xs_rear:  rear_x  = float(np.mean(xs_rear))

    # ---------------- Figure layout ----------------
    fig = plt.figure(figsize=(17, 7))
    gs = fig.add_gridspec(2, 4, height_ratios=[2, 1])
    ax_bev = [fig.add_subplot(gs[0, i]) for i in range(4)]
    ax_side = fig.add_subplot(gs[1, :])

    # ---------------- Top row: BEV maps ----------------
    for i in range(4):
        im = ax_bev[i].imshow(
            bev_masked[:, :, i].T,
            origin='lower',
            extent=extent,
            cmap=cmap,
            vmin=vmins[i],
            vmax=vmaxs[i]
        )

        # Sensor markers + FOVs
        if sensor_mounts:
            names = sensor_positions if sensor_positions else list(sensor_mounts.keys())
            for name in names:
                sm = sensor_mounts[name]
                sx, sy = sm['pos'][0], sm['pos'][1]
                ax_bev[i].plot(sx, sy, 'wo', markersize=6, markeredgecolor='k')
                ax_bev[i].text(sx + 0.1, sy, name, color='white', fontsize=8, weight='bold')
            if '_draw_fov_arrows' in globals():
                _draw_fov_arrows(ax_bev[i], sensor_mounts, names)

        # Bumper lines
        if front_x is not None:
            ax_bev[i].axvline(front_x, color='w', ls='--', lw=1.0)
            ax_bev[i].text(front_x, 4.8, 'Front', color='w', ha='center', va='top', fontsize=8)
        if rear_x is not None:
            ax_bev[i].axvline(rear_x, color='w', ls='--', lw=1.0)
            ax_bev[i].text(rear_x, 4.8, 'Rear', color='w', ha='center', va='top', fontsize=8)

        ax_bev[i].set_title(titles[i])
        ax_bev[i].set_xlabel('X (m)')
        ax_bev[i].set_ylabel('Y (m)')
        plt.colorbar(im, ax=ax_bev[i], fraction=0.046, pad=0.04)
    
    # ---------------- Bottom row: Side view (Echo Count + Mean Amplitude) ----------------
    if points is not None and points.size > 0:
        # ---- Derive BEV grid resolution ----
        x_min_b, x_max_b, y_min_b, y_max_b = extent
        Nx_bev, Ny_bev = bev.shape[:2]
        res_x_bev = (x_max_b - x_min_b) / Nx_bev
        res_y_bev = (y_max_b - y_min_b) / Ny_bev

        # ---- Map points to BEV grid and apply SAME min_echo mask ----
        ix_bev = ((points[:, 0] - x_min_b) / res_x_bev).astype(int)
        iy_bev = ((points[:, 1] - y_min_b) / res_y_bev).astype(int)
        ix_bev = np.clip(ix_bev, 0, Nx_bev - 1)
        iy_bev = np.clip(iy_bev, 0, Ny_bev - 1)
        valid_mask = bev[ix_bev, iy_bev, 0] >= min_echoes
        pts = points[valid_mask]

        if pts.size > 0:
            # ---- Fixed global axes ----
            x_min, x_max = extent[0], extent[1]
            z_min, z_max = -0.1, 4.0
            res_side = 0.05
            Nx_side = int((x_max - x_min) / res_side)
            Nz_side = int((z_max - z_min) / res_side)

            # =====================================================
            # 1️⃣  Echo-count map
            # =====================================================
            echo_count = np.zeros((Nx_side, Nz_side), int)
            ix = ((pts[:, 0] - x_min) / res_side).astype(int)
            iz = ((pts[:, 2] - z_min) / res_side).astype(int)
            valid = (ix >= 0) & (ix < Nx_side) & (iz >= 0) & (iz < Nz_side)
            np.add.at(echo_count, (ix[valid], iz[valid]), 1)

            # =====================================================
            # 2️⃣  Mean-amplitude map
            # =====================================================
            amp_map = np.zeros((Nx_side, Nz_side), float)
            amp_cnt = np.zeros((Nx_side, Nz_side), int)

            mean_amp_vals = bev[ix_bev[valid_mask], iy_bev[valid_mask], 3]  # channel 3 = mean amp
            ix_a = ((pts[:, 0] - x_min) / res_side).astype(int)
            iz_a = ((pts[:, 2] - z_min) / res_side).astype(int)
            valid_a = (ix_a >= 0) & (ix_a < Nx_side) & (iz_a >= 0) & (iz_a < Nz_side)
            for i, j, a in zip(ix_a[valid_a], iz_a[valid_a], mean_amp_vals[valid_a]):
                amp_map[i, j] += a
                amp_cnt[i, j] += 1
            nz = amp_cnt > 0
            amp_map[nz] /= amp_cnt[nz]

            # =====================================================
            #  Create two side-view subplots under BEV grid
            # =====================================================
            gs_side = fig.add_gridspec(2, 4, height_ratios=[2, 1])
            ax_side_left  = fig.add_subplot(gs_side[1, :2])  # Echo count
            ax_side_right = fig.add_subplot(gs_side[1, 2:])  # Mean amplitude

            # ---- Left: Echo-count view ----
            im1 = ax_side_left.imshow(
                echo_count.T, origin='lower',
                extent=[x_min, x_max, z_min, z_max],
                cmap='viridis', vmin=ECHO_VMIN, vmax=ECHO_VMAX
            )
            plt.colorbar(im1, ax=ax_side_left, fraction=0.046, pad=0.04)
            ax_side_left.set_xlabel("X (forward, m)")
            ax_side_left.set_ylabel("Z (height, m)")
            ax_side_left.set_title(f"Side View – Num Echoes (≥ {min_echoes})")
            ax_side_left.set_xlim(x_min, x_max)
            ax_side_left.set_ylim(z_min, z_max)

            # ---- Right: Mean-amplitude view ----
            im2 = ax_side_right.imshow(
                amp_map.T, origin='lower',
                extent=[x_min, x_max, z_min, z_max],
                cmap='viridis', vmin=AMP_VMIN, vmax=AMP_VMAX
            )
            plt.colorbar(im2, ax=ax_side_right, fraction=0.046, pad=0.04)
            ax_side_right.set_xlabel("X (forward, m)")
            ax_side_right.set_ylabel("Z (height, m)")
            ax_side_right.set_title("Side View – Mean Amplitude")
            ax_side_right.set_xlim(x_min, x_max)
            ax_side_right.set_ylim(z_min, z_max)

            # ---- Draw sensor markers on both ----
            if sensor_mounts:
                for name, sm in sensor_mounts.items():
                    sx, sz = sm['pos'][0], sm['pos'][2]
                    for ax_s in [ax_side_left, ax_side_right]:
                        ax_s.plot(sx, sz, 'wo', markersize=5, markeredgecolor='k')
                        ax_s.text(sx + 0.1, sz, name, color='w', fontsize=7, weight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

