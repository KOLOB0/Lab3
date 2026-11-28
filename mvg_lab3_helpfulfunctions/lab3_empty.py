#!/usr/bin/env python3
"""
Lab 3 - Multi-View Geometry - Epipolar Geometry and Stereo
"""

import numpy as np
import matplotlib.pyplot as plt

from mvg_project_point_to_image_plane import project_points_to_image_plane
from mvg_show_projected_points import show_projected_points
from mvg_compute_epipolar_geom import compute_epipolar_geometry
from mvg_show_epipolar_lines import show_epipolar_lines
from mvg_show_epipoles import show_epipoles


#stuff I added
import mvg_fundamental

def main():
    # Step 1 - Camera 1
    au1, av1, uo1, vo1 = 100, 120, 128, 128
    image_size = (256, 256)

    # Step 2 - Camera 2
    au2, av2, uo2, vo2 = 90, 110, 128, 128
    ax, by, cz = 0.1, np.pi/4, 0.2
    tx, ty, tz = -1000, 190, 230

    # Step 3 - Intrinsics and projection matrices
    K1 = np.array([[au1, 0, uo1], [0, av1, vo1], [0, 0, 1]], float)
    wR1c = np.eye(3)
    wt1c = np.zeros(3)

    # Note: ************** You have to add your own code from here onward ************
    K2 = np.array([[au2, 0, uo2], [0, av2, vo2], [0, 0, 1]], float)

    Rx = np.array([
    [1, 0,          0],
    [0, np.cos(ax), -np.sin(ax)],
    [0, np.sin(ax),  np.cos(ax)]])

    Ry = np.array([
        [ np.cos(by), 0, np.sin(by)],
        [0,           1, 0],
        [-np.sin(by), 0, np.cos(by)] ])

    Rz = np.array([
        [np.cos(cz), -np.sin(cz), 0],
        [np.sin(cz),  np.cos(cz), 0],
        [0,           0,          1] ])

    wR2c = Rx @ Ry @ Rz
    wt2c = np.array([tx, ty, tz])

    P1 = K1 @ np.hstack([wR1c.T, -wR1c.T @ wt1c.reshape(3, 1)])
    P2 = K2 @ np.hstack([wR2c.T, -wR2c.T @ wt2c.reshape(3, 1)])
    
    t_skew = np.array([
        [0, -tz, ty],
        [tz, 0, -tx],
        [-ty, tx, 0] ])

    F = np.linalg.inv(K2).T @ wR2c.T @ t_skew @ np.linalg.inv(K1)

    F /= F[2, 2]
    print("Step 4: Analytically obtained F:\n", F)

    # Step 5,  3D points
    V = np.array([[100,300,500,700,900,100,300,500,700,900,100,300,500,700,900,100,300,500,700,900],
                  [-400,-400,-400,-400,-400,-40,-40,-40,-40,-40,40,40,40,40,40,400,400,400,400,400],
                  [2000,3000,4000,2000,3000,4000,2000,3000,4000,2000,3000,4000,2000,3000,4000,2000,3000,4000,2000,3000]], float)

    # Step 6,  Projection and visualization
    cam1_p2d = project_points_to_image_plane(V, P1)
    cam2_p2d = project_points_to_image_plane(V, P2)

    cam1_fig = show_projected_points(cam1_p2d, image_size, "Projected points on image plane 1")
    cam2_fig = show_projected_points(cam2_p2d, image_size, "Projected points on image plane 2")
    ax1, ax2 = cam1_fig.axes[0], cam2_fig.axes[0]

    _, _, c1, c2 = compute_epipolar_geometry(cam1_p2d, cam2_p2d, F)
    margins = ((-400, 300), (1, 400))
    show_epipolar_lines(ax1, ax2, c1, c2, margins, color='b')

    # Step 7, get F using the eight point algorithm
    F_estimated = mvg_fundamental.eight_point_fundamental(cam1_p2d, cam2_p2d, normalize = False, make_rank2=False)
    
    # Step8
    F_normalized = F/F[2,2]
    F_estimated_normalized = F_estimated/F_estimated[2, 2]
    difference = np.sum(np.abs(F_normalized - F_estimated_normalized))

    print("Estimated F:\n", F_estimated_normalized)
    print("Sum of absolute differences:", difference)

    # Steps 9, 10, 11 and 12
    rng = np.random.default_rng(20) # seed is 42 because that is the answer to the life the universe and everything
    for noise_limit in [0, 1, 2]:
         # adding noise
        sigma = noise_limit / 1.96 #to fit the 
        points1 = cam1_p2d + rng.normal(loc=0.0, scale=sigma, size=cam1_p2d.shape)
        points2 = cam2_p2d + rng.normal(loc=0.0, scale=sigma, size=cam2_p2d.shape)

        methods = [
            ("Without normalization, without rank constraint", False, False),
            ("Without normalization, with rank-2 constraint", False, True),
        ]

        # Step 13: compare normalization for the ±2-pixel noise case
        if noise_limit == 2:
            methods += [
                ("With normalization, without rank constraint", True, False),
                ("With normalization, with rank-2 constraint", True, True),
            ]

            cond_raw = normalize_condition(
                points1, points2, normalize=False
            )
            cond_norm = normalize_condition(
                points1, points2, normalize=True
            )

            print("\nStep 13 — data matrix condition numbers:")
            print(f"Without normalization: {cond_raw:.3e}")
            print(f"With normalization:    {cond_norm:.3e}")

        for label, normalize, make_rank2 in methods:
            F_current = mvg_fundamental.eight_point_fundamental(
                points1,
                points2,
                normalize=normalize,
                make_rank2=make_rank2,
            )

            difference = np.sum(np.abs(F / F[2, 2] - F_current / F_current[2, 2]))
            print(f"Noise ±{noise_limit}, {label}: difference = {difference}")


            # Create separate figures for this noise level
            fig1 = show_projected_points(points1, image_size,
                                          f"Camera 1, {label}: noise ±{noise_limit} pixels (95%)")
            fig2 = show_projected_points(points2, image_size,
                                          f"Camera 2, {label}: noise ±{noise_limit} pixels (95%)")
            ax1, ax2 = fig1.axes[0], fig2.axes[0] 

            # Step 9, finding the epipolar lines using the estimated matrix
            # l2 = F x1, l1 = F x2, l = [a b c].T, au + bv + c = 0
            # c1 and c1 are in the form y = mx + b, not the line vectors
            _, _, c1, c2 = compute_epipolar_geometry(points1, points2, F_current)

            # Compute epipoles using SVD
            U, S, Vt = np.linalg.svd(F_current)
            ep1 = Vt[-1]    # F @ ep1 = 0
            ep2 = U[:, -1]  # F.T @ ep2 = 0

            # Convert homogeneous coordinates to image coordinates
            ep1 = ep1 / ep1[2]
            ep2 = ep2 / ep2[2]

            # Expand the views to include the image points and epipoles
            for ax, points, ep in [(ax1, points1, ep1), (ax2, points2, ep2)]:
                xmin = min(0, points[0].min(), ep[0]) - 50
                xmax = max(image_size[0], points[0].max(), ep[0]) + 50
                ymin = min(0, points[1].min(), ep[1]) - 50
                ymax = max(image_size[1], points[1].max(), ep[1]) + 50

                ax.set_xlim(xmin, xmax)
                ax.set_ylim(ymax, ymin)  # Image coordinates: y increases downwards
                ax.scatter(ep[0], ep[1], marker='+', color='r', s=150)

            # Draw lines across the expanded views
            margins = (ax1.get_xlim(), ax2.get_xlim())
            show_epipolar_lines(ax1, ax2, c1, c2, margins, color='b')

    # Step 14: repeat the ±2-pixel experiment 100 times
    n_trials = 100
    rng14 = np.random.default_rng(20)
    sigma = 2 / 1.96

    methods14 = [
        ("Without normalization", False),
        ("With normalization", True),
    ]

    # Shape: (trial, image, coordinate)
    epipoles = {
        normalize: np.full((n_trials, 2, 2), np.nan)
        for _, normalize in methods14
    }

    differences = {
        normalize: np.zeros(n_trials)
        for _, normalize in methods14
    }

    true_epipoles = get_epipoles(F)
    F_reference = F / F[2, 2]

    for trial in range(n_trials):
        # Start from clean projections every time.
        points1 = cam1_p2d + rng14.normal(
            0, sigma, size=cam1_p2d.shape
        )
        points2 = cam2_p2d + rng14.normal(
            0, sigma, size=cam2_p2d.shape
        )

        # Both methods receive the same noisy correspondences.
        for label, normalize in methods14:
            F_trial = mvg_fundamental.eight_point_fundamental(
                points1,
                points2,
                normalize=normalize,
                make_rank2=True,
            )

            epipoles[normalize][trial] = get_epipoles(F_trial)

            differences[normalize][trial] = np.sum(
                np.abs(
                    F_reference - F_trial / F_trial[2, 2]
                )
            )

    # One scatter plot for each image.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for image, ax in enumerate(axes):
        for label, normalize in methods14:
            locations = epipoles[normalize][:, image, :]

            ax.scatter(
                locations[:, 0],
                locations[:, 1],
                s=25,
                alpha=0.6,
                label=label,
            )

        ax.scatter(
            true_epipoles[image, 0],
            true_epipoles[image, 1],
            marker="x",
            color="black",
            s=120,
            linewidths=2,
            label="Analytical epipole",
        )

        ax.set_title(f"Image {image + 1}: 100 epipole estimates")
        ax.set_xlabel("u (pixels)")
        ax.set_ylabel("v (pixels)")
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True)
        ax.legend()

    fig.tight_layout()

    # Numerical summary to support your discussion.
    for label, normalize in methods14:
        errors = np.linalg.norm(
            epipoles[normalize] - true_epipoles,
            axis=2,
        )

        print(f"\nStep 14 — {label}")
        print(f"Mean F difference:   {differences[normalize].mean():.6f}")
        print(f"Median F difference: {np.median(differences[normalize]):.6f}")
        print(
            "Median epipole error in pixels, images 1 and 2:",
            np.nanmedian(errors, axis=0),
        )

    plt.show()



# for step 13, adding normalization
def normalize_condition(points1, points2, normalize=False):
    if normalize:
        _, x1 = mvg_fundamental.normalize_points(points1)
        _, x2 = mvg_fundamental.normalize_points(points2)
        points1 = x1[:2]
        points2 = x2[:2]

    u1, v1 = points1
    u2, v2 = points2

    A = np.column_stack([
        u2 * u1, u2 * v1, u2,
        v2 * u1, v2 * v1, v2,
        u1, v1, np.ones_like(u1),
    ])

    return np.linalg.cond(A)

def get_epipoles(F):
    U, _, Vt = np.linalg.svd(F)

    # Image 1: F @ e1 = 0
    # Image 2: F.T @ e2 = 0
    e = np.stack([Vt[-1], U[:, -1]])

    # Convert to pixel coordinates; epipoles at infinity remain NaN
    result = np.full((2, 2), np.nan)
    finite = np.abs(e[:, 2]) > 1e-12
    result[finite] = e[finite, :2] / e[finite, 2, None]

    return result

if __name__ == "__main__":
    main()
