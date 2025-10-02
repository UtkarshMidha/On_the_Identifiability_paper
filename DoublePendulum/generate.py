import argparse
import json
import numpy as np
import os
from scipy.integrate import solve_ivp

def pend(t, y, G, m_ratio):
    # Equations of motion for the double pendulum
    L1, L2 = 1.0, 1.0
    m1, m2 = 1.0, 1.0 / m_ratio if m_ratio != 0 else float('inf')

    theta1, z1, theta2, z2 = y

    c, s = np.cos(theta1 - theta2), np.sin(theta1 - theta2)

    theta1_dot = z1
    z1_dot = (m2 * G * np.sin(theta2) * c - m2 * s * (L1 * z1**2 * c + L2 * z2**2) - (m1 + m2) * G * np.sin(theta1)) / (L1 * (m1 + m2 * s**2))
    theta2_dot = z2
    z2_dot = ((m1 + m2) * (L1 * z1**2 * s - G * np.sin(theta2) + G * np.sin(theta1) * c) + m2 * L2 * z2**2 * s * c) / (L2 * (m1 + m2 * s**2))

    return [theta1_dot, z1_dot, theta2_dot, z2_dot]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', type=str, required=True)
    parser.add_argument('--name', type=str, required=True)
    parser.add_argument('--n-samples', type=int, default=100)
    parser.add_argument('--len-episode', type=int, default=80)
    parser.add_argument('--dt', type=float, default=0.025)
    parser.add_argument('--range-init', type=float, nargs=2, default=[-1.57, 1.57])
    parser.add_argument('--range-G', type=float, nargs=2, default=[5.0, 15.0])
    parser.add_argument('--range-m-ratio', type=float, nargs=2, default=[0.5, 1.5])
    parser.add_argument('--noise-std', type=float, default=1e-2)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # Sample parameters
    Gs = rng.uniform(low=args.range_G[0], high=args.range_G[1], size=args.n_samples)
    m_ratios = rng.uniform(low=args.range_m_ratio[0], high=args.range_m_ratio[1], size=args.n_samples)
    init_angles = rng.uniform(low=args.range_init[0], high=args.range_init[1], size=(args.n_samples, 2))

    # Generate trajectories
    t_eval = np.linspace(0.0, args.dt * (args.len_episode - 1), args.len_episode)
    all_trajectories = []
    for i in range(args.n_samples):
        y0 = [init_angles[i, 0], 0, init_angles[i, 1], 0] # [theta1, omega1, theta2, omega2]
        sol = solve_ivp(pend, [0, t_eval[-1]], y0, args=(Gs[i], m_ratios[i]), t_eval=t_eval, method='RK45')
        # We only need the angles (theta1, theta2)
        trajectory = np.vstack([sol.y[0], sol.y[2]]).T
        all_trajectories.append(trajectory)

    data = np.array(all_trajectories)
    data += rng.normal(loc=0.0, scale=args.noise_std, size=data.shape)

    # Save data and parameters
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, f'args_{args.name}.json'), 'w') as f:
        json.dump(vars(args), f, sort_keys=True, indent=4)

    np.save(os.path.join(args.outdir, f'data_{args.name}.npy'), data)
    np.savetxt(os.path.join(args.outdir, f'true_params_{args.name}.txt'), np.stack([Gs, m_ratios], axis=1), fmt='%.9e', header='G m_ratio')
    print(f"Generated and saved {args.name} data.")