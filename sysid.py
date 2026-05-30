"""Motor-only system identification (pendulum arm removed -- hub + hinge only).

Identifies the joint/motor physical parameters of the equation of motion
    I * theta_ddot = -b*theta_dot - tau_f*sign(theta_dot) + Kt * i_motor
i.e. joint viscous damping b, Coulomb friction tau_f, motor torque constant Kt,
and rotor inertia I. With the pendulum arm removed there is no gravity-restoring
term, so the dynamics are linear in the three ratios [b/I, tau_f/I, Kt/I].

Experiments:
  coast  - spin the motor at a fixed current, then release torque and log the
           coast-down. The current term drops out, so this cleanly identifies
           b/I and tau_f/I from theta_ddot vs (theta_dot, sign(theta_dot)).
  ramp   - linearly ramp current 0 -> i_max while logging. The i_motor term
           contributes Kt/I; the transient also reinforces b/I and tau_f/I.

Fit:
    python sysid.py fit
joint LS on  theta_ddot = -beta*theta_dot - gamma*sign(theta_dot) + delta*i.
With a trusted Kt (from VESC FOC detection -- VESC_KT below, default 0.3588),
derive absolute I = Kt/delta, b = I*beta, tau_f = I*gamma, and print MuJoCo
XML suggestions for the hub body and joint.

Edit the VESC config block below if your setup differs from main.py.
"""
import argparse
import asyncio
import csv
import math
import os
import time

import numpy as np


# ---- VESC config (mirror main.py) --------------------------------------------
VESC_PORT       = "COM4"
VESC_POLE_PAIRS = 15
VESC_KT         = 0.3588        # used as the absolute reference in the fit
VESC_DIRECTION  = 1.0

COAST_CSV = "sysid_coast.csv"
RAMP_CSV  = "sysid_ramp.csv"

CSV_HEADER = ("t", "pos_rev", "vel_rev_s", "torque_cmd_nm", "current_motor_a")


# ---- hardware loop -----------------------------------------------------------

async def _make_motor():
    from set_vesc import VescMotor, initialize_vesc
    motor = VescMotor(port=VESC_PORT, pole_pairs=VESC_POLE_PAIRS,
                      kt=VESC_KT, direction=VESC_DIRECTION)
    print("initializing motor (brake + rezero)...")
    await initialize_vesc(motor)
    return motor


async def _log_loop(motor, duration, dt, csv_path, torque_fn,
                    max_velocity=30.0, max_temp=80.0):
    """Run for `duration` seconds, applying torque_fn(t) every dt seconds, and
    log telemetry to CSV. Without an arm the motor can spin freely; raise
    max_velocity further if needed for your test.
    """
    rows = [CSV_HEADER]
    t_start = time.perf_counter()
    next_iter = t_start
    stopped_reason = None
    try:
        while True:
            now = time.perf_counter()
            t = now - t_start
            if t >= duration:
                break
            await motor.update()
            temp = motor.get_temp()
            vel = motor.get_vel()
            if temp > max_temp:
                stopped_reason = f"FET temp {temp:+.1f} C > {max_temp}"
                break
            if abs(vel) > max_velocity:
                stopped_reason = f"|vel| {abs(vel):.2f} rev/s > {max_velocity}"
                break
            torque_cmd = float(torque_fn(t))
            motor.set_torque(torque_cmd)
            rows.append((t,
                         motor.get_pos(),
                         vel,
                         torque_cmd,
                         float(motor.last_state["current_motor"])))
            next_iter += dt
            sleep_for = next_iter - time.perf_counter()
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
    finally:
        await motor.stop()
    if stopped_reason:
        print(f"safety stop: {stopped_reason}")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"logged {len(rows)-1} samples to {csv_path}")


# ---- experiments -------------------------------------------------------------

async def exp_coast(args):
    motor = await _make_motor()
    spin_tau = args.spin_current * VESC_KT
    total = args.spinup + args.coast
    print(f"spin {args.spin_current} A ({spin_tau:.3f} Nm) for {args.spinup} s, "
          f"then coast {args.coast} s.")
    print(">> Motor will spin freely. Press ENTER to start.")
    input()

    def torque_at(t):
        return spin_tau if t < args.spinup else 0.0

    await _log_loop(motor, total, args.dt, COAST_CSV,
                    torque_fn=torque_at, max_velocity=args.max_velocity)


async def exp_ramp(args):
    motor = await _make_motor()
    tau_max = args.i_max * VESC_KT
    print(f"ramping current 0 -> {args.i_max} A (tau 0 -> {tau_max:.3f} Nm) "
          f"over {args.duration:.1f} s")
    print(">> Motor will spin up. Press ENTER to start.")
    input()

    def torque_at(t):
        return tau_max * (t / args.duration)

    await _log_loop(motor, args.duration, args.dt, RAMP_CSV,
                    torque_fn=torque_at, max_velocity=args.max_velocity)


# ---- fitting -----------------------------------------------------------------

def _load(path):
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        return np.array([list(map(float, r)) for r in reader])


def _smooth(y, win=11):
    if win < 3 or len(y) < win:
        return y
    k = np.ones(win) / win
    return np.convolve(y, k, mode="same")


def fit_all(args=None):
    paths = [p for p in (COAST_CSV, RAMP_CSV) if os.path.exists(p)]
    if not paths:
        print("no CSVs found. Run `python sysid.py coast|ramp` first.")
        return
    print("loaded:", paths)

    # Joint LS on motor-only dynamics:
    #   theta_ddot = -beta*theta_dot - gamma*sign(theta_dot) + delta*i_motor
    rows_X, rows_y = [], []
    for path in paths:
        data = _load(path)
        if data.shape[0] < 30:
            continue
        t_, pos_, vel_, tau_, im_ = data.T
        thetad_ = vel_ * 2.0 * np.pi
        thetadd_ = np.gradient(_smooth(thetad_, 11), t_)
        s = slice(5, -5)   # drop unreliable edges of np.gradient
        rows_X.append(np.column_stack([
            -thetad_[s],
            -np.sign(thetad_[s]),
            im_[s],
        ]))
        rows_y.append(thetadd_[s])

    X = np.vstack(rows_X)
    y = np.concatenate(rows_y)
    coefs, *_ = np.linalg.lstsq(X, y, rcond=None)
    beta, gamma, delta = map(float, coefs)
    print("\n=== Joint LS (ratios over inertia) ===")
    tc = 1.0 / beta if beta > 0 else float("inf")
    print(f"  b   / I    = {beta:.4f}    (viscous; first-order time const I/b = {tc:.3f} s)")
    print(f"  tau_f / I  = {gamma:.4f}   (Coulomb deceleration, rad/s^2)")
    print(f"  Kt  / I    = {delta:.4f}   (motor accel per A, rad/s^2/A)")

    # Derive absolute values using Kt as the reference.
    Kt = VESC_KT
    if delta <= 0:
        print("\nKt/I came out non-positive; check sign of current vs motion. "
              "Aborting absolute derivation.")
        return
    I_est  = Kt / delta
    b_est  = I_est * beta
    tf_est = I_est * gamma
    print(f"\n=== Absolute physical parameters (assuming Kt = {Kt:.4f}) ===")
    print(f"  I        = {I_est:.5f} kg*m^2     (rotor inertia about hinge)")
    print(f"  b        = {b_est:.5f} N*m*s/rad  (joint viscous damping)")
    print(f"  tau_f    = {tf_est:.5f} N*m       (Coulomb friction)")
    print(f"  (If you refine Kt to Kt', scale I, b, tau_f all by Kt'/Kt.)")

    print("\n=== MuJoCo XML suggestions (pendulum_big.xml) ===")
    print(f'  <joint ... damping="{b_est:.5f}" frictionloss="{tf_est:.5f}"/>')
    print(f"  hub inertia (Iyy in <inertial diaginertia=...>): {I_est:.5f}")


# ---- main --------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("coast", help="spin up then release; coast-down log")
    s1.add_argument("--dt", type=float, default=0.01)
    s1.add_argument("--spin-current", type=float, default=3.0, help="A")
    s1.add_argument("--spinup", type=float, default=3.0, help="s")
    s1.add_argument("--coast", type=float, default=20.0, help="s")
    s1.add_argument("--max-velocity", type=float, default=30.0,
                    help="rev/s safety ceiling (raise if no-load speed exceeds it)")

    s2 = sub.add_parser("ramp", help="linear current ramp 0 -> i_max")
    s2.add_argument("--duration", type=float, default=30.0)
    s2.add_argument("--dt", type=float, default=0.01)
    s2.add_argument("--i-max", type=float, default=3.0, help="peak current (A)")
    s2.add_argument("--max-velocity", type=float, default=30.0,
                    help="rev/s safety ceiling")

    sub.add_parser("fit", help="solve params from logged CSVs")

    args = ap.parse_args()
    if args.cmd == "coast":
        asyncio.run(exp_coast(args))
    elif args.cmd == "ramp":
        asyncio.run(exp_ramp(args))
    elif args.cmd == "fit":
        fit_all(args)


if __name__ == "__main__":
    main()
