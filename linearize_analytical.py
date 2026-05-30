import numpy as np
from sympy import (
    symbols, Function, sin, cos, sqrt, diff, Eq, Rational, Matrix,
    simplify, trigsimp, linear_eq_to_matrix,
)
from sympy.abc import t


def linearize_analytical(lin_state, constants):
    """Linearized A, B matrices for a simple pendulum at a given state.

    lin_state: (q1, q1d, tau1) — linearization point (rad, rad/s, Nm).
    constants: (g, l1, m1) — gravity, length, mass (SI units).
    Returns (A, B) as float numpy arrays of shape (2, 2) and (2, 1).
    """
    l1, m1, g, tau1 = symbols("l1 m1 g tau1")
    theta1 = Function('theta1')(t)
    theta1_dot = diff(theta1, t)
    theta1_ddot = diff(theta1_dot, t)

    x1 = sin(theta1) * l1
    y1 = -cos(theta1) * l1

    x1_dot = diff(x1, t)
    y1_dot = diff(y1, t)

    v1 = sqrt(x1_dot ** 2 + y1_dot ** 2)
    T = Rational(1, 2) * m1 * v1 ** 2
    V = -m1 * g * y1
    L = T - V
    Q_theta1 = tau1
    L_theta1_eq = Eq(diff(diff(L, theta1_dot), t) - diff(L, theta1), Q_theta1)

    eqs = [L_theta1_eq.lhs - L_theta1_eq.rhs]
    x_dot = [theta1_ddot]
    M, rhs = linear_eq_to_matrix(eqs, x_dot)

    M = M.applyfunc(trigsimp)
    rhs = rhs.applyfunc(trigsimp)

    theta1_ddot_expr = simplify((M.inv() * rhs)[0])

    q1, q1d = symbols('q1 q1d')
    sub = {theta1: q1, theta1_dot: q1d}

    f = Matrix([q1d, theta1_ddot_expr.subs(sub)])

    x_vec = Matrix([q1, q1d])
    u_vec = Matrix([tau1])

    A_sym = f.jacobian(x_vec)
    B_sym = f.jacobian(u_vec)

    q1_v, q1d_v, tau1_v = lin_state
    g_v, l1_v, m1_v = constants
    eq_point = {q1: q1_v, q1d: q1d_v, tau1: tau1_v,
                g: g_v, l1: l1_v, m1: m1_v}

    A = np.array(A_sym.subs(eq_point).tolist(), dtype=float)
    B = np.array(B_sym.subs(eq_point).tolist(), dtype=float)
    return A, B


if __name__ == "__main__":
    A, B = linearize_analytical(lin_state=(0.0, 0.0, 0.0),
                       constants=(-9.81, 0.44, 0.155))
    print("A =")
    print(A)
    print("B =")
    print(B)
