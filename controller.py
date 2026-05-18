class PIDController:
    """Position PID with derivative-on-measurement and integral clamp."""

    def __init__(self, target, kp, kd, ki, dt, integral_limit):
        self.target = target
        self.kp = kp
        self.kd = kd
        self.ki = ki
        self.dt = dt
        self.integral_limit = integral_limit
        self.integral = 0.0

    def compute(self, pos, vel):
        err = self.target - pos
        self.integral += err * self.dt
        if self.integral > self.integral_limit:
            self.integral = self.integral_limit
        elif self.integral < -self.integral_limit:
            self.integral = -self.integral_limit
        return self.kp * err + self.ki * self.integral - self.kd * vel
