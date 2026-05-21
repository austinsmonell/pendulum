import moteus


class MoteusMotor:
    """Thin wrapper around moteus.Controller that caches the latest state."""

    def __init__(self, controller=None):
        self.controller = controller or moteus.Controller()
        self.last_state = None

    async def update(self):
        """Query the controller and cache the returned state."""
        self.last_state = await self.controller.query()
        return self.last_state

    def get_pos(self):
        return -self.last_state.values[moteus.Register.POSITION]

    def get_vel(self):
        return -self.last_state.values[moteus.Register.VELOCITY]
    
    def get_trq(self):
        return -self.last_state.values[moteus.Register.TORQUE]
    
    def get_temp(self):
        return self.last_state.values[moteus.Register.TEMPERATURE]

    async def stop(self):
        await self.controller.set_stop()

    async def rezero(self):
        await self.controller.set_output_exact(position=0.0)
