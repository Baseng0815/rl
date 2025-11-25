#[derive(Debug, Hash, Eq, PartialEq, Copy, Clone)]
struct CartPoleState {
    // discretized state
    pub cart_position: i32,
    pub cart_velocity: i32,
    pub pole_angle: i32,
    pub pole_velocity: i32,
}

impl CartPoleState {
    fn from_observation(obs: &[f32]) -> Self {
        Self {
            cart_position: (obs[0] / 0.2) as i32,
            cart_velocity: (obs[1] / 0.1) as i32,
            pole_angle: (obs[2] / 0.02) as i32,
            pole_velocity: (obs[3] / 0.1) as i32,
        }
    }
}

