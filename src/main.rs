use std::{collections::VecDeque, f32::consts::PI, f64::consts::TAU};

use bevy::{prelude::*, window::WindowResolution};
use burn::{
    module::Param,
    nn::{Linear, LinearConfig, Relu, Tanh},
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
    rl::{Environment, StepResult},
};
use rand::{RngExt, rngs::ThreadRng};

const STATE_SIZE: usize = 11;
const ACTIONS: usize = 2;
const MAX_STEPS: usize = 500;
const SOFT_UPDATE_TAU: f32 = 0.01;
const EVAL_EPISODES: usize = 10;
const X_LIMIT: f32 = 500.0;
const Y_LIMIT: f32 = 400.0;
const VELOCITY_SCALE: f32 = 5.0;
const POLICY_DELAY: usize = 2;

const HIT_RADIUS: f32 = 30.0;

const DIAGONAL_DISTANCE: f32 = 640.3124237; //(square(X_LIMIT) + square(Y_LIMIT)).sqrt();

const DISPLAY_SCALE: f32 = 2.0;

const SHIP_Z: f32 = 5.0;
const VERITY_Z: f32 = 1.0;

// Shared sim =============================================

#[derive(Clone, Copy, Debug)]
struct WorldState {
    pos: Vec2,
    velocity: Vec2,
    angle: f32,
    verity: Vec2,
    thrust: f32,
    steps: usize,
}

impl WorldState {
    fn start(start_pos: (f32, f32), initial_target: (f32, f32), angle: f32) -> Self {
        Self {
            pos: start_pos.into(),
            velocity: (0.0, 0.0).into(),
            angle,
            verity: initial_target.into(),
            thrust: 0.0,
            steps: 0,
        }
    }

    fn is_terminal(&self) -> bool {
        self.pos.x < 0.0
            || self.pos.x > X_LIMIT
            || self.pos.y < 0.0
            || self.pos.y > Y_LIMIT
            || self.pos.distance(self.verity) < HIT_RADIUS
    }
}

#[derive(Resource)]
struct SimulationState(WorldState);

#[derive(Resource)]
struct PendingAction([f32; ACTIONS]);

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
enum SimSet {
    Decide,
    Physics,
    Judge,
}

fn advance(mut state: ResMut<SimulationState>, action: Res<PendingAction>) {
    const GRAVITY: f32 = 0.00;
    const THRUST_MAGNITUDE: f32 = 0.1;
    const TURN_RATE: f32 = (TAU * (1.0 / 80.0)) as f32;
    const VERITY_SPEED: f32 = 1.5;

    // let mut rng = rand::rng();

    let cos = state.0.angle.cos();
    let sin = state.0.angle.sin();

    let thrust = ((action.0[0] + 1.0) / 2.0).clamp(0.0, 1.0);
    let turn = action.0[1].clamp(-1.0, 1.0);

    state.0.velocity.x += -sin * thrust * THRUST_MAGNITUDE;
    state.0.velocity.y += cos * thrust * THRUST_MAGNITUDE - GRAVITY;
    state.0.velocity = (0.99 * Vec2::from(state.0.velocity)).into();

    state.0.angle += TURN_RATE * turn;
    state.0.pos = state.0.pos + state.0.velocity;

    state.0.verity =
        state.0.verity + VERITY_SPEED * (state.0.pos - state.0.verity).normalize_or_zero();

    state.0.thrust = thrust;
    state.0.steps += 1;
}

struct RLPlugin;

impl Plugin for RLPlugin {
    fn build(&self, app: &mut App) {
        let mut rng = rand::rng();
        app.insert_resource(SimulationState(random_start(&mut rng)))
            .insert_resource(PendingAction([0.0; 2]))
            .configure_sets(
                FixedUpdate,
                (SimSet::Decide, SimSet::Physics, SimSet::Judge).chain(),
            )
            .add_systems(FixedUpdate, advance.in_set(SimSet::Physics));
    }
}

// Training env =============================================

struct WorldEnv {
    app: App,
    rand: ThreadRng,
}

impl WorldEnv {
    fn new() -> Self {
        let mut app = App::new();
        app.add_plugins(RLPlugin);
        Self {
            app,
            rand: rand::rng(),
        }
    }

    fn observation(state: WorldState) -> [f32; STATE_SIZE] {
        [
            (state.pos.x * 2.0 / X_LIMIT) - 1.0,
            (state.pos.y * 2.0 / Y_LIMIT) - 1.0,
            state.velocity.x / VELOCITY_SCALE,
            state.velocity.y / VELOCITY_SCALE,
            state.angle.cos(),
            state.angle.sin(),
            (state.verity.x * 2.0 / X_LIMIT) - 1.0,
            (state.verity.y * 2.0 / Y_LIMIT) - 1.0,
            (state.verity.x - state.pos.x) / X_LIMIT,
            (state.verity.y - state.pos.y) / Y_LIMIT,
            state.verity.distance(state.pos) / DIAGONAL_DISTANCE,
        ]
    }
}

impl Environment for WorldEnv {
    type State = [f32; STATE_SIZE];
    type Action = [f32; ACTIONS];

    const MAX_STEPS: usize = MAX_STEPS;

    fn state(&self) -> Self::State {
        Self::observation(self.app.world().resource::<SimulationState>().0)
    }

    fn step(&mut self, action: Self::Action) -> StepResult<Self::State> {
        self.app.world_mut().resource_mut::<PendingAction>().0 = action;

        let _ = self.app.world_mut().run_schedule(FixedUpdate);
        let raw = self.app.world().resource::<SimulationState>().0;
        let done = raw.is_terminal();
        let to_verity = raw.verity - raw.pos;
        let heading = raw.angle + PI / 2.0;
        let err = (to_verity.to_angle() - heading + PI).rem_euclid(2.0 * PI) - PI;
        let _angle_penalty = err.abs() / PI;
        let closing_speed =
            Vec2::from(raw.velocity).dot(to_verity.normalize_or_zero()) / VELOCITY_SCALE;

        let reward = if done {
            -50.0
        } else {
            1.0 + 0.1 * (raw.pos.distance(raw.verity) / DIAGONAL_DISTANCE).min(1.0)
                - 0.05 * closing_speed.clamp(-1.0, 1.0)
        } as f64;

        StepResult {
            next_state: Self::observation(raw),
            reward: reward,
            done,
            truncated: raw.steps >= MAX_STEPS,
        }
    }

    fn reset(&mut self) {
        self.app.world_mut().resource_mut::<SimulationState>().0 = random_start(&mut self.rand)
    }
}

fn random_start(rng: &mut ThreadRng) -> WorldState {
    WorldState::start(
        (
            rng.random_range(0.0..X_LIMIT),
            rng.random_range(0.0..Y_LIMIT),
        ),
        (
            rng.random_range(0.0..X_LIMIT),
            rng.random_range(0.0..Y_LIMIT),
        ),
        0.0,
    )
}

// model and soft updating ======================================

fn soft_update_param<const D: usize>(
    target: Param<Tensor<D>>,
    online: &Param<Tensor<D>>,
    tau: f32,
) -> Param<Tensor<D>> {
    // θ_target ← τ·θ_online + (1 − τ)·θ_target
    let blended = target.val().detach() * (1.0 - tau) + online.val().detach() * tau;
    Param::initialized(target.id, blended)
}

fn soft_update_linear(target: Linear, online: &Linear, tau: f32) -> Linear {
    let weight = soft_update_param(target.weight, &online.weight, tau);
    let bias = match (target.bias, &online.bias) {
        (Some(t), Some(o)) => Some(soft_update_param(t, o, tau)),
        (t, _) => t,
    };
    Linear { weight, bias }
}

#[derive(Module, Debug)]
struct Actor {
    hidden1: Linear,
    activation1: Relu,
    hidden2: Linear,
    activation2: Relu,
    output: Linear,
    output_tanh_transform: Tanh,
}

impl Actor {
    fn new(device: &Device) -> Self {
        Self {
            hidden1: LinearConfig::new(STATE_SIZE, 128).init(device),
            activation1: Relu::new(),
            hidden2: LinearConfig::new(128, 256).init(device),
            activation2: Relu::new(),
            output: LinearConfig::new(256, ACTIONS).init(device),
            output_tanh_transform: Tanh::new(),
        }
    }

    fn forward(&self, state: Tensor<2>) -> Tensor<2> {
        self.output_tanh_transform.forward(
            self.output.forward(
                self.activation2.forward(
                    self.hidden2
                        .forward(self.activation1.forward(self.hidden1.forward(state))),
                ),
            ),
        )
    }

    fn soft_update(self, online: &Actor, tau: f32) -> Self {
        Self {
            hidden1: soft_update_linear(self.hidden1, &online.hidden1, tau),
            activation1: self.activation1,
            hidden2: soft_update_linear(self.hidden2, &online.hidden2, tau),
            activation2: self.activation2,
            output: soft_update_linear(self.output, &online.output, tau),
            output_tanh_transform: self.output_tanh_transform,
        }
    }
}

#[derive(Module, Debug)]
struct Critic {
    hidden1: Linear,
    activation1: Relu,
    hidden2: Linear,
    activation2: Relu,
    output: Linear,
}

impl Critic {
    fn new(device: &Device) -> Self {
        Self {
            hidden1: LinearConfig::new(STATE_SIZE + ACTIONS, 128).init(device),
            activation1: Relu::new(),
            hidden2: LinearConfig::new(128, 256).init(device),
            activation2: Relu::new(),
            output: LinearConfig::new(256, 1).init(device),
        }
    }

    fn forward(&self, state: Tensor<2>) -> Tensor<2> {
        self.output.forward(
            self.activation2.forward(
                self.hidden2
                    .forward(self.activation1.forward(self.hidden1.forward(state))),
            ),
        )
    }

    fn soft_update(self, online: &Critic, tau: f32) -> Self {
        Self {
            hidden1: soft_update_linear(self.hidden1, &online.hidden1, tau),
            activation1: self.activation1,
            hidden2: soft_update_linear(self.hidden2, &online.hidden2, tau),
            activation2: self.activation2,
            output: soft_update_linear(self.output, &online.output, tau),
        }
    }
}

#[derive(Clone, Copy)]
struct Experience {
    state: [f32; STATE_SIZE],
    action: [f32; ACTIONS],
    reward: f32,
    next_state: [f32; STATE_SIZE],
    done: bool,
}

fn tensor_states(states: &[[f32; STATE_SIZE]], device: &Device) -> Tensor<2> {
    let flat: Vec<f32> = states
        .iter()
        .flat_map(|state| state.iter().copied())
        .collect();
    Tensor::from_data(TensorData::new(flat, [states.len(), STATE_SIZE]), device)
}

// training and eval ========================================

fn train_episode(
    actor: &mut Actor,
    target_actor: &mut Actor,
    critic: &mut Critic,
    target_critic: &mut Critic,
    actor_opt: &mut ModuleOptimizer,
    critic_opt: &mut ModuleOptimizer,
    env: &mut WorldEnv,
    replay: &mut VecDeque<Experience>,
    rng: &mut ThreadRng,
    epsilon: f32,
    updates: &mut usize,
    device: &Device,
) -> usize {
    env.reset();
    let mut state = env.state();
    let mut steps = 0;
    let mut actor_validate = actor.valid();

    loop {
        let action: (f32, f32) = {
            let next_a = actor_validate
                .forward(tensor_states(&[state], device))
                .detach();
            let values = next_a.into_data().try_to_vec::<f32>().unwrap();
            (
                (values[0] + epsilon * gaussian_sample(rng)).clamp(-1.0, 1.0),
                (values[1] + epsilon * gaussian_sample(rng)).clamp(-1.0, 1.0),
            )
        };

        let result = env.step(action.into());
        replay.push_back(Experience {
            state,
            action: action.into(),
            reward: result.reward as f32,
            next_state: result.next_state,
            done: result.done,
        });
        if replay.len() > 5_000_000 {
            if steps % 1000 == 0 {
                println!("replay queue is full");
            }
            replay.pop_front();
        }
        state = result.next_state;
        steps += 1;

        if replay.len() >= 512 && steps % 2 == 0 {
            let batch: Vec<Experience> = (0..32)
                .map(|_| replay[rng.random_range(0..replay.len())])
                .collect();
            let batch_len = batch.len();
            let states: Vec<[f32; STATE_SIZE]> = batch.iter().map(|item| item.state).collect();
            let next_states: Vec<[f32; STATE_SIZE]> =
                batch.iter().map(|item| item.next_state).collect();
            let actions: Vec<[f32; ACTIONS]> =
                batch.iter().flat_map(|item| [item.action]).collect();
            let rewards: Vec<[f32; 1]> = batch.iter().map(|item| [item.reward]).collect();
            let not_done: Vec<[f32; 1]> = batch
                .iter()
                .map(|item| [if item.done { 0.0 } else { 1.0 }])
                .collect();

            let next_states_t = tensor_states(&next_states, device);
            let next_a = target_actor.forward(next_states_t.clone()).detach();

            let next_q = target_critic
                .forward(Tensor::cat(vec![next_states_t, next_a], 1))
                .detach();

            let targets = Tensor::from_data(
                TensorData::new(rewards.into_iter().flatten().collect(), [batch_len, 1]),
                device,
            ) + Tensor::from_data(
                TensorData::new(not_done.into_iter().flatten().collect(), [batch_len, 1]),
                device,
            ) * next_q
                * 0.99;

            let actions_t: Tensor<2> = Tensor::<1>::from_data(actions.as_flattened(), device)
                .reshape([batch_len, ACTIONS]);
            let states_t: Tensor<2> = Tensor::<1>::from_data(states.as_flattened(), device)
                .reshape([batch_len, STATE_SIZE]);

            let q = critic.forward(Tensor::cat(vec![states_t.clone(), actions_t], 1));
            let critic_loss = (q - targets).powf_scalar(2.0).mean(); // waow mse

            let critic_grads = GradientsParams::from_grads(critic_loss.backward(), critic);
            *critic = critic_opt.step(1e-3, critic.clone(), critic_grads);

            *updates += 1;

            if *updates % POLICY_DELAY == 0 {
                let a = actor.forward(states_t.clone());
                let actor_loss = -critic.forward(Tensor::cat(vec![states_t, a], 1)).mean();

                let actor_grads = GradientsParams::from_grads(actor_loss.backward(), actor);
                *actor = actor_opt.step(1e-4, actor.clone(), actor_grads);

                *target_actor = target_actor.clone().soft_update(actor, SOFT_UPDATE_TAU);
                *target_critic = target_critic.clone().soft_update(critic, SOFT_UPDATE_TAU);

                actor_validate = actor.valid();
            }
        }

        if result.done || result.truncated {
            break;
        }
    }
    steps
}

fn evaluate_episode(actor: &Actor, env: &mut WorldEnv, device: &Device) -> f32 {
    env.reset();
    let mut state = env.state();
    let mut total = 0.0;
    let actor = actor.valid();

    loop {
        let action: (f32, f32) = {
            let values = actor
                .forward(tensor_states(&[state], device))
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            ((values[0]).clamp(-1.0, 1.0), (values[1]).clamp(-1.0, 1.0))
        };

        let result = env.step(action.into());
        total += result.reward as f32;

        state = result.next_state;

        if result.done || result.truncated {
            break;
        }
    }

    total
}

// play mode ==============================================

// const SCALE: f32 = 1.0; // pixels per unit
#[derive(Component, Clone, Default)]
struct Ship;

#[derive(Component, Clone, Default)]
struct Thrust;

#[derive(Component, Clone, Default)]
struct _Asteroid;

#[derive(Component, Clone, Default)]
struct Verity;

struct Policy {
    model: Actor,
    device: Device,
}

fn choose_action(
    policy: NonSend<Policy>,
    state: Res<SimulationState>,
    keyboard_input: Res<ButtonInput<KeyCode>>,
    player_control: Res<PlayerControl>,
    mut commands: Commands,
    mut pending: ResMut<PendingAction>,
) {
    if keyboard_input.pressed(KeyCode::KeyQ) {
        commands.write_message(AppExit::Success);
    }

    if player_control.0 {
        pending.0 = [
            if keyboard_input.pressed(KeyCode::ArrowUp) {
                1.0
            } else {
                -1.0
            },
            if keyboard_input.pressed(KeyCode::ArrowRight) {
                -1.0
            } else if keyboard_input.pressed(KeyCode::ArrowLeft) {
                1.0
            } else {
                0.0
            },
        ];
    } else {
        let obs = WorldEnv::observation(state.0);
        let q = policy.model.forward(tensor_states(&[obs], &policy.device));
        let values = q.into_data().try_to_vec::<f32>().unwrap();
        pending.0 = [values[0], values[1]];
    }
}

fn reset_if_finished(mut state: ResMut<SimulationState>) {
    if state.0.is_terminal() || state.0.steps >= MAX_STEPS {
        println!("episode lasted {} steps", state.0.steps);
        let mut rng = rand::rng();
        state.0 = random_start(&mut rng);
    }
}

#[derive(Resource)]
struct Sprites {
    pub ship_sprite: Handle<Image>,
    pub verity: Handle<Image>,
    pub thrust: Handle<Mesh>,
}

fn load_sprites(
    asset_server: Res<AssetServer>,
    mut sprites: ResMut<Sprites>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    sprites.verity = asset_server.load("verity.png");
    sprites.ship_sprite = asset_server.load("ship.png");
    sprites.thrust = meshes.add(Triangle2d::new(
        (-10.0, 0.0).into(),
        (10.0, 0.0).into(),
        (0.0, -450.0).into(),
    ));
}

fn setup_scene(
    mut commands: Commands,
    sprites: Res<Sprites>,
    mut _meshes: ResMut<Assets<Mesh>>,
    mut _materials: ResMut<Assets<ColorMaterial>>,
) {
    commands.spawn((
        Camera2d,
        Projection::Orthographic(OrthographicProjection {
            scale: 1.0 / DISPLAY_SCALE,
            ..OrthographicProjection::default_2d()
        }),
    ));

    commands.spawn_scene(bsn! {
        Ship
        Sprite {
            image: { sprites.ship_sprite.clone() }
        }
        Transform::from_xyz(0.0, 0.0, SHIP_Z).with_scale(Vec3::from([0.1, 0.1, 1.0]))
        Children [
            Thrust
            Mesh2d( {
                sprites.thrust.clone()
            })
            Transform::from_xyz(0.0, 0.0, SHIP_Z - 1.0)
            MeshMaterial2d<ColorMaterial>(asset_value(Color::srgb(1.0, 0.2, 0.0)))
        ]
    });

    commands.spawn_scene(bsn! {
        Sprite {
            image: { sprites.verity.clone() },
            custom_size: { Some(Vec2::new(30.0, 30.0)) }
        }
        // Mesh2d(asset_value(Circle::new(30.0 * DISPLAY_SCALE)))
        // MeshMaterial2d<ColorMaterial>(
        //     asset_value(Color::srgb(1.0, 1.0, 0.0))
        // )
        Transform::from_xyz(0.0, 0.0, VERITY_Z)
        Verity
    });
}

fn sync_visuals(
    state: Res<SimulationState>,
    mut ship: Single<&mut Transform, (With<Ship>, Without<Verity>, Without<Thrust>)>,
    mut thrust: Single<&mut Transform, (With<Thrust>, Without<Ship>, Without<Verity>)>,
    mut verity: Single<&mut Transform, (With<Verity>, Without<Ship>, Without<Thrust>)>,
) {
    let (ox, oy) = (X_LIMIT / 2.0, Y_LIMIT / 2.0);
    ship.translation.x = state.0.pos.x - ox;
    ship.translation.y = state.0.pos.y - oy;
    ship.rotation = Quat::from_rotation_z(state.0.angle);

    thrust.scale.y = state.0.thrust;

    verity.translation.x = state.0.verity.x - ox;
    verity.translation.y = state.0.verity.y - oy;
}

#[derive(Resource)]
struct PlayerControl(bool);

fn run_play(model: Actor, device: Device, player_control: bool) {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "scientists reveal the hi".into(),
                mode: bevy::window::WindowMode::Windowed,
                resolution: WindowResolution::new(
                    (X_LIMIT * DISPLAY_SCALE) as u32,
                    (Y_LIMIT * DISPLAY_SCALE) as u32,
                ),
                ..default()
            }),
            ..default()
        }))
        .insert_resource(Time::<Fixed>::from_hz(60.0))
        .insert_resource(PlayerControl(player_control))
        .insert_resource(Sprites {
            ship_sprite: Handle::default(),
            verity: Handle::default(),
            thrust: Handle::default(),
        })
        .add_plugins(RLPlugin)
        .insert_non_send(Policy {
            model: model.valid(),
            device,
        })
        .add_systems(Startup, (load_sprites, setup_scene).chain())
        .add_systems(FixedUpdate, choose_action.in_set(SimSet::Decide))
        .add_systems(FixedUpdate, reset_if_finished.in_set(SimSet::Judge))
        .add_systems(Update, sync_visuals)
        .run();
}

// hello ⊂(◉‿◉)つ

fn gaussian_sample(rng: &mut ThreadRng) -> f32 {
    let u1: f32 = rng.random_range(f32::EPSILON..1.0);
    let u2: f32 = rng.random_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

fn main() {
    let device = Device::wgpu(Default::default()).autodiff();

    let args: Vec<String> = std::env::args().skip(1).collect();
    // let blargs = Args::parse();
    let play = args.iter().any(|a| a == "--play");
    let control = args.iter().any(|a| a == "--control") && play;
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();

    if play {
        let path = positional
            .first()
            .map(|s| s.to_string())
            .unwrap_or_else(|| "./best_actor.bpk".to_string());
        let actor = Actor::new(&device)
            .try_load_file(path.clone())
            .ok()
            .unwrap_or_else(|| panic!("failed to load model from {path}"));
        run_play(actor, device, control);
        return;
    }

    let mut actor = Actor::new(&device);
    let mut critic = Critic::new(&device);
    let mut actor_opt: ModuleOptimizer = AdamWConfig::new().with_weight_decay(1e-4).init();
    let mut critic_opt: ModuleOptimizer = AdamWConfig::new().with_weight_decay(1e-4).init();
    let mut env = WorldEnv::new();
    let mut replay = VecDeque::new();
    let mut rng = rand::rng();
    let episodes = positional
        .first()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(200);

    let mut start_epsilon = 0.4;
    let mut actor_file_exists: bool = false;
    if let Some(path) = positional.get(1) {
        match actor.clone().try_load_file(path.to_string()) {
            Ok(loaded) => {
                actor = loaded;
                actor_file_exists = true;
                start_epsilon = 0.1;
            }
            Err(_) => eprintln!("actor: could not load {path}, starting from scratch"),
        }
    }
    let mut target_actor = actor.clone();

    if let Some(path) = positional.get(2) {
        match critic.clone().try_load_file(path.to_string()) {
            Ok(loaded) => {
                critic = loaded;
                start_epsilon = 0.1;
            }
            Err(_) => {
                eprintln!("critic: could not load {path}, starting from scratch");
                std::process::exit(69);
            }
        }
    } else if actor_file_exists {
        eprintln!("actor file but no critic file, exiting to avoid ruining actor");
        std::process::exit(69);
    }
    let mut target_critic = critic.clone();

    let mut recent: VecDeque<usize> = VecDeque::new();
    let mut best_reward = f32::MIN;

    let mut updates: usize = 0;

    for episode in 0..episodes {
        let epsilon =
            0.10 + (start_epsilon - 0.10) * (1.0 - episode as f32 / episodes.max(1) as f32);

        let greedy = episode % 64 == 63;
        let steps = if greedy {
            0
        } else {
            train_episode(
                &mut actor,
                &mut target_actor,
                &mut critic,
                &mut target_critic,
                &mut actor_opt,
                &mut critic_opt,
                &mut env,
                &mut replay,
                &mut rng,
                epsilon,
                &mut updates,
                &device,
            )
        };

        if greedy {
            let mut total = 0.0;
            for _ in 0..EVAL_EPISODES {
                total += evaluate_episode(&actor, &mut env, &device);
            }

            let reward = total / EVAL_EPISODES as f32;

            if reward > best_reward {
                best_reward = reward;
                actor
                    .clone()
                    .save_file("./best_actor.bpk")
                    .expect("failed to save best model");
                critic
                    .clone()
                    .save_file("./best_critic.bpk")
                    .expect("failed to save best model");
                println!("episode {episode:3} | GREEDY EVAL avg {reward:.3} | new best, saved");
            } else {
                actor
                    .clone()
                    .save_file("./recent_actor.bpk")
                    .expect("failed to save recent model");
                critic
                    .clone()
                    .save_file("./recent_critic.bpk")
                    .expect("failed to save recent model");
                println!(
                    "episode {episode:3} | GREEDY EVAL avg {reward:.3} (best {best_reward:.3})"
                );
            }
        } else {
            recent.push_back(steps);
            if recent.len() > 10 {
                recent.pop_front();
            }
        }

        if episode % 10 == 0 {
            let avg_steps = recent.iter().sum::<usize>() as f32 / recent.len().max(1) as f32;
            let mean_thrust = replay
                .iter()
                .rev()
                .take(MAX_STEPS * 5)
                .map(|a| a.action[0])
                .map(f32::abs)
                .sum::<f32>()
                / (MAX_STEPS * 5) as f32;
            let mean_turn = replay
                .iter()
                .rev()
                .take(MAX_STEPS * 5)
                .map(|a| a.action[1])
                .map(f32::abs)
                .sum::<f32>()
                / (MAX_STEPS * 5) as f32;
            let reward = replay
                .iter()
                .rev()
                .take(MAX_STEPS)
                .map(|a| a.reward)
                .sum::<f32>()
                / (MAX_STEPS as f32);

            println!(
                "episode {episode:3} | steps {steps:3} | epsilon {epsilon:.3} | avg steps {avg_steps:.4} | reward {reward:.2} | mean thrust {mean_thrust:.2} | mean turn {mean_turn:.2}"
            );
        }
    }

    actor
        .save_file("./last_actor.bpk")
        .expect("failed to save model");
    critic
        .save_file("./last_critic.bpk")
        .expect("failed to save model");
}
