"""Command-line interface for the invertedpen project."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import __version__
from .app import SimulationApplication, SimulationConfig
from .app.application import Controller
from .plotting.comparison import comparison_table
from .config.config import Config, ConfigError, MpcConfig, PendulumConfig, load_config
from .models.cartpole import CartPoleModel, CartPoleParameters
from .plotting import plotting
from .sim.mujoco_simulator import MujocoSimulator
from .sim.simulation_logging import SimulationLogger
from .sim.simulators import EquationSimulator, Simulator
from .control.LQR import LQR
from .control.NMPC import NMPC



def _build_parser(config: Config) -> argparse.ArgumentParser:
    simulation, control = config.simulation, config.control
    parser = argparse.ArgumentParser(
        prog="invertedpen",
        description="Run inverted-pendulum simulation and control experiments.",
        epilog=(
            "Simulation options: --steps, --dt, --initial-state X THETA X_DOT "
            "THETA_DOT, --initial-x, --initial-theta, --initial-x-dot, and "
            "--initial-theta-dot. Use 'invertedpen simulate --help' for "
            "descriptions and examples. Defaults are set in config.yml."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser(
        "smoke-test",
        help="instantiate the default cart-pole and check its upright equilibrium",
    )
    simulate = subparsers.add_parser(
        "simulate",
        help="run a bounded deterministic cart-pole simulation",
    )
    simulate.add_argument(
        "--plant",
        choices=("equations", "mujoco"),
        default=simulation.plant,
        help="simulate with the derived equations or with MuJoCo "
        "(default: %(default)s)",
    )
    simulate.add_argument(
        "--view",
        action="store_true",
        help="show the run live in the MuJoCo viewer (needs --plant mujoco)",
    )
    simulate.add_argument("--steps",
        type=int,
        default=simulation.steps,
        help="number of control steps (default: %(default)s)",
    )
    simulate.add_argument("--dt",
        type=float,
        default=simulation.dt,
        help="control step in s (default: %(default)s)",
    )
    simulate.add_argument("--tag", default="simulation")
    simulate.add_argument("--log-dir", default=simulation.log_dir)
    simulate.add_argument(
        "--log",
        action=argparse.BooleanOptionalAction,
        default=simulation.log,
        help="save the run; plots are only shown for saved runs "
        "(default: %(default)s)",
    )
    simulate.add_argument(
        "--no-plot",
        action="store_true",
        help="do not show state plots after saving the simulation log",
    )
    simulate.add_argument(
        "--separate-windows",
        action="store_true",
        help="show each plotted signal in its own window",
    )
    simulate.add_argument(
        "--initial-state",
        nargs=4,
        type=float,
        metavar=("X", "THETA", "X_DOT", "THETA_DOT"),
        default=simulation.initial_state,
        help="set the complete initial state (default: %(default)s)",
    )
    simulate.add_argument("--initial-x", type=float, help="set initial cart position")
    simulate.add_argument(
        "--initial-theta", type=float, help="set initial pendulum angle"
    )
    simulate.add_argument(
        "--initial-x-dot", type=float, help="set initial cart velocity"
    )
    simulate.add_argument(
        "--initial-theta-dot", type=float, help="set initial pendulum angular velocity"
    )
    simulate.add_argument(
        "--max-accel",
        type=float,
        default=simulation.max_accel,
        help="clip the cart acceleration to +/- this, in m/s^2 (default: %(default)s)",
    )
    simulate.add_argument(
        "--max-speed",
        type=float,
        default=simulation.max_speed,
        help="keep the cart speed within +/- this, in m/s (default: %(default)s)",
    )
    simulate.add_argument(
        "--track-limit",
        type=float,
        default=simulation.track_limit,
        help="stop the run if the cart gets further than this from the center, "
        "in m (default: %(default)s)",
    )
    simulate.add_argument(
        "--controller",
        choices=("lqr", "mpc"),
        default=control.controller,
        help="balance with LQR, or swing up and balance with nonlinear MPC "
        "(default: %(default)s)",
    )
    simulate.add_argument(
        "--horizon",
        type=int,
        default=control.mpc.horizon,
        help="number of MPC prediction steps (default: %(default)s)",
    )
    simulate.add_argument(
        "--q",
        nargs=4,
        type=float,
        metavar=("X", "THETA", "X_DOT", "THETA_DOT"),
        help="state weights, the diagonal of Q "
        "(default: the q of the chosen controller in config.yml)",
    )
    simulate.add_argument(
        "--r",
        type=float,
        help="input weight (default: the r of the chosen controller in config.yml)",
    )
    animate = subparsers.add_parser("animate", help="animate a persisted simulation run")
    animate.add_argument("--tag", help="run tag; defaults to the most recent run")
    animate.add_argument("--log-dir", default=simulation.log_dir)
    animate.add_argument("--fps", type=float, default=30.0)
    animate.add_argument("--speed", type=float, default=1.0)
    animate.add_argument("--camera", choices=("fixed", "follow"), default="fixed")
    plot = subparsers.add_parser(
        "plot",
        help="plot trajectories from a persisted simulation run",
    )
    plot.add_argument("--tag", help="run tag; defaults to the most recent run")
    plot.add_argument("--log-dir", default=simulation.log_dir)
    plot.add_argument(
        "--separate-windows",
        action="store_true",
        help="show each plotted signal in its own window",
    )
    compare = subparsers.add_parser(
        "compare",
        help="tabulate and overlay the most recent simulation runs",
    )
    compare.add_argument(
        "--last", type=int, default=3, help="number of runs to compare (default: 3)"
    )
    compare.add_argument("--tag", help="only compare runs with this tag")
    compare.add_argument("--log-dir", default=simulation.log_dir)
    compare.add_argument(
        "--no-plot", action="store_true", help="only print the table"
    )
    return parser


def _find_runs(log_dir: str | Path, tag: str | None) -> list[Path]:
    """Return the matching runs, oldest first."""

    candidates = []
    for path in Path(log_dir).iterdir():
        if not path.is_dir() or not (path / "metadata.json").is_file():
            continue
        if tag is not None:
            try:
                with (path / "metadata.json").open(encoding="utf-8") as file:
                    metadata = json.load(file)
            except (OSError, json.JSONDecodeError):
                continue
            if metadata.get("tag") != tag:
                continue
        candidates.append(path)
    if not candidates:
        description = f" with tag {tag!r}" if tag is not None else ""
        raise FileNotFoundError(f"no simulation runs found{description} in {log_dir}")
    return sorted(candidates, key=lambda path: path.stat().st_mtime)


def _find_run(log_dir: str | Path, tag: str | None) -> Path:
    return _find_runs(log_dir, tag)[-1]


def _run_animation(args: argparse.Namespace) -> int:
    from .plotting.animate_pendulum import animate
    from .sim.simulation_logging import load_run
    import matplotlib.pyplot as plt

    run_path = _find_run(args.log_dir, args.tag)
    _metadata, arrays = load_run(run_path)
    if "time" not in arrays or "state" not in arrays:
        raise ValueError("run must contain 'time' and 'state' signals")
    parameters = _metadata.get("configuration", {}).get("parameters", {})
    length = parameters.get("pendulum_length", 0.5)
    animation = animate(
        arrays["time"],
        arrays["state"],
        float(length),
        fps=args.fps,
        speed=args.speed,
        camera=args.camera,
    )
    print(f"animating run={run_path}")
    plt.show()
    return 0


def _run_plot(args: argparse.Namespace) -> int:
    run_path = _find_run(args.log_dir, args.tag)
    plotting.plot_run(run_path, separate_windows=args.separate_windows)
    print(f"plotted run={run_path}")
    return 0


def _run_compare(args: argparse.Namespace) -> int:
    run_paths = _find_runs(args.log_dir, args.tag)[-args.last :]
    print(comparison_table(run_paths))
    if not args.no_plot:
        plotting.plot_comparison(run_paths)
    return 0


def _run_smoke_test(config: Config) -> int:
    model = _make_model(config.simulation.pendulum)
    derivative = model.dynamics([0.0, 0.0, 0.0, 0.0], [0.0])
    print(f"cart-pole ready; upright derivative={derivative}")
    return 0


def _make_model(pendulum: PendulumConfig) -> CartPoleModel:
    return CartPoleModel(CartPoleParameters.uniform_rod(**vars(pendulum)))


def _make_simulator(plant: str, model: CartPoleModel) -> Simulator:
    if plant == "mujoco":
        return MujocoSimulator(model.parameters)
    return EquationSimulator(model)


def _build_initial_state(args: argparse.Namespace) -> np.ndarray:
    """Build the initial state, applying individual options as overrides."""

    initial_state = np.array(args.initial_state, dtype=float)

    overrides = (
        (0, args.initial_x),
        (1, args.initial_theta),
        (2, args.initial_x_dot),
        (3, args.initial_theta_dot),
    )
    for index, value in overrides:
        if value is not None:
            initial_state[index] = value
    if not np.all(np.isfinite(initial_state)):
        raise ValueError("initial state values must be finite")
    return initial_state


def _make_controller(
    args: argparse.Namespace, model: CartPoleModel, mpc_config: MpcConfig
) -> tuple[Controller, dict[str, object]]:
    """Return the selected controller and its settings for the log."""

    Q, R = np.diag(args.q), np.array([[args.r]])
    settings: dict[str, object] = {"Q": args.q, "R": args.r}
    if args.controller == "mpc":
        tuning = {
            "horizon": args.horizon,
            # Never plan with a shorter step than the time an input is held.
            "step": max(mpc_config.step, args.dt),
            "terminal_factor": mpc_config.terminal_factor,
            "track_margin": mpc_config.track_margin,
            "slack_weight": mpc_config.slack_weight,
            "max_iterations": mpc_config.max_iterations,
        }
        mpc = NMPC(
            model,
            Q=Q,
            R=R,
            max_accel=args.max_accel,
            max_speed=args.max_speed,
            track_limit=args.track_limit,
            **tuning,
        )
        return mpc.do_MPC, {**settings, **tuning}
    lqr = LQR(
        model=model, x_op=np.zeros(4), u_op=np.zeros(1), dt=args.dt, Q=Q, R=R
    )
    return lqr.do_LQR, {**settings, "K": lqr.gain.reshape(-1)}


def _run_simulation(args: argparse.Namespace, config: Config) -> int:
    model = _make_model(config.simulation.pendulum)
    controller, controller_settings = _make_controller(args, model, config.control.mpc)
    logger = None
    if args.log:
        logger = SimulationLogger(
            args.log_dir,
            tag=args.tag,
            metadata={
                "model": "cartpole",
                "plant": args.plant,
                "controller": args.controller,
                args.controller: controller_settings,
                "parameters": vars(model.parameters),
                "simulation": {
                    "dt": args.dt,
                    "steps": args.steps,
                    "max_accel": args.max_accel,
                    "max_speed": args.max_speed,
                    "track_limit": args.track_limit,
                },
                "initial_state": _build_initial_state(args),
            },
            signal_metadata={
                "time": {"unit": "s", "description": "simulation time"},
                "state": {
                    "unit": "SI",
                    "description": "[x, theta, x_dot, theta_dot]",
                },
                "input": {"unit": "m/s^2", "description": "cart acceleration"},
                "output": {"unit": "SI", "description": "ideal plant output"},
                "energy.total": {"unit": "J", "description": "total mechanical energy"},
            },
        )
    simulator = _make_simulator(args.plant, model)
    view = nullcontext()
    if args.view:
        # Imported here because it needs a display.
        from .sim.viewer import live_view

        view = live_view(simulator, args.dt)
    with view as on_step:
        trajectory = SimulationApplication(
            simulator,
            SimulationConfig(
                initial_state=_build_initial_state(args),
                steps=args.steps,
                dt=args.dt,
                max_accel=args.max_accel,
                max_speed=args.max_speed,
                track_limit=args.track_limit,
            ),
            controller,
            logger=logger,
            on_step=on_step,
        ).run()
    print(
        f"simulation complete; steps={args.steps}, dt={args.dt:g}, "
        f"final_state={trajectory[-1]}"
    )
    if logger is not None:
        print(f"log={logger.run_path}")
        if not args.no_plot:
            plotting.plot_run(logger.run_path, separate_windows=args.separate_windows)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit status."""

    try:
        config = load_config()
    except ConfigError as error:
        raise SystemExit(f"invertedpen: error: {error}") from None
    parser = _build_parser(config)
    args = parser.parse_args(argv)
    if args.command == "smoke-test":
        return _run_smoke_test(config)
    if args.command == "simulate":
        if args.view and args.plant != "mujoco":
            parser.error("--view needs --plant mujoco")
        weights = getattr(config.control, args.controller)
        args.q = list(weights.q) if args.q is None else args.q
        args.r = weights.r if args.r is None else args.r
        if not np.all(np.isfinite(args.q)) or min(args.q) < 0 or args.q[0] == 0:
            parser.error("--q weights must be finite and >= 0, with X above 0")
        if not np.isfinite(args.r) or args.r <= 0:
            parser.error("--r must be finite and positive")
        if not args.max_accel > 0:
            parser.error("--max-accel must be positive")
        if not args.max_speed > 0:
            parser.error("--max-speed must be positive")
        if not args.track_limit > 0:
            parser.error("--track-limit must be positive")
        if args.horizon < 1:
            parser.error("--horizon must be at least 1")
        return _run_simulation(args, config)
    if args.command == "animate":
        return _run_animation(args)
    if args.command == "plot":
        return _run_plot(args)
    if args.command == "compare":
        if args.last < 1:
            parser.error("--last must be at least 1")
        return _run_compare(args)
    parser.print_help()
    return 0
