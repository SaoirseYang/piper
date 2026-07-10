"""Piper robot client for LeRobot async PolicyServer (remote pi05 inference)."""

from __future__ import annotations

import argparse
import json
import logging
import pickle  # nosec
import signal
import threading
import time
from collections.abc import Callable
from pathlib import Path
from queue import Queue
from typing import Any

import grpc
import torch

from .async_features import action_names_from_dataset, observation_features_from_dataset
from .config import PiperRobotConfig
from .piper import PiperRobot
from .preprocessing import FramePreprocessor, load_preprocessing_config
from .recorder import ARM_STATE_KEYS
from .run_policy_live import (
    json_ready,
    make_camera_configs,
    max_abs_delta,
    print_action_summary,
    right_arm_delta,
    smooth_action,
)


def _import_async_helpers():
    try:
        from lerobot.async_inference.configs import get_aggregate_function
        from lerobot.async_inference.helpers import (
            FPSTracker,
            RemotePolicyConfig,
            TimedAction,
            TimedObservation,
            get_logger,
            visualize_action_queue_size,
        )
        from lerobot.transport import services_pb2, services_pb2_grpc
        from lerobot.transport.utils import grpc_channel_options, send_bytes_in_chunks
    except ImportError as exc:
        raise ImportError(
            "LeRobot async inference is not installed. "
            'Install with: pip install "lerobot[async,pi]"'
        ) from exc

    return (
        FPSTracker,
        RemotePolicyConfig,
        TimedAction,
        TimedObservation,
        get_aggregate_function,
        get_logger,
        services_pb2,
        services_pb2_grpc,
        grpc_channel_options,
        send_bytes_in_chunks,
        visualize_action_queue_size,
    )


def install_stop_handler() -> dict[str, bool]:
    stop_requested = {"value": False}

    def request_stop(signum: int, frame: object) -> None:
        del signum, frame
        stop_requested["value"] = True
        print("\nStop requested. Finishing current loop.")

    signal.signal(signal.SIGINT, request_stop)
    return stop_requested


def action_tensor_to_dict(action_tensor: torch.Tensor, action_names: list[str]) -> dict[str, float]:
    flat = action_tensor.detach().to("cpu").reshape(-1).tolist()
    values = flat[: len(action_names)]
    return {name: float(value) for name, value in zip(action_names, values, strict=True)}


class PiperAsyncRobotClient:
    prefix = "piper_robot_client"

    def __init__(self, args: argparse.Namespace) -> None:
        (
            FPSTracker,
            RemotePolicyConfig,
            TimedAction,
            TimedObservation,
            get_aggregate_function,
            get_logger,
            services_pb2,
            services_pb2_grpc,
            grpc_channel_options,
            send_bytes_in_chunks,
            _,
        ) = _import_async_helpers()

        self._TimedAction = TimedAction
        self._TimedObservation = TimedObservation
        self._services_pb2 = services_pb2
        self._send_bytes_in_chunks = send_bytes_in_chunks
        self.logger = get_logger(self.prefix)
        self.args = args

        camera_configs = make_camera_configs(args)
        robot_config = PiperRobotConfig(
            follower_left_port=args.follower_left_can,
            follower_right_port=args.follower_right_can,
            cameras=camera_configs,
            enable_control=args.execute,
            control_speed=args.control_speed,
            max_joint_step_rad=args.max_joint_step_rad,
            max_gripper_step_m=args.max_gripper_step_m,
            gripper_effort=args.gripper_effort,
        )
        self.robot = PiperRobot(robot_config)
        self.camera_names = list(camera_configs.keys())
        self.action_names = action_names_from_dataset(args.dataset_root)
        self.lerobot_features = observation_features_from_dataset(args.dataset_root)

        self.policy_config = RemotePolicyConfig(
            args.policy_type,
            args.policy_path,
            self.lerobot_features,
            args.actions_per_chunk,
            args.policy_device,
        )

        environment_dt = 1.0 / args.fps
        self.channel = grpc.insecure_channel(
            args.server_address,
            grpc_channel_options(initial_backoff=f"{environment_dt:.4f}s"),
        )
        self.stub = services_pb2_grpc.AsyncInferenceStub(self.channel)

        self.shutdown_event = threading.Event()
        self.latest_action_lock = threading.Lock()
        self.latest_action = -1
        self.action_chunk_size = max(args.actions_per_chunk, 1)
        self._chunk_size_threshold = args.chunk_size_threshold
        self.action_queue: Queue = Queue()
        self.action_queue_lock = threading.Lock()
        self.action_queue_size: list[int] = []
        self.start_barrier = threading.Barrier(2)
        self.fps_tracker = FPSTracker(target_fps=args.fps)
        self.must_go = threading.Event()
        self.must_go.set()
        self.aggregate_fn = get_aggregate_function(args.aggregate_fn_name)

        preprocessing_config = load_preprocessing_config(getattr(args, "preprocessing", None))
        self.frame_preprocessor = (
            FramePreprocessor(preprocessing_config, mode="online")
            if preprocessing_config.active
            else None
        )

    @property
    def running(self) -> bool:
        return not self.shutdown_event.is_set()

    def start(self) -> bool:
        try:
            start_time = time.perf_counter()
            self.stub.Ready(self._services_pb2.Empty())
            end_time = time.perf_counter()
            self.logger.info(f"Connected to policy server in {end_time - start_time:.4f}s")

            policy_setup = self._services_pb2.PolicySetup(data=pickle.dumps(self.policy_config))
            self.logger.info(
                f"Sending policy instructions | type={self.policy_config.policy_type} "
                f"| path={self.policy_config.pretrained_name_or_path} "
                f"| device={self.policy_config.device}"
            )
            self.stub.SendPolicyInstructions(policy_setup)
            self.shutdown_event.clear()
            return True
        except grpc.RpcError as exc:
            self.logger.error(f"Failed to connect to policy server: {exc}")
            return False

    def stop(self) -> None:
        self.shutdown_event.set()
        if self.robot.is_connected:
            self.robot.disconnect()
        self.channel.close()

    def send_observation(self, obs: Any) -> bool:
        if not self.running:
            raise RuntimeError("Client not running.")

        try:
            observation_bytes = pickle.dumps(obs)
            observation_iterator = self._send_bytes_in_chunks(
                observation_bytes,
                self._services_pb2.Observation,
                log_prefix="[PIPER CLIENT] Observation",
                silent=True,
            )
            self.stub.SendObservations(observation_iterator)
            return True
        except grpc.RpcError as exc:
            self.logger.error(f"Error sending observation #{obs.get_timestep()}: {exc}")
            return False

    def _aggregate_action_queues(
        self,
        incoming_actions: list[Any],
        aggregate_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        future_action_queue: Queue = Queue()
        with self.action_queue_lock:
            internal_queue = self.action_queue.queue
            current_action_queue = {
                action.get_timestep(): action.get_action() for action in internal_queue
            }

            for new_action in incoming_actions:
                with self.latest_action_lock:
                    latest_action = self.latest_action

                if new_action.get_timestep() <= latest_action:
                    continue
                if new_action.get_timestep() not in current_action_queue:
                    future_action_queue.put(new_action)
                    continue

                future_action_queue.put(
                    self._TimedAction(
                        timestamp=new_action.get_timestamp(),
                        timestep=new_action.get_timestep(),
                        action=aggregate_fn(
                            current_action_queue[new_action.get_timestep()],
                            new_action.get_action(),
                        ),
                    )
                )

            with self.action_queue_lock:
                self.action_queue = future_action_queue

    def receive_actions(self) -> None:
        self.start_barrier.wait()
        self.logger.info("Action receiver thread started")

        while self.running:
            try:
                actions_chunk = self.stub.GetActions(self._services_pb2.Empty())
                if len(actions_chunk.data) == 0:
                    continue

                timed_actions = pickle.loads(actions_chunk.data)  # nosec
                self.action_chunk_size = max(self.action_chunk_size, len(timed_actions))
                self._aggregate_action_queues(timed_actions, self.aggregate_fn)
                self.must_go.set()
            except grpc.RpcError as exc:
                self.logger.error(f"Error receiving actions: {exc}")

    def actions_available(self) -> bool:
        with self.action_queue_lock:
            return not self.action_queue.empty()

    def _ready_to_send_observation(self) -> bool:
        with self.action_queue_lock:
            if self.action_chunk_size <= 0:
                return True
            return self.action_queue.qsize() / self.action_chunk_size <= self._chunk_size_threshold

    def _current_action_from_observation(self, observation: dict[str, Any]) -> dict[str, float]:
        return {key: float(observation.get(key, 0.0)) for key in ARM_STATE_KEYS}

    def pop_action_dict(self) -> dict[str, float]:
        with self.action_queue_lock:
            self.action_queue_size.append(self.action_queue.qsize())
            timed_action = self.action_queue.get_nowait()

        with self.latest_action_lock:
            self.latest_action = timed_action.get_timestep()

        return action_tensor_to_dict(timed_action.get_action(), self.action_names)

    def capture_and_send_observation(self, task: str) -> dict[str, Any]:
        observation = self.robot.get_observation()
        if self.frame_preprocessor is not None and self.frame_preprocessor.enabled:
            observation = self.frame_preprocessor.process_observation(observation, self.camera_names)

        with self.latest_action_lock:
            latest_action = self.latest_action

        timed_observation = self._TimedObservation(
            timestamp=time.time(),
            observation={**observation, "task": task},
            timestep=max(latest_action, 0),
        )

        with self.action_queue_lock:
            timed_observation.must_go = self.must_go.is_set() and self.action_queue.empty()

        self.send_observation(timed_observation)
        if timed_observation.must_go:
            self.must_go.clear()

        return observation

    def run_control_loop(self, stop_requested: dict[str, bool]) -> None:
        self.start_barrier.wait()
        self.logger.info("Control loop started")

        period = 1.0 / self.args.fps
        started_at = time.monotonic()
        previous_action: dict[str, float] | None = None
        step = 0
        log_file = None
        if self.args.log_jsonl:
            log_path = Path(self.args.log_jsonl)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("w", encoding="utf-8")

        try:
            while self.running and not stop_requested["value"]:
                loop_started_at = time.monotonic()
                if time.monotonic() - started_at >= self.args.duration:
                    break

                current_observation = self.robot.get_observation()
                current_action = self._current_action_from_observation(current_observation)
                if previous_action is None:
                    previous_action = current_action

                if self.actions_available():
                    predicted_action = self.pop_action_dict()
                    smoothed_action = smooth_action(
                        predicted_action,
                        previous_action,
                        self.args.smoothing_alpha,
                    )

                    if self.args.execute:
                        sent_action = self.robot.send_action(smoothed_action)
                        previous_action = dict(sent_action)
                    else:
                        sent_action = smoothed_action
                        previous_action = smoothed_action

                    if step % self.args.print_every == 0:
                        print_action_summary(f"step {step:04d} pred:", predicted_action)
                        print_action_summary(f"step {step:04d} send:", sent_action)
                        print(
                            f"step {step:04d} delta:"
                            f" pred-current={max_abs_delta(predicted_action, current_action):.4f}"
                            f" send-current={max_abs_delta(sent_action, current_action):.4f}"
                            f" right-target={right_arm_delta(predicted_action, current_action):.4f}"
                        )

                    if log_file is not None:
                        log_record = {
                            "timestamp": time.time(),
                            "step": step,
                            "loop_s": time.monotonic() - loop_started_at,
                            "current_action": json_ready(current_action),
                            "predicted_action": json_ready(predicted_action),
                            "sent_action": json_ready(sent_action),
                        }
                        log_file.write(json.dumps(log_record, ensure_ascii=False) + "\n")
                        log_file.flush()

                    step += 1

                if self._ready_to_send_observation():
                    self.capture_and_send_observation(self.args.task)

                elapsed = time.monotonic() - loop_started_at
                time.sleep(max(0.0, period - elapsed))
        finally:
            if log_file is not None:
                log_file.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Piper as an async robot client.")
    parser.add_argument("--config", default="", help="Optional JSON config path.")
    parser.add_argument("--server-address", default="127.0.0.1:8080")
    parser.add_argument(
        "--policy-path",
        default="outputs/train/pi05_cube_pi05_v1/checkpoints/last/pretrained_model",
    )
    parser.add_argument("--policy-type", default="pi05")
    parser.add_argument("--policy-device", default="cuda")
    parser.add_argument("--dataset-root", default="data/lerobot/local/cube_pi05_v1")
    parser.add_argument("--task", default="pick_cube")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--duration", type=float, default=40.0)
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--actions-per-chunk", type=int, default=50)
    parser.add_argument("--chunk-size-threshold", type=float, default=0.5)
    parser.add_argument(
        "--aggregate-fn-name",
        default="weighted_average",
        choices=("weighted_average", "latest_only", "average", "conservative"),
    )
    parser.add_argument("--follower-left-can", default="can2")
    parser.add_argument("--follower-right-can", default="can0")
    parser.add_argument("--camera-indices", default="8,6,10,12")
    parser.add_argument("--camera-names", default="cam_right,cam_side,cam_top,cam_left")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--control-speed", type=int, default=10)
    parser.add_argument("--max-joint-step-rad", type=float, default=0.025)
    parser.add_argument("--max-gripper-step-m", type=float, default=0.003)
    parser.add_argument("--gripper-effort", type=int, default=1000)
    parser.add_argument("--smoothing-alpha", type=float, default=0.25)
    parser.add_argument("--print-every", type=int, default=1)
    parser.add_argument("--log-jsonl", default="")
    parser.add_argument(
        "--debug-visualize-queue-size",
        action="store_true",
        help="Plot action queue size after the run finishes.",
    )
    return parser


def run_async_live_policy(args: argparse.Namespace) -> None:
    if args.fps <= 0:
        raise ValueError("--fps must be greater than 0.")
    if not 0.0 < args.smoothing_alpha <= 1.0:
        raise ValueError("--smoothing-alpha must be in (0, 1].")
    if args.actions_per_chunk <= 0:
        raise ValueError("--actions-per-chunk must be greater than 0.")
    if not 0.0 <= args.chunk_size_threshold <= 1.0:
        raise ValueError("--chunk-size-threshold must be in [0, 1].")

    client = PiperAsyncRobotClient(args)
    stop_requested = install_stop_handler()

    print("Running Piper async robot client.")
    print(f"  mode: {'EXECUTE' if args.execute else 'DRY RUN'}")
    print(f"  server: {args.server_address}")
    print(f"  policy: {args.policy_path}")
    print(f"  policy device (remote): {args.policy_device}")
    print(f"  fps: {args.fps}")
    print(f"  cameras: {', '.join(client.camera_names)}")
    if not args.execute:
        print("  no actions will be sent; add --execute only after dry-run output looks sane")
    print("Press Ctrl+C to stop.")
    print()

    if not client.start():
        raise RuntimeError(f"Could not connect to policy server at {args.server_address}")

    receiver_thread = threading.Thread(target=client.receive_actions, daemon=True)
    receiver_thread.start()

    try:
        client.robot.connect()
        if client.frame_preprocessor is not None:
            client.frame_preprocessor.reset()
        client.run_control_loop(stop_requested)
    finally:
        client.stop()
        receiver_thread.join(timeout=2.0)
        if args.debug_visualize_queue_size and client.action_queue_size:
            _, _, _, _, _, _, _, _, _, visualize_action_queue_size = _import_async_helpers()
            visualize_action_queue_size(client.action_queue_size)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.config:
        from .start_async_policy_client import apply_config_to_namespace

        apply_config_to_namespace(args, Path(args.config))
    run_async_live_policy(args)


if __name__ == "__main__":
    main()
