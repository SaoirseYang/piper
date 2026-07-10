"""Piper wrapper around LeRobot async PolicyServer with pi05 memory optimizations."""

from __future__ import annotations

import logging
import pickle  # nosec
import time
from concurrent import futures
from dataclasses import asdict
from pprint import pformat
from typing import Any

import grpc

from .offline_infer import load_policy


def _import_policy_server():
    try:
        from lerobot.async_inference.configs import PolicyServerConfig
        from lerobot.async_inference.constants import SUPPORTED_POLICIES
        from lerobot.async_inference.helpers import RemotePolicyConfig, get_logger
        from lerobot.async_inference.policy_server import PolicyServer
        from lerobot.policies import get_policy_class, make_pre_post_processors
        from lerobot.transport import services_pb2, services_pb2_grpc
    except ImportError as exc:
        raise ImportError(
            "LeRobot async inference is not installed. "
            'Install with: pip install "lerobot[async,pi]"'
        ) from exc

    return (
        PolicyServer,
        PolicyServerConfig,
        RemotePolicyConfig,
        SUPPORTED_POLICIES,
        get_logger,
        get_policy_class,
        make_pre_post_processors,
        services_pb2,
        services_pb2_grpc,
    )


class PiperPolicyServer:
    """PolicyServer with load_policy() overrides for low-VRAM pi05 inference."""

    def __init__(
        self,
        config: Any,
        *,
        inference_dtype: str | None = None,
        compile_model: bool | None = None,
        num_inference_steps: int | None = None,
    ) -> None:
        (
            base_server_cls,
            _,
            _,
            _,
            get_logger,
            _,
            make_pre_post_processors,
            services_pb2,
            _,
        ) = _import_policy_server()

        self._base_server_cls = base_server_cls
        self._make_pre_post_processors = make_pre_post_processors
        self._services_pb2 = services_pb2
        self.logger = get_logger("policy_server")

        self.config = config
        self.inference_dtype = inference_dtype
        self.compile_model = compile_model
        self.num_inference_steps = num_inference_steps

        self._server = base_server_cls(config)
        self._patch_send_policy_instructions()

    def _patch_send_policy_instructions(self) -> None:
        original = self._server.SendPolicyInstructions

        def send_policy_instructions(request, context):  # noqa: N802
            if not self._server.running:
                self.logger.warning("Server is not running. Ignoring policy instructions.")
                return self._services_pb2.Empty()

            client_id = context.peer()
            policy_specs = pickle.loads(request.data)  # nosec

            try:
                from lerobot.async_inference.helpers import RemotePolicyConfig
                from lerobot.async_inference.constants import SUPPORTED_POLICIES
            except ImportError as exc:
                raise ImportError(
                    'LeRobot async inference is not installed. '
                    'Install with: pip install "lerobot[async,pi]"'
                ) from exc

            if not isinstance(policy_specs, RemotePolicyConfig):
                raise TypeError(
                    f"Policy specs must be a RemotePolicyConfig. Got {type(policy_specs)}"
                )

            if policy_specs.policy_type not in SUPPORTED_POLICIES:
                raise ValueError(
                    f"Policy type {policy_specs.policy_type} not supported. "
                    f"Supported policies: {SUPPORTED_POLICIES}"
                )

            self.logger.info(
                f"Receiving policy instructions from {client_id} | "
                f"Policy type: {policy_specs.policy_type} | "
                f"Pretrained name or path: {policy_specs.pretrained_name_or_path} | "
                f"Actions per chunk: {policy_specs.actions_per_chunk} | "
                f"Device: {policy_specs.device}"
            )

            self._server.device = policy_specs.device
            self._server.policy_type = policy_specs.policy_type
            self._server.lerobot_features = policy_specs.lerobot_features
            self._server.actions_per_chunk = policy_specs.actions_per_chunk

            start = time.perf_counter()
            policy_config, policy, _ = load_policy(
                policy_specs.pretrained_name_or_path,
                policy_specs.device,
                inference_dtype=self.inference_dtype,
                compile_model=self.compile_model,
                num_inference_steps=self.num_inference_steps,
            )
            self._server.policy = policy

            device_override = {"device": policy_specs.device}
            self._server.preprocessor, self._server.postprocessor = self._make_pre_post_processors(
                policy_config,
                pretrained_path=policy_specs.pretrained_name_or_path,
                preprocessor_overrides={
                    "device_processor": device_override,
                    "rename_observations_processor": {"rename_map": policy_specs.rename_map},
                },
                postprocessor_overrides={"device_processor": device_override},
            )
            end = time.perf_counter()

            self.logger.info(f"Time taken to put policy on {policy_specs.device}: {end - start:.4f}s")
            return self._services_pb2.Empty()

        self._server.SendPolicyInstructions = send_policy_instructions
        _ = original

    @property
    def servicer(self) -> Any:
        return self._server

    def stop(self) -> None:
        self._server.stop()


def serve_piper_policy_server(
    config: Any,
    *,
    inference_dtype: str | None = None,
    compile_model: bool | None = None,
    num_inference_steps: int | None = None,
) -> None:
    _, _, _, _, _, _, _, services_pb2_grpc = _import_policy_server()

    logging.info(pformat(asdict(config)))
    policy_server = PiperPolicyServer(
        config,
        inference_dtype=inference_dtype,
        compile_model=compile_model,
        num_inference_steps=num_inference_steps,
    )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server.servicer, server)
    server.add_insecure_port(f"{config.host}:{config.port}")

    policy_server.logger.info(f"PolicyServer started on {config.host}:{config.port}")
    server.start()
    server.wait_for_termination()
    policy_server.logger.info("Server terminated")
