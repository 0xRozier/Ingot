"""
GPU Cloud Provider — provisions on-demand GPUs via RunPod or Lambda.

Handles spinning up instances, waiting for them to be ready,
and tracking costs.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from typing import Any

import aiohttp
from loguru import logger


@dataclass
class GpuInstance:
    id: str
    provider: str
    gpu_type: str
    gpu_count: int
    ip: str | None = None
    ssh_port: int = 22
    status: str = "pending"  # pending | running | stopped | error
    hourly_cost: float = 0
    started_at: float = 0
    metadata: dict = field(default_factory=dict)


class GpuProvider:
    """Abstract GPU cloud provider with RunPod implementation."""

    def __init__(self, config: dict[str, Any]) -> None:
        gpu_cfg = config.get("gpu", {})
        self.provider = gpu_cfg.get("provider", "runpod")
        self.gpu_type = gpu_cfg.get("gpu_type", "A100_80G")
        self.max_gpus = gpu_cfg.get("max_gpus", 8)
        self.max_hourly_cost = gpu_cfg.get("max_hourly_cost", 20.0)
        self.auto_provision = gpu_cfg.get("auto_provision", False)
        self._active_instances: dict[str, GpuInstance] = {}

    async def provision(self, gpu_count: int = 1, name: str = "ingot-miner") -> GpuInstance | None:
        """Provision a new GPU instance."""
        if not self.auto_provision:
            logger.warning("Auto-provision disabled. Set gpu.auto_provision=true in config.")
            return None

        if self.provider == "runpod":
            return await self._provision_runpod(gpu_count, name)
        elif self.provider == "lambda":
            return await self._provision_lambda(gpu_count, name)
        else:
            logger.error("Unknown provider: {p}", p=self.provider)
            return None

    async def terminate(self, instance: GpuInstance) -> bool:
        """Terminate a running instance."""
        if self.provider == "runpod":
            return await self._terminate_runpod(instance)
        elif self.provider == "lambda":
            return await self._terminate_lambda(instance)
        return False

    async def status(self, instance: GpuInstance) -> GpuInstance:
        """Refresh instance status."""
        if self.provider == "runpod":
            return await self._status_runpod(instance)
        return instance

    def active_instances(self) -> list[GpuInstance]:
        return list(self._active_instances.values())

    def total_hourly_cost(self) -> float:
        return sum(
            i.hourly_cost
            for i in self._active_instances.values()
            if i.status == "running"
        )

    # ── RunPod ───────────────────────────────────────────────

    async def _provision_runpod(self, gpu_count: int, name: str) -> GpuInstance | None:
        api_key = os.environ.get("RUNPOD_API_KEY")
        if not api_key:
            logger.error("RUNPOD_API_KEY not set")
            return None

        gpu_type_map = {
            "A100_80G": "NVIDIA A100 80GB PCIe",
            "A100_40G": "NVIDIA A100-SXM4-40GB",
            "H100": "NVIDIA H100 80GB HBM3",
        }
        gpu_name = gpu_type_map.get(self.gpu_type, self.gpu_type)

        query = """
        mutation {{
            podFindAndDeployOnDemand(input: {{
                name: "{name}"
                imageName: "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
                gpuTypeId: "{gpu}"
                gpuCount: {count}
                volumeInGb: 200
                containerDiskInGb: 50
                minVcpuCount: 8
                minMemoryInGb: 64
            }}) {{
                id
                desiredStatus
                machine {{
                    podHostId
                }}
                runtime {{
                    uptimeInSeconds
                    ports {{
                        ip
                        isIpPublic
                        privatePort
                        publicPort
                        type
                    }}
                }}
            }}
        }}
        """.format(name=name, gpu=gpu_name, count=gpu_count)

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://api.runpod.io/graphql",
                    json={"query": query},
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as resp:
                    data = await resp.json()

            pod = data.get("data", {}).get("podFindAndDeployOnDemand")
            if not pod:
                logger.error("RunPod provision failed: {d}", d=data)
                return None

            instance = GpuInstance(
                id=pod["id"],
                provider="runpod",
                gpu_type=self.gpu_type,
                gpu_count=gpu_count,
                status="pending",
                started_at=time.time(),
                metadata={"pod_data": pod},
            )
            self._active_instances[instance.id] = instance

            # Wait for running
            instance = await self._wait_ready_runpod(instance, api_key)
            return instance

        except Exception:
            logger.exception("RunPod provision error")
            return None

    async def _wait_ready_runpod(
        self, instance: GpuInstance, api_key: str, timeout: float = 600
    ) -> GpuInstance:
        """Poll until pod is running and SSH is available."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            instance = await self._status_runpod(instance)
            if instance.status == "running" and instance.ip:
                logger.info("RunPod {id} ready at {ip}", id=instance.id, ip=instance.ip)
                return instance
            await asyncio.sleep(10)
        logger.warning("RunPod {id} did not become ready in time", id=instance.id)
        return instance

    async def _status_runpod(self, instance: GpuInstance) -> GpuInstance:
        api_key = os.environ.get("RUNPOD_API_KEY", "")
        query = """
        query {{
            pod(input: {{ podId: "{id}" }}) {{
                id
                desiredStatus
                runtime {{
                    uptimeInSeconds
                    ports {{
                        ip
                        isIpPublic
                        privatePort
                        publicPort
                        type
                    }}
                }}
            }}
        }}
        """.format(id=instance.id)

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://api.runpod.io/graphql",
                    json={"query": query},
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as resp:
                    data = await resp.json()

            pod = data.get("data", {}).get("pod", {})
            if pod:
                runtime = pod.get("runtime") or {}
                ports = runtime.get("ports", [])
                ssh_ports = [p for p in ports if p.get("privatePort") == 22 and p.get("isIpPublic")]
                if ssh_ports:
                    instance.ip = ssh_ports[0]["ip"]
                    instance.ssh_port = ssh_ports[0]["publicPort"]
                    instance.status = "running"
                elif pod.get("desiredStatus") == "RUNNING":
                    instance.status = "pending"

            self._active_instances[instance.id] = instance
        except Exception:
            logger.exception("RunPod status check failed")

        return instance

    async def _terminate_runpod(self, instance: GpuInstance) -> bool:
        api_key = os.environ.get("RUNPOD_API_KEY", "")
        query = """
        mutation {{
            podTerminate(input: {{ podId: "{id}" }})
        }}
        """.format(id=instance.id)

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://api.runpod.io/graphql",
                    json={"query": query},
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as resp:
                    await resp.json()
            instance.status = "stopped"
            self._active_instances.pop(instance.id, None)
            logger.info("RunPod {id} terminated", id=instance.id)
            return True
        except Exception:
            logger.exception("RunPod terminate failed")
            return False

    # ── Lambda ───────────────────────────────────────────────

    async def _provision_lambda(self, gpu_count: int, name: str) -> GpuInstance | None:
        api_key = os.environ.get("LAMBDA_API_KEY")
        if not api_key:
            logger.error("LAMBDA_API_KEY not set")
            return None

        gpu_type_map = {
            "A100_80G": "gpu_8x_a100_80gb_sxm4",
            "H100": "gpu_8x_h100_sxm5",
        }
        instance_type = gpu_type_map.get(self.gpu_type)
        if not instance_type:
            logger.error("Unknown Lambda GPU type: {t}", t=self.gpu_type)
            return None

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://cloud.lambdalabs.com/api/v1/instance-operations/launch",
                    json={
                        "region_name": "us-east-1",
                        "instance_type_name": instance_type,
                        "ssh_key_names": [os.environ.get("LAMBDA_SSH_KEY", "default")],
                        "quantity": 1,
                        "name": name,
                    },
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as resp:
                    data = await resp.json()

            instance_ids = data.get("data", {}).get("instance_ids", [])
            if not instance_ids:
                logger.error("Lambda provision failed: {d}", d=data)
                return None

            instance = GpuInstance(
                id=instance_ids[0],
                provider="lambda",
                gpu_type=self.gpu_type,
                gpu_count=gpu_count,
                status="pending",
                started_at=time.time(),
            )
            self._active_instances[instance.id] = instance
            return instance

        except Exception:
            logger.exception("Lambda provision error")
            return None

    async def _terminate_lambda(self, instance: GpuInstance) -> bool:
        api_key = os.environ.get("LAMBDA_API_KEY", "")
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://cloud.lambdalabs.com/api/v1/instance-operations/terminate",
                    json={"instance_ids": [instance.id]},
                    headers={"Authorization": f"Bearer {api_key}"},
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as resp:
                    await resp.json()
            instance.status = "stopped"
            self._active_instances.pop(instance.id, None)
            return True
        except Exception:
            logger.exception("Lambda terminate failed")
            return False
