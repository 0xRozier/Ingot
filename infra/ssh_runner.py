"""
SSH Runner — executes commands on remote GPU instances.

Handles file transfer, remote command execution, and log streaming.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import paramiko
from loguru import logger

from infra.gpu_provider import GpuInstance


class SshRunner:
    """Execute commands and transfer files over SSH."""

    def __init__(self, instance: GpuInstance, key_path: str | None = None) -> None:
        self.instance = instance
        self.key_path = key_path or os.environ.get(
            "SSH_KEY_PATH",
            str(Path.home() / ".ssh" / "id_ed25519"),
        )
        self._client: paramiko.SSHClient | None = None

    def connect(self) -> None:
        if not self.instance.ip:
            raise ConnectionError(f"Instance {self.instance.id} has no IP")

        self._client = paramiko.SSHClient()
        self._client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self._client.connect(
            hostname=self.instance.ip,
            port=self.instance.ssh_port,
            username="root",
            key_filename=self.key_path,
            timeout=30,
        )
        logger.info(
            "SSH connected to {ip}:{port}",
            ip=self.instance.ip,
            port=self.instance.ssh_port,
        )

    def close(self) -> None:
        if self._client:
            self._client.close()
            self._client = None

    def run(self, command: str, timeout: float = 3600) -> tuple[int, str, str]:
        """
        Run a command and return (exit_code, stdout, stderr).
        """
        if not self._client:
            raise ConnectionError("Not connected")

        _, stdout, stderr = self._client.exec_command(command, timeout=int(timeout))
        exit_code = stdout.channel.recv_exit_status()
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        return exit_code, out, err

    async def run_async(self, command: str, timeout: float = 3600) -> tuple[int, str, str]:
        """Async wrapper around run()."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.run, command, timeout)

    def upload(self, local_path: str | Path, remote_path: str) -> None:
        """Upload a file or directory to the remote instance."""
        if not self._client:
            raise ConnectionError("Not connected")

        sftp = self._client.open_sftp()
        local = Path(local_path)

        if local.is_file():
            self._ensure_remote_dir(sftp, str(Path(remote_path).parent))
            sftp.put(str(local), remote_path)
            logger.debug("Uploaded {l} -> {r}", l=local, r=remote_path)
        elif local.is_dir():
            self._upload_dir(sftp, local, remote_path)
        else:
            raise FileNotFoundError(f"Local path not found: {local}")

        sftp.close()

    def download(self, remote_path: str, local_path: str | Path) -> None:
        """Download a file from the remote instance."""
        if not self._client:
            raise ConnectionError("Not connected")

        sftp = self._client.open_sftp()
        local = Path(local_path)
        local.parent.mkdir(parents=True, exist_ok=True)
        sftp.get(remote_path, str(local))
        sftp.close()
        logger.debug("Downloaded {r} -> {l}", r=remote_path, l=local)

    def _upload_dir(self, sftp: paramiko.SFTPClient, local: Path, remote: str) -> None:
        self._ensure_remote_dir(sftp, remote)
        for item in local.iterdir():
            remote_item = f"{remote}/{item.name}"
            if item.is_dir():
                self._upload_dir(sftp, item, remote_item)
            else:
                sftp.put(str(item), remote_item)

    @staticmethod
    def _ensure_remote_dir(sftp: paramiko.SFTPClient, path: str) -> None:
        dirs_to_create = []
        current = path
        while current and current != "/":
            try:
                sftp.stat(current)
                break
            except FileNotFoundError:
                dirs_to_create.append(current)
                current = str(Path(current).parent)
        for d in reversed(dirs_to_create):
            sftp.mkdir(d)
