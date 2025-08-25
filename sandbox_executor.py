"""
Sandbox Executor for safe command execution in isolated Docker containers.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

import docker
from docker.models.containers import Container
from loguru import logger
from pydantic import BaseModel, Field

class CommandConfig(BaseModel):
    """Configuration for command execution"""
    command: str
    working_dir: str
    env_vars: Dict[str, str] = Field(default_factory=dict)
    timeout: int = 300  # 5 minutes default timeout
    resource_limits: Dict[str, Any] = Field(default_factory=lambda: {
        "cpu_quota": 100000,  # 100% of one CPU core
        "memory": "1g",
        "pids_limit": 100,
    })

class ExecutionResult(BaseModel):
    """Result of command execution"""
    command: str
    exit_code: int
    output: str
    error: Optional[str] = None
    start_time: datetime
    end_time: datetime
    container_id: str

class SandboxExecutor:
    """
    Manages safe command execution in isolated Docker containers
    
    Features:
    - Command whitelisting
    - Resource limits enforcement
    - Workspace isolation
    - Execution logging
    """

    # Whitelist of allowed commands and their permitted arguments
    COMMAND_WHITELIST = {
        "python": r"^python3?\s+[-\w./]+\.py(\s+[-\w./]+)*$",
        "pip": r"^pip\s+install\s+[-\w./>=<]+(\s+[-\w./>=<]+)*$",
        "ls": r"^ls(\s+-[la]+)?(\s+[-\w./]+)?$",
        "cat": r"^cat\s+[-\w./]+$",
    }

    def __init__(self, base_image: str = "python:3.10-slim"):
        self.client = docker.from_env()
        self.base_image = base_image
        self.active_containers: Dict[str, Container] = {}
        
        # Ensure base image is available
        try:
            self.client.images.pull(base_image)
            logger.info(f"Successfully pulled base image: {base_image}")
        except Exception as e:
            logger.error(f"Failed to pull base image: {str(e)}")
            raise

    async def validate_command(self, command: str) -> bool:
        """
        Validate command against whitelist
        
        Args:
            command: Command string to validate
            
        Returns:
            bool: True if command is allowed, False otherwise
        """
        import re
        
        # Extract base command
        base_cmd = command.split()[0]
        
        if base_cmd not in self.COMMAND_WHITELIST:
            logger.warning(f"Command not in whitelist: {base_cmd}")
            return False
            
        # Check command pattern
        pattern = self.COMMAND_WHITELIST[base_cmd]
        if not re.match(pattern, command):
            logger.warning(f"Command pattern not allowed: {command}")
            return False
            
        return True

    async def create_container(self, config: CommandConfig) -> Container:
        """
        Create a new container with specified configuration
        
        Args:
            config: Container configuration
            
        Returns:
            Container: Created Docker container
        """
        # Prepare host config with resource limits
        host_config = self.client.api.create_host_config(
            cpu_quota=config.resource_limits["cpu_quota"],
            memory=config.resource_limits["memory"],
            pids_limit=config.resource_limits["pids_limit"],
            # Mount workspace directory
            binds={
                str(Path(config.working_dir).resolve()): {
                    'bind': '/workspace',
                    'mode': 'rw'
                }
            }
        )

        # Create container
        container = self.client.containers.create(
            image=self.base_image,
            command=["sleep", "infinity"],  # Keep container running
            working_dir="/workspace",
            environment=config.env_vars,
            host_config=host_config,
            detach=True,
        )
        
        logger.info(f"Created container: {container.id[:12]}")
        return container

    async def execute(self, config: CommandConfig) -> ExecutionResult:
        """
        Execute command in sandbox container
        
        Args:
            config: Command execution configuration
            
        Returns:
            ExecutionResult: Result of command execution
        """
        if not await self.validate_command(config.command):
            raise ValueError(f"Command not allowed: {config.command}")

        start_time = datetime.utcnow()
        container = None
        
        try:
            # Create and start container
            container = await self.create_container(config)
            container.start()
            self.active_containers[container.id] = container

            # Execute command
            exec_id = self.client.api.exec_create(
                container.id,
                config.command,
                working_dir="/workspace"
            )
            
            # Run with timeout
            output = await asyncio.wait_for(
                self._run_exec(exec_id["Id"]),
                timeout=config.timeout
            )

            # Get exit code
            exec_info = self.client.api.exec_inspect(exec_id["Id"])
            exit_code = exec_info["ExitCode"]

            end_time = datetime.utcnow()
            
            return ExecutionResult(
                command=config.command,
                exit_code=exit_code,
                output=output,
                error=None if exit_code == 0 else output,
                start_time=start_time,
                end_time=end_time,
                container_id=container.id
            )

        except asyncio.TimeoutError:
            logger.error(f"Command execution timed out: {config.command}")
            return ExecutionResult(
                command=config.command,
                exit_code=-1,
                output="",
                error="Execution timed out",
                start_time=start_time,
                end_time=datetime.utcnow(),
                container_id=container.id if container else ""
            )

        except Exception as e:
            logger.error(f"Error executing command: {str(e)}")
            return ExecutionResult(
                command=config.command,
                exit_code=-1,
                output="",
                error=str(e),
                start_time=start_time,
                end_time=datetime.utcnow(),
                container_id=container.id if container else ""
            )

        finally:
            # Cleanup container
            if container:
                await self.cleanup_container(container.id)

    async def _run_exec(self, exec_id: str) -> str:
        """Run exec instance and return output"""
        output = self.client.api.exec_start(exec_id)
        return output.decode('utf-8')

    async def cleanup_container(self, container_id: str) -> None:
        """Clean up a container by ID"""
        try:
            container = self.active_containers.pop(container_id, None)
            if container:
                container.stop(timeout=1)
                container.remove(force=True)
                logger.info(f"Cleaned up container: {container_id[:12]}")
        except Exception as e:
            logger.error(f"Error cleaning up container {container_id[:12]}: {str(e)}")

    async def cleanup_all(self) -> None:
        """Clean up all active containers"""
        for container_id in list(self.active_containers.keys()):
            await self.cleanup_container(container_id)

    def __del__(self):
        """Ensure cleanup on deletion"""
        for container in self.active_containers.values():
            try:
                container.stop(timeout=1)
                container.remove(force=True)
            except:
                pass
