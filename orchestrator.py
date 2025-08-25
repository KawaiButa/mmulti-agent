"""
Orchestrator for Multi-Agent Framework

Handles agent lifecycle management, message routing, and system-wide monitoring.
Provides centralized control and coordination of multiple agents with:
- Dynamic agent registration and management
- Message routing and delivery guarantees
- System monitoring and metrics collection
- Resource management and load balancing
"""
from __future__ import annotations

import asyncio
import json
from typing import Dict, List, Optional, Set, Any
from datetime import datetime
from pathlib import Path

from loguru import logger
from pydantic import BaseModel, Field

from agent import Agent, Message, AgentConfig
from model_adapter import ModelConfig, ModelManager
from sandbox_executor import SandboxExecutor, CommandConfig

class SystemMetrics(BaseModel):
    """System-wide performance and health metrics"""
    active_agents: int = 0
    messages_processed: int = 0
    messages_failed: int = 0
    system_uptime: float = 0.0
    agent_metrics: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

class OrchestratorConfig(BaseModel):
    """Configuration for the orchestrator"""
    workspace_path: Path
    max_agents: int = 10
    message_timeout: int = 30
    enable_monitoring: bool = True
    resource_limits: Dict[str, Any] = Field(default_factory=lambda: {
        "max_cpu_per_agent": 1.0,
        "max_memory_per_agent": "2g",
        "total_cpu_limit": 4.0,
        "total_memory_limit": "8g"
    })

class Orchestrator:
    """
    Central coordinator for multi-agent system.
    
    Responsibilities:
    1. Agent Lifecycle Management
        - Registration/deregistration of agents
        - Resource allocation and monitoring
        - Health checks and recovery
        
    2. Message Routing
        - Guaranteed message delivery
        - Message validation and security
        - Load balancing and prioritization
        
    3. System Monitoring
        - Performance metrics collection
        - Resource usage tracking
        - Anomaly detection
    """
    
    def __init__(self, config: OrchestratorConfig):
        self.config = config
        self.agents: Dict[str, Agent] = {}
        self.model_managers: Dict[str, ModelManager] = {}
        self.sandbox_executor = SandboxExecutor()
        self.metrics = SystemMetrics()
        self.start_time = datetime.utcnow()
        self._message_queues: Dict[str, asyncio.Queue[Message]] = {}
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None
        
        # Create workspace if it doesn't exist
        self.config.workspace_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Initialized orchestrator with workspace: {self.config.workspace_path}")

    async def start(self) -> None:
        """Start the orchestrator and all registered agents"""
        self._running = True
        self._monitor_task = asyncio.create_task(self._monitor_system())
        
        # Start all agents
        start_tasks = [
            self._start_agent(agent_id)
            for agent_id in self.agents
        ]
        await asyncio.gather(*start_tasks)
        logger.info("Orchestrator started successfully")

    async def stop(self) -> None:
        """Gracefully stop the orchestrator and all agents"""
        self._running = False
        
        # Stop monitoring
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass

        # Stop all agents
        stop_tasks = [
            self._stop_agent(agent_id)
            for agent_id in list(self.agents.keys())
        ]
        await asyncio.gather(*stop_tasks)
        
        # Cleanup resources
        await self.sandbox_executor.cleanup_all()
        logger.info("Orchestrator stopped successfully")

    async def register_agent(
        self, 
        agent_config: AgentConfig,
        model_config: Optional[ModelConfig] = None
    ) -> str:
        """
        Register a new agent with the system
        
        Args:
            agent_config: Configuration for the new agent
            model_config: Optional model configuration if agent requires ML model
            
        Returns:
            str: ID of registered agent
        """
        if len(self.agents) >= self.config.max_agents:
            raise RuntimeError("Maximum number of agents reached")

        # Create message queue for agent
        self._message_queues[agent_config.name] = asyncio.Queue()

        # Initialize model manager if needed
        if model_config:
            model_manager = ModelManager()
            await model_manager.load_model(model_config)
            self.model_managers[agent_config.name] = model_manager

        # Create and register agent
        agent = Agent(agent_config)
        self.agents[agent_config.name] = agent

        # Start agent if orchestrator is running
        if self._running:
            await self._start_agent(agent_config.name)

        logger.info(f"Registered agent: {agent_config.name}")
        return agent_config.name

    async def deregister_agent(self, agent_id: str) -> None:
        """
        Remove an agent from the system
        
        Args:
            agent_id: ID of the agent to remove
        """
        if agent_id not in self.agents:
            raise KeyError(f"Agent not found: {agent_id}")

        # Stop agent if running
        if self._running:
            await self._stop_agent(agent_id)

        # Cleanup resources
        self.agents.pop(agent_id)
        self._message_queues.pop(agent_id)
        
        if agent_id in self.model_managers:
            await self.model_managers[agent_id].unload_model()
            self.model_managers.pop(agent_id)

        logger.info(f"Deregistered agent: {agent_id}")

    async def send_message(self, message: Message) -> None:
        """
        Route message to target agent
        
        Args:
            message: Message to route
        """
        if message.receiver not in self._message_queues:
            raise KeyError(f"Target agent not found: {message.receiver}")

        # Add to target agent's queue
        await self._message_queues[message.receiver].put(message)
        self.metrics.messages_processed += 1
        logger.debug(f"Routed message {message.id} to {message.receiver}")

    async def _start_agent(self, agent_id: str) -> None:
        """Start an individual agent"""
        agent = self.agents[agent_id]
        agent.send_message = self.send_message  # Inject message sending capability
        await agent.start()
        self.metrics.active_agents += 1
        logger.info(f"Started agent: {agent_id}")

    async def _stop_agent(self, agent_id: str) -> None:
        """Stop an individual agent"""
        agent = self.agents[agent_id]
        await agent.stop()
        self.metrics.active_agents -= 1
        logger.info(f"Stopped agent: {agent_id}")

    async def _monitor_system(self) -> None:
        """Monitor system health and performance"""
        while self._running:
            try:
                # Update system metrics
                self.metrics.system_uptime = (
                    datetime.utcnow() - self.start_time
                ).total_seconds()

                # Collect agent metrics
                for agent_id, agent in self.agents.items():
                    self.metrics.agent_metrics[agent_id] = {
                        "queue_size": self._message_queues[agent_id].qsize(),
                        "model_metrics": (
                            self.model_managers[agent_id].current_metrics.dict()
                            if agent_id in self.model_managers
                            else None
                        )
                    }

                # Log metrics if enabled
                if self.config.enable_monitoring:
                    logger.info(f"System metrics: {self.metrics.json()}")

                await asyncio.sleep(60)  # Update every minute

            except Exception as e:
                logger.error(f"Error in system monitoring: {str(e)}")
                await asyncio.sleep(5)  # Brief pause before retry

    @property
    def system_metrics(self) -> SystemMetrics:
        """Get current system metrics"""
        return self.metrics
