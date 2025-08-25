"""
Base Agent Class for Multi-Agent Framework
"""
from __future__ import annotations

import asyncio
import json
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, Optional

from loguru import logger
from pydantic import BaseModel, Field

class Message(BaseModel):
    """Message format for inter-agent communication"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sender: str
    receiver: str
    content: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    reply_to: Optional[str] = None

class AgentConfig(BaseModel):
    """Configuration for an agent"""
    name: str
    model_config: Dict[str, Any]
    resource_limits: Dict[str, Any] = Field(default_factory=lambda: {
        "max_cpu": 1.0,
        "max_memory": "1g",
        "timeout": 300  # 5 minutes
    })

class Agent(ABC):
    """
    Base Agent class that handles message processing and model interaction
    
    Attributes:
        name (str): Unique identifier for the agent
        config (AgentConfig): Agent configuration including model settings
        message_queue (asyncio.Queue): Queue for incoming messages
    """
    
    def __init__(self, config: AgentConfig):
        self.name = config.name
        self.config = config
        self.message_queue: asyncio.Queue[Message] = asyncio.Queue()
        self._running = False
        logger.info(f"Agent {self.name} initialized with config: {config.json()}")
    
    async def start(self):
        """Start the agent's message processing loop"""
        self._running = True
        try:
            await self._process_messages()
        except Exception as e:
            logger.error(f"Agent {self.name} encountered error: {str(e)}")
            raise
    
    async def stop(self):
        """Stop the agent's message processing loop"""
        self._running = False
        logger.info(f"Agent {self.name} stopped")
    
    async def send_message(self, message: Message) -> None:
        """Send a message to another agent via the orchestrator"""
        logger.info(f"Agent {self.name} sending message: {message.json()}")
        # This will be implemented by the orchestrator
        raise NotImplementedError("send_message must be implemented by orchestrator")
    
    async def receive_message(self, message: Message) -> None:
        """Receive a message and add it to the processing queue"""
        await self.message_queue.put(message)
        logger.debug(f"Agent {self.name} queued message: {message.id}")
    
    async def _process_messages(self) -> None:
        """Process messages from the queue"""
        while self._running:
            try:
                message = await self.message_queue.get()
                logger.info(f"Agent {self.name} processing message: {message.id}")
                
                # Process message and get response
                response = await self.handle_message(message)
                
                # If there's a response, send it back
                if response:
                    response_msg = Message(
                        sender=self.name,
                        receiver=message.sender,
                        content=response,
                        reply_to=message.id
                    )
                    await self.send_message(response_msg)
                
                self.message_queue.task_done()
            except Exception as e:
                logger.error(f"Error processing message in agent {self.name}: {str(e)}")
    
    @abstractmethod
    async def handle_message(self, message: Message) -> Optional[Dict[str, Any]]:
        """
        Handle an incoming message. Must be implemented by concrete agent classes.
        
        Args:
            message (Message): The message to process
            
        Returns:
            Optional[Dict[str, Any]]: Response message content if any
        """
        raise NotImplementedError()
    
    def __repr__(self) -> str:
        return f"Agent(name={self.name})"
