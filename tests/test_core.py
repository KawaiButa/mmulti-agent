"""
Tests for Multi-Agent Framework core functionality
"""
import asyncio
import pytest
from pathlib import Path

from agent import Agent, AgentConfig, Message
from model_adapter import ModelConfig, ModelManager
from orchestrator import Orchestrator, OrchestratorConfig
from sandbox_executor import SandboxExecutor, CommandConfig

class TestAgent(Agent):
    """Test agent implementation"""
    async def handle_message(self, message):
        return {"echo": message.content}

@pytest.fixture
async def orchestrator():
    """Create test orchestrator instance"""
    config = OrchestratorConfig(
        workspace_path=Path("./test_workspace"),
        max_agents=2
    )
    orchestrator = Orchestrator(config)
    yield orchestrator
    await orchestrator.stop()

@pytest.fixture
async def model_manager():
    """Create test model manager instance"""
    manager = ModelManager()
    yield manager
    await manager.unload_model()

@pytest.fixture
def sandbox():
    """Create test sandbox executor instance"""
    return SandboxExecutor()

@pytest.mark.asyncio
async def test_agent_registration(orchestrator):
    """Test agent registration and messaging"""
    # Register test agent
    config = AgentConfig(name="test_agent", model_config={})
    agent_id = await orchestrator.register_agent(config)
    
    assert agent_id in orchestrator.agents
    assert orchestrator.metrics.active_agents == 0  # Not started yet
    
    # Start orchestrator
    await orchestrator.start()
    assert orchestrator.metrics.active_agents == 1
    
    # Send test message
    message = Message(
        sender="test",
        receiver="test_agent",
        content={"test": "hello"}
    )
    await orchestrator.send_message(message)
    
    # Wait for processing
    await asyncio.sleep(1)
    assert orchestrator.metrics.messages_processed == 1

@pytest.mark.asyncio
async def test_model_switching(model_manager):
    """Test model hot-swapping"""
    # Start with mock model
    mock_config = ModelConfig(
        model_type="mock",
        model_path="mock_model",
        model_config={}
    )
    await model_manager.load_model(mock_config)
    
    # Switch to different model
    new_config = ModelConfig(
        model_type="mock",
        model_path="mock_model_2",
        model_config={}
    )
    await model_manager.switch_model(new_config)
    
    assert model_manager.current_config.model_path == "mock_model_2"

@pytest.mark.asyncio
async def test_sandbox_execution(sandbox):
    """Test safe command execution"""
    config = CommandConfig(
        command="python -c 'print(\"test\")'",
        working_dir=".",
        timeout=5
    )
    
    result = await sandbox.execute(config)
    assert result.exit_code == 0
    assert "test" in result.output

@pytest.mark.asyncio
async def test_system_metrics(orchestrator):
    """Test system monitoring"""
    await orchestrator.start()
    
    # Register few agents
    for i in range(2):
        config = AgentConfig(name=f"agent_{i}", model_config={})
        await orchestrator.register_agent(config)
    
    # Let monitoring run
    await asyncio.sleep(2)
    
    metrics = orchestrator.system_metrics
    assert metrics.active_agents == 2
    assert metrics.system_uptime > 0
