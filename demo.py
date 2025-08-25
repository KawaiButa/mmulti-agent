"""
Demo Application for Multi-Agent Framework

Demonstrates end-to-end functionality with two agents:
1. Editor Agent: Creates Python scripts using ML model
2. Runner Agent: Executes scripts safely in sandbox

Features demonstrated:
- Agent registration and configuration
- Model loading and switching
- Safe command execution
- Message routing
- System monitoring
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Dict, Any, Optional

from loguru import logger
from pydantic import BaseModel

from agent import Agent, AgentConfig, Message
from model_adapter import ModelConfig, ModelManager
from orchestrator import Orchestrator, OrchestratorConfig
from sandbox_executor import CommandConfig, SandboxExecutor

class EditorAgent(Agent):
    """
    Agent that generates Python code using ML models
    
    Features:
    - Code generation using different ML models
    - Model hot-swapping
    - Input validation and security checks
    """
    
    async def handle_message(self, message: Message) -> Optional[Dict[str, Any]]:
        """Handle code generation requests"""
        content = message.content
        if "task" not in content:
            return {"error": "No task specified"}
            
        task = content["task"]
        logger.info(f"Editor received task: {task}")
        
        try:
            # Get model manager from orchestrator
            model_manager = self.orchestrator.model_managers.get(self.name)
            if not model_manager:
                return {"error": "No model configured"}
                
            # Generate code using model
            code = await model_manager.inference(task)
            
            # Save code to workspace
            file_path = Path(self.config.workspace) / "generated_code.py"
            file_path.write_text(code)
            
            return {
                "status": "success",
                "file_path": str(file_path),
                "code": code
            }
            
        except Exception as e:
            logger.error(f"Error generating code: {str(e)}")
            return {"error": str(e)}

class RunnerAgent(Agent):
    """
    Agent that safely executes Python code in sandbox
    
    Features:
    - Secure code execution in Docker containers
    - Resource limiting and monitoring
    - Execution result validation
    """
    
    async def handle_message(self, message: Message) -> Optional[Dict[str, Any]]:
        """Handle code execution requests"""
        content = message.content
        if "file_path" not in content:
            return {"error": "No file path specified"}
            
        file_path = content["file_path"]
        logger.info(f"Runner received file to execute: {file_path}")
        
        try:
            # Create execution config
            config = CommandConfig(
                command=f"python {file_path}",
                working_dir=str(Path(file_path).parent),
                timeout=30
            )
            
            # Execute in sandbox
            result = await self.orchestrator.sandbox_executor.execute(config)
            
            return {
                "status": "success" if result.exit_code == 0 else "error",
                "output": result.output,
                "error": result.error,
                "execution_time": (
                    result.end_time - result.start_time
                ).total_seconds()
            }
            
        except Exception as e:
            logger.error(f"Error executing code: {str(e)}")
            return {"error": str(e)}

async def run_demo():
    """Run end-to-end demo of multi-agent system"""
    
    # Configure and start orchestrator
    config = OrchestratorConfig(
        workspace_path=Path("./workspace"),
        enable_monitoring=True
    )
    orchestrator = Orchestrator(config)
    
    try:
        # Register editor agent with CodeT5 model
        editor_config = AgentConfig(
            name="editor",
            model_config={
                "type": "code_generation",
                "temperature": 0.7
            }
        )
        editor_model_config = ModelConfig(
            model_type="huggingface",
            model_path="Salesforce/codet5-small",
            model_config={"max_length": 512}
        )
        await orchestrator.register_agent(editor_config, editor_model_config)
        
        # Register runner agent
        runner_config = AgentConfig(
            name="runner",
            model_config={
                "type": "command_validation",
                "safety_checks": True
            }
        )
        await orchestrator.register_agent(runner_config)
        
        # Start orchestrator
        await orchestrator.start()
        logger.info("System initialized successfully")
        
        # Demo 1: Generate and run "Hello World" script
        message = Message(
            sender="user",
            receiver="editor",
            content={"task": "Create a Python script that prints 'Hello World'"}
        )
        await orchestrator.send_message(message)
        await asyncio.sleep(5)  # Wait for processing
        
        # Demo 2: Switch editor model to GPT-2 and generate another script
        new_model_config = ModelConfig(
            model_type="huggingface",
            model_path="microsoft/CodeGPT-small-py",
            model_config={"max_length": 512}
        )
        await orchestrator.model_managers["editor"].switch_model(new_model_config)
        
        message = Message(
            sender="user",
            receiver="editor",
            content={
                "task": "Create a Python script that calculates fibonacci numbers"
            }
        )
        await orchestrator.send_message(message)
        await asyncio.sleep(5)  # Wait for processing
        
        # Show system metrics
        logger.info(f"Final system metrics: {orchestrator.system_metrics.json()}")
        
    finally:
        # Cleanup
        await orchestrator.stop()
        logger.info("Demo completed successfully")

if __name__ == "__main__":
    # Configure logging
    logger.add(
        "demo.log",
        rotation="500 MB",
        retention="10 days",
        level="INFO"
    )
    
    # Run demo
    asyncio.run(run_demo())
