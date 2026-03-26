import asyncio
import json
from os import environ
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from azure.identity import DefaultAzureCredential
from langchain_azure_ai.callbacks.tracers import AzureAIOpenTelemetryTracer

load_dotenv()
tracer = AzureAIOpenTelemetryTracer(
	#project_endpoint=environ["AZURE_AI_PROJECT_ENDPOINT"],
	#credential=DefaultAzureCredential(),
    connection_string=environ["APPLICATION_INSIGHTS_CONNECTION_STRING"],
	name="langchain-tracing",
	agent_id="demo-bot-lc-foundry",
	trace_all_langgraph_nodes=True,
)

model = init_chat_model(
    "azure_openai:gpt-5.4-mini",
    azure_deployment=environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
)

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
).with_config({"callbacks": [tracer]})

# Run the agent
response = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather in sf"}]}
)
response["messages"][-1].pretty_print()