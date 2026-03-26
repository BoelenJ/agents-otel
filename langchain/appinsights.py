from os import environ
from azure.monitor.opentelemetry import configure_azure_monitor
from dotenv import load_dotenv
from opentelemetry.instrumentation.langchain import LangchainInstrumentor
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

load_dotenv()

configure_azure_monitor(
    connection_string=environ["APPLICATION_INSIGHTS_CONNECTION_STRING"],
)

LangchainInstrumentor().instrument()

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
)

# No built-in agent_id support in LangchainInstrumentor, but you can pass
# metadata that becomes span attributes via the config.
response = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather in sf"}]},
    config={"metadata": {"gen_ai.agent.id": "demo-bot-lc-appinsights"}},
)
response["messages"][-1].pretty_print()
