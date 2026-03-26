from os import environ
from azure.monitor.opentelemetry.exporter import AzureMonitorTraceExporter
from dotenv import load_dotenv
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

load_dotenv()
environ.setdefault("LANGSMITH_OTEL_ENABLED", "true")
environ.setdefault("LANGSMITH_TRACING", "false")
environ.setdefault("LANGSMITH_OTEL_ONLY", "true")

exporter = AzureMonitorTraceExporter(
    connection_string=environ["APPLICATION_INSIGHTS_CONNECTION_STRING"],
)

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(exporter))
trace.set_tracer_provider(provider)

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

# Pass agent_id as metadata — LangChain's OTEL integration forwards
# metadata keys starting with "gen_ai." as span attributes.
response = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather in sf"}]},
    config={"metadata": {"gen_ai.agent.id": "demo-bot-lc-otel"}},
)
response["messages"][-1].pretty_print()
