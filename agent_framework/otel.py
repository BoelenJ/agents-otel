import asyncio
from os import environ
from typing import Annotated

from agent_framework import Agent, tool
from agent_framework.azure import AzureOpenAIChatClient
from agent_framework.observability import configure_otel_providers
from azure.identity import AzureCliCredential
from azure.monitor.opentelemetry.exporter import AzureMonitorTraceExporter
from dotenv import load_dotenv
from pydantic import Field

load_dotenv()

configure_otel_providers(
    exporters=[
        AzureMonitorTraceExporter(
            connection_string=environ["APPLICATION_INSIGHTS_CONNECTION_STRING"],
        ),
    ],
    enable_sensitive_data=True,
)


@tool(approval_mode="never_require")
def get_weather(
    city: Annotated[str, Field(description="The city to get the weather for.")],
) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


async def main() -> None:
    client = AzureOpenAIChatClient(
        endpoint=environ["AZURE_OPENAI_ENDPOINT"],
        deployment_name=environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
        credential=AzureCliCredential(),
    )

    agent = Agent(
        client=client,
        name="WeatherAgent",
        instructions="You are a helpful assistant.",
        tools=[get_weather],
        id="demo-botaf-otel",
    )

    result = await agent.run("What is the weather in sf?")
    print(f"Agent: {result}")


if __name__ == "__main__":
    asyncio.run(main())
