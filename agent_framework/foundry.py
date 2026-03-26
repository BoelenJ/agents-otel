import asyncio
from os import environ
from typing import Annotated

from agent_framework import Agent, tool
from agent_framework.azure import AzureAIClient, AzureOpenAIChatClient
from azure.ai.projects.aio import AIProjectClient
from azure.identity import AzureCliCredential
from azure.identity.aio import AzureCliCredential as AsyncAzureCliCredential
from dotenv import load_dotenv
from pydantic import Field

load_dotenv()


@tool(approval_mode="never_require")
def get_weather(
    city: Annotated[str, Field(description="The city to get the weather for.")],
) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


async def main() -> None:
    # Use AzureAIClient to configure tracing via the Foundry project's
    # connected Application Insights resource — no connection string needed.
    async with (
        AsyncAzureCliCredential() as credential,
        AIProjectClient(
            endpoint=environ["AZURE_AI_PROJECT_ENDPOINT"],
            credential=credential,
        ) as project_client,
        AzureAIClient(project_client=project_client) as ai_client,
    ):
        await ai_client.configure_azure_monitor(enable_live_metrics=True)

    # The chat client for the agent itself.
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
        id="demo-bot-af-foundry",
    )

    result = await agent.run("What is the weather in sf?")
    print(f"Agent: {result}")


if __name__ == "__main__":
    asyncio.run(main())
