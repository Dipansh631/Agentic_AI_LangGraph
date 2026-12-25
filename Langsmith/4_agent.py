import json
import os

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
import requests
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_react_agent, AgentExecutor
from dotenv import load_dotenv

load_dotenv()

search_tool = DuckDuckGoSearchRun()

@tool
def get_weather_data(city: str) -> str:
  """
  This function fetches the current weather data for a given city
  """
  api_key = os.getenv("WEATHERSTACK_API_KEY")
  if not api_key:
    return "Weather service is not configured. Set WEATHERSTACK_API_KEY."

  try:
    response = requests.get(
      "https://api.weatherstack.com/current",
      params={"access_key": api_key, "query": city},
      timeout=10,
    )
    response.raise_for_status()
  except requests.RequestException as exc:
    return f"Unable to fetch weather data: {exc}"

  return json.dumps(response.json())

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0,
    timeout=60,
    max_retries=1,
)

# Step 2: Use a local ReAct prompt so the script does not depend on LangSmith Hub
prompt = PromptTemplate.from_template(
    """Answer the user's question using tools when needed.

You have access to the following tools:
{tools}

Use this exact format:
Question: the input question
Thought: explain what to do next
Action: one of [{tool_names}]
Action Input: the input for the action
Observation: the action result
... repeat Thought/Action/Action Input/Observation as needed
Thought: I now know the final answer
Final Answer: the final response

Question: {input}
Thought:{agent_scratchpad}"""
)

# Step 3: Create the ReAct agent manually with the pulled prompt
agent = create_react_agent(
    llm=llm,
    tools=[search_tool, get_weather_data],
    prompt=prompt
)

# Step 4: Wrap it with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather_data],
    verbose=False,
    max_iterations=5,
    handle_parsing_errors=True,
)

# What is the release date of Dhadak 2?
# What is the current temp of gurgaon
# Identify the birthplace city of Kalpana Chawla (search) and give its current temperature.

if __name__ == "__main__":
  if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY is not set")

  # Step 5: Invoke
  response = agent_executor.invoke({"input": "What is the current temp of gurgaon"})
  print(response["output"])