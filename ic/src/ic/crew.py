from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent

from ic.tools import YFinanceExtractionTool, DataTransformTool


@CrewBase
class Ic:
    """Financial Data Extraction Crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    @agent
    def data_extractor(self) -> Agent:
        return Agent(
            config=self.agents_config["data_extractor"],  # type: ignore[index]
            tools=[YFinanceExtractionTool()],
            verbose=True,
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["reporting_analyst"],  # type: ignore[index]
            verbose=True,
        )

    @agent
    def data_transformer(self) -> Agent:
        return Agent(
            config=self.agents_config["data_transformer"],  # type: ignore[index]
            tools=[DataTransformTool()],
            verbose=True,
        )

    @task
    def extract_market_data(self) -> Task:
        return Task(
            config=self.tasks_config["extract_market_data"],  # type: ignore[index]
        )

    @task
    def reporting_task(self) -> Task:
        return Task(
            config=self.tasks_config["reporting_task"],  # type: ignore[index]
            output_file="report.md",
        )

    @task
    def transform_data_task(self) -> Task:
        return Task(
            config=self.tasks_config["transform_data"],  # type: ignore[index]
            context=[self.extract_market_data()],
        )

    @crew
    def crew(self) -> Crew:
        """Creates the financial data extraction crew"""
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
