from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent

from ic.tools import (
    YFinanceExtractionTool,
    MetricsCalculatorTool,
    OutputGeneratorTool,
    DataTransformTool,
)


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
    def data_transformer(self) -> Agent:
        return Agent(
            config=self.agents_config["data_transformer"],  # type: ignore[index]
            tools=[DataTransformTool()],
            verbose=True,
        )

    @agent
    def metrics_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["metrics_analyst"],  # type: ignore[index]
            tools=[MetricsCalculatorTool(), OutputGeneratorTool()],
            verbose=True,
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["reporting_analyst"],  # type: ignore[index]
            verbose=True,
        )

    @task
    def extract_market_data(self) -> Task:
        return Task(
            config=self.tasks_config["extract_market_data"],  # type: ignore[index]
        )

    @task
    def transform_data(self) -> Task:
        return Task(
            config=self.tasks_config["transform_data"],  # type: ignore[index]
            context=[self.extract_market_data()],
        )

    @task
    def calculate_metrics(self) -> Task:
        return Task(
            config=self.tasks_config["calculate_metrics"],  # type: ignore[index]
            context=[self.transform_data()],
        )

    @task
    def generate_outputs(self) -> Task:
        return Task(
            config=self.tasks_config["generate_outputs"],  # type: ignore[index]
            context=[self.calculate_metrics()],
        )

    @task
    def reporting_task(self) -> Task:
        return Task(
            config=self.tasks_config["reporting_task"],  # type: ignore[index]
            output_file="report.md",
            context=[self.generate_outputs()],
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
