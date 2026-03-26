from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.knowledge.source.pdf_knowledge_source import PDFKnowledgeSource
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai.knowledge.source.txt_file_knowledge_source import TXTKnowledgeSource

from ic.tools import (
    YFinanceExtractionTool,
    MetricsCalculatorTool,
    OutputGeneratorTool,
    DataTransformTool,
)

# Define knowledge sources for each agent
data_extractor_skills = [
    TXTKnowledgeSource(file_paths=["skills/data_extractor/SKILL.md"]),
]

data_transformer_skills = [
    TXTKnowledgeSource(file_paths=["skills/data_transformer/SKILL.md"]),
]

metrics_analyst_skills = [
    TXTKnowledgeSource(file_paths=["skills/metrics_analyst/SKILL.md"]),
]

reporting_analyst_skills = [
    TXTKnowledgeSource(file_paths=["skills/reporting_analyst/SKILL.md"]),
]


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
            knowledge_sources=data_extractor_skills,
        )

    @agent
    def data_transformer(self) -> Agent:
        return Agent(
            config=self.agents_config["data_transformer"],  # type: ignore[index]
            tools=[DataTransformTool()],
            verbose=True,
            knowledge_sources=data_transformer_skills,
        )

    @agent
    def metrics_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["metrics_analyst"],  # type: ignore[index]
            tools=[MetricsCalculatorTool(), OutputGeneratorTool()],
            verbose=True,
            knowledge_sources=metrics_analyst_skills,
        )

    @agent
    def reporting_analyst(self) -> Agent:
        return Agent(
            config=self.agents_config["reporting_analyst"],  # type: ignore[index]
            verbose=True,
            knowledge_sources=reporting_analyst_skills,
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
