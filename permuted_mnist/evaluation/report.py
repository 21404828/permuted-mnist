from typing import (
    List,
    Self
)

import os

import numpy as np
from pydantic import BaseModel


class TaskReport(BaseModel):
    accuracy: float
    train_time: float
    predict_time: float
    max_memory_usage: float


class AgentReport(BaseModel):
    name: str

    task_reports: List[TaskReport]

    @property
    def mean_accuracy(self):
        return np.mean([report.accuracy for report in self.task_reports])

    @property
    def std_accuracy(self):
        return np.std([report.accuracy for report in self.task_reports])

    @property
    def min_accuracy(self):
        return np.min([report.accuracy for report in self.task_reports])

    @property
    def max_accuracy(self):
        return np.max([report.accuracy for report in self.task_reports])

    @property
    def mean_train_time(self):
        return np.mean([report.train_time for report in self.task_reports])

    @property
    def mean_predict_time(self):
        return np.mean([report.predict_time for report in self.task_reports])

    @property
    def total_time(self):
        return np.sum([report.train_time + report.predict_time for report in self.task_reports])

    @property
    def max_memory_usage(self):
        return np.max([report.max_memory_usage for report in self.task_reports])

    @classmethod
    def load(cls, name: str) -> Self:
        with open(os.path.join(".cache", f"{name}.json"), "r") as file_pipe:
            return cls.model_validate_json(file_pipe.read())

    def save(self):
        os.makedirs(".cache", exist_ok=True)
        
        with open(os.path.join(".cache", f"{self.name}.json"), "w") as file_pipe:
            return file_pipe.write(self.model_dump_json())
        
    def __str__(self) -> str:
        return (
            f"{'Agent':<20} {'Mean Acc':<12} {'Std Acc':<12} {'Min Acc':<12} {'Max Acc':<12} {'Total Time':<12} {'Max Memory Usage':<12}"
            f"\n{'-'*80}"
            "\n"
            f"{self.name:<20} "
            f"{self.mean_accuracy:<12.2%} "
            f"{self.std_accuracy:<12.2%} "
            f"{self.min_accuracy:<12.2%} "
            f"{self.max_accuracy:<12.2%} "
            f"{self.total_time:<12.2f}s "
            f"{self.max_memory_usage:<12.2f}MB"
        )

class AgentReportComparison():

    reports: List[AgentReport]

    def __init__(self, *reports: AgentReport):
        self.reports = list(reports)

    @property
    def best(self) -> AgentReport:
        return max(self.reports, key=lambda report: report.mean_accuracy)

    @property
    def worst(self) -> AgentReport:
        return min(self.reports, key=lambda report: report.mean_accuracy)

    def __str__(self) -> str:
        comparison = (
            f"\n{'='*80}"
            "\nPERFORMANCE COMPARISON"
            f"\n{'='*80}"
            f"\n{'Agent':<20} {'Mean Acc':<12} {'Std Acc':<12} {'Min Acc':<12} {'Max Acc':<12} {'Total Time':<12}"
            f"\n{'-'*80}"
        )

        for report in self.reports:
            comparison += (
                "\n"
                f"{report.name:<20} "
                f"{report.mean_accuracy:<12.2%} "
                f"{report.std_accuracy:<12.2%} "
                f"{report.min_accuracy:<12.2%} "
                f"{report.max_accuracy:<12.2%} "
                f"{report.total_time:<12.2f}s"
            )

        comparison += (
            f"\n{'='*80}"
            "\nCONCLUSION"
            f"\n{'='*80}"
            f"\nBest performer: {self.best.name} with {self.best.mean_accuracy:.2%} mean accuracy"
            f"\nWorst performer: {self.worst.name} with {self.worst.mean_accuracy:.2%} mean accuracy"
            "\n"
        )

        return comparison

