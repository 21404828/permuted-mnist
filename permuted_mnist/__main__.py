import logging


from permuted_mnist.evaluation import evaluate, AgentReportComparison
from permuted_mnist.agent import (
    SVMAgent,
    NystroemSVMAgent,
    RBFSVMAgent,
)

def main():
    reports = []

    for (agent_name, agent) in [
        ("nystroem-svm", NystroemSVMAgent()),
        ("rbf-svm", RBFSVMAgent()),
        ("svm", SVMAgent()),
    ]:
        report = evaluate(
            agent,
            n_tasks=1,
            agent_name=agent_name,
            seed=42
        )

        reports.append(report)

    comparison = AgentReportComparison(*reports)

    print(str(comparison))


if __name__ == "__main__":
    logging.basicConfig(level="DEBUG")

    main()
