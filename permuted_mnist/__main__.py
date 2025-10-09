from typing import (
    Optional
)

import logging
import argparse

from permuted_mnist.evaluation import evaluate, AgentReportComparison
from permuted_mnist.agent import (
    SVMAgent,
    NystroemSVMAgent,
    RBFSVMAgent,
    KNNAgent,
    NystroemSVMKNNAgent,
    DevAgent,
    BoostingAgent
)

from submissions.buzz_eclair.agent import Agent as BuzzEclairAgent
from submissions.fat_man.agent import Agent as FatManAgent
from submissions.little_boy.agent import Agent as LittleBoyAgent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--debug", default=False, required=False, action="store_true", dest="debug")

    subparsers = parser.add_subparsers(dest="command")

    predict_subparser = subparsers.add_parser("predict")
    evaluate_subparser = subparsers.add_parser("evaluate")

    predict_subparser.add_argument("image", help="Image file to classify")
    predict_subparser.add_argument("--agent", help="Agent to use, default to the current dev agent")

    evaluate_subparser.add_argument("--agent", help="Agent to use, default to the current dev agent")
    evaluate_subparser.add_argument("-n", help="Number of iterations to run, defaults to 1", type=int, default=1)
    evaluate_subparser.add_argument("--seed", help="Random seed to use, defaults to None", type=int)

    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level="DEBUG")
    else:
        logging.basicConfig(level="INFO", filename=".permuted_mnist.log")

    if args.command == "predict":
        image_file: str = args.image
        agent_name: Optional[str] = args.agent

        raise NotImplementedError
    
    elif args.command == "evaluate":
        agent_name: Optional[str] = args.agent
        n: int = args.n
        seed: Optional[int] = args.seed

        match agent_name:
            case "svm":
                agent = SVMAgent()
            case "nystroem-svm":
                agent = NystroemSVMAgent()
            case "rbf-svm":
                agent = RBFSVMAgent()
            case "knn":
                agent = KNNAgent()
            case "nystroem-svm-knn":
                agent = NystroemSVMKNNAgent()
            case "boosting":
                agent = BoostingAgent()
            case None:
                agent_name = "dev"
                agent = DevAgent()
            case "buzz-eclair":
                agent = BuzzEclairAgent()
            case "fat-man":
                agent = FatManAgent()
            case "little-boy":
                agent = LittleBoyAgent()
            case _:
                print(f"Unknown agent : '{agent_name}'")
                exit(1)

        report = evaluate(
            agent,
            n_tasks=n,
            agent_name=agent_name,
            seed=seed
        )

        print(str(report))

    elif args.command:
        parser.print_help()
        exit(1)
    else:
        parser.print_help()
