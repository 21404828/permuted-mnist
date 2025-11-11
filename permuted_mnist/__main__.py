from typing import (
    Optional
)

import logging
import os
import argparse

import numpy as np

from permuted_mnist.env import DataLoader, Env
from permuted_mnist.evaluation import evaluate, AgentReportComparison, metric
from permuted_mnist.agent import (
    SVMAgent,
    NystroemSVMAgent,
    RBFSVMAgent,
    KNNAgent,
    NystroemSVMKNNAgent,
    DevAgent,
    BoostingAgent,
    LittleBoyAgent
)

from submissions.buzz_eclair.agent import Agent as BuzzEclairAgent
from submissions.fat_man.agent import Agent as FatManAgent
# from submissions.little_boy.agent import Agent as LittleBoyAgent

logger = logging.getLogger(__file__)

def make_agent(agent_name: Optional[str] = None):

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
            raise ValueError(f"Unknown agent '{agent_name}'")
        
    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--debug", default=False,
                        required=False, action="store_true", dest="debug")

    subparsers = parser.add_subparsers(dest="command")

    predict_subparser = subparsers.add_parser("predict")
    sample_subparser = subparsers.add_parser("sample")
    evaluate_subparser = subparsers.add_parser("evaluate")

    predict_subparser.add_argument(
        "--file", 
        help="Image file (or directory with some image files) to classify, defaults to current working directory",
        default=os.getcwd()
    )
    predict_subparser.add_argument(
        "--agent", 
        help="Agent to use, default to the current dev agent"
    )

    evaluate_subparser.add_argument(
        "--agent", help="Agent to use, default to the current dev agent")
    evaluate_subparser.add_argument(
        "-n", help="Number of iterations to run, defaults to 1", type=int, default=1)
    evaluate_subparser.add_argument(
        "--seed", help="Random seed to use, defaults to None", type=int)

    sample_subparser.add_argument(
        "--dir", 
        help="Directory in which to extract the sample, defaults to current working directory",
        default=os.getcwd()
    )
    sample_subparser.add_argument(
        "-n", 
        help="Number of sample to extract, defaults to 1", 
        type=int, 
        default=1
    )

    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level="DEBUG")
    else:
        logging.basicConfig(level="INFO", filename=".permuted_mnist.log")

    if args.command == "sample":
        dir: str = args.dir
        n: int = args.n

        data = DataLoader()
        data.save(dir, n)

    elif args.command == "predict":
        file: str = args.file
        agent_name: Optional[str] = args.agent

        data = DataLoader()
        files, X_test, y_test = data.load(file)

        try:
            agent = make_agent(agent_name)
        except ValueError as error:
            print(str(error))
            exit(1)

        train_env = Env(1, permute_labels=False, permute_pixels=False)
        train_task = next(train_env)

        logger.info(f"Training agent '{agent_name}'")
        agent.train(train_task.X_train, train_task.y_train)
        logger.debug(f"Trained agent accuracy : {metric(agent.predict(train_task.X_test), train_task.y_test)}")

        for file, image, label in zip(files, X_test, y_test):
            print(f"{file} : {str(label)} predicted as {str(agent.predict(np.array([image]))[0])}")

    elif args.command == "evaluate":
        agent_name: Optional[str] = args.agent
        n: int = args.n
        seed: Optional[int] = args.seed

        try:
            agent = make_agent(agent_name)
        except ValueError as error:
            print(str(error))
            exit(1)

        report = evaluate(
            agent,
            n_tasks=n,
            agent_name=agent_name or "dev",
            seed=seed
        )

        print(str(report))

    elif args.command:
        parser.print_help()
        exit(1)
    else:
        parser.print_help()
