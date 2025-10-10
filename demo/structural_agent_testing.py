
from sklearn.linear_model import LogisticRegression

from permuted_mnist.agent import Agent as AgentProtocol, make_sklearn_agent

Agent = make_sklearn_agent(LogisticRegression())

def main():
    assert issubclass(Agent, AgentProtocol)

if __name__ == "__main__":
    main()