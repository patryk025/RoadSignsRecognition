from abc import ABC, abstractmethod
from sinking_stack import SinkingStack

class Observer(ABC):
    @abstractmethod
    def update(self, subject: SinkingStack) -> None:
        pass

class StackObserver(Observer):
    def __init__(self, writeDebug):
        self.writeDebug = writeDebug

    def update(self, stack):
        self.writeDebug(f'Model prediction:\n')
        self.writeDebug(stack.print())
