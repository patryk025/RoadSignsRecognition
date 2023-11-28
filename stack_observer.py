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

class AudioPlayerStackObserver(Observer):
    def __init__(self, audio_player):
        self.audio_player = audio_player

        self.audio_queue = []

        self.timeout = 30 # seconds

    def update(self, stack):
        sign_code = stack.peek().get('class_name').split(' - ')[0]
        self.audio_play(self.audio_player.get_audio_base64(sign_code))