class StackObserver:
    def __init__(self, writeDebug):
        self.writeDebug = writeDebug

    def update(self, stack):
        self.writeDebug(f'Model prediction:\n')
        self.writeDebug(stack.print())