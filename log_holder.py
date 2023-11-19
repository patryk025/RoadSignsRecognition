class LogHolder:
    def __init__(self):
        self.logs = []

    def add_log(self, log):
        self.logs.append(log)

    def get_logs_as_str(self):
        return '\n'.join(self.logs)
    
    def remove_n_last_lines(self, n):
        self.logs = self.logs[:-n]
    
    def clear(self):
        self.logs = []

    def __str__(self):
        return self.get_logs_as_str()