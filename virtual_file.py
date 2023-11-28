class VirtualFile:
    def __init__(self, data = None):
        self.data = data
        self.pos = 0

    def append(self, data):
        if self.data is None:
            self.data = data
        else:
            self.data = self.data + data

    def tell(self):
        return self.pos

    def seek(self, pos):
        self.pos = pos

    def read(self, bytes_len = None):
        if bytes_len is None: bytes_len = len(self.data) - self.pos
        buffer = self.data[self.pos : self.pos + bytes_len]
        self.pos = self.pos + bytes_len
        return buffer
        
    def write(self, data):
        self.append(data)

    def save_to(self, path):
        file_hook = open(path, 'wb')
        file_hook.write(self.data)
        file_hook.flush()
        file_hook.close()
    
    # dummy function
    def flush(self):
        pass

    def get_magic(self):
        old_pos = self.tell()
        self.seek(0)
        magic = self.read(4)
        self.seek(old_pos)
        return magic
