class SinkingStack:
    def __init__(self, capacity):
        self.stack = []
        self.capacity = capacity
        self._observers = []

    def push(self, item):
        if len(self.stack) >= self.capacity:
            self.stack.pop(0)
        self.stack.append(item)
        self.notify()

    def pop(self):
        if self.stack:
            return self.stack.pop()
        
    def peek(self):
        if self.stack:
            try:
                return self.stack[-1]
            except:
                return None
        
    def clear(self):
        self.stack = []

    def subscribe(self, observer):
        self._observers.append(observer)

    def unsubscribe(self, observer):
        self._observers.remove(observer)

    def unsubscribe_all(self):
        self._observers = []

    def notify(self):
        for observer in self._observers:
            observer.update(self)

    def __repr__(self):
        return repr(self.stack)
    
    def print(self):
        table_html = "<table style=\"width: 100%;\">"
        table_html += "<thead>"
        table_html += "<tr>"
        table_html += "<th style=\"text-align: left; width: 15%;\">Obraz</th>"
        table_html += "<th style=\"text-align: left; width: 80%;\">Klasa</th>"
        table_html += "<th style=\"text-align: left; width: 5%;\">Pewność</th>"
        table_html += "</tr>"
        table_html += "</thead>"
        table_html += "<tbody>"
        for item in self.stack:
            table_html += "<tr>"
            table_html += "<td>" + item.image + "</td>"
            table_html += "<td>" + item.class_label + "</td>"
            table_html += "<td>" + str(item.class_confidence) + "</td>"
            table_html += "</tr>"
        table_html += "</tbody>"
        table_html += "</table>"
        return table_html