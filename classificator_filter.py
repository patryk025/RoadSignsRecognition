class ClassificatorFilter:
    class Detection:
        def __init__(self):
            self.position_history = []
            self.size_history = []
            self.class_history = []
            self.last_frame_no = 0

        def update(self, position, size, class_name, frame_no):
            self.position_history.append(position)
            self.size_history.append(size)
            self.class_history.append(class_name)
            self.last_frame_no = frame_no
            
    def __init__(self, frames_to_confirm=2, frames_to_discard=5):
        self.frames_to_confirm = frames_to_confirm
        self.frames_to_discard = frames_to_discard
        self.confirmed_detections = []
        self.unconfirmed_detections = []

    def filter(self, detections, frame_no):
        for detection in detections:
            x_min, y_min, x_max, y_max = detection.xmin, detection.ymin, detection.xmax, detection.ymax

            x_center = (x_min + x_max) / 2
            y_center = (y_min + y_max) / 2

            width = x_max - x_min
            height = y_max - y_min
            
            position = (x_center, y_center)
            size = (width, height)

            matched_detection = self._match_detection(detection)
            if matched_detection:
                matched_detection.update(position, size, detection.class_name, frame_no)
            else:
                new_detection = self.Detection()
                new_detection.update(position, size, detection.class_name, frame_no)
                self.unconfirmed_detections.append(new_detection)

        self._update_detections(frame_no)

        return [det for det in self.confirmed_detections if det.last_frame_no >= frame_no - self.frames_to_discard]

    def _update_detections(self, frame_no):
        self._confirm_detections(frame_no)
        self._discard_detections(frame_no)

    def _confirm_detections(self, frame_no):
        confirmed_this_round = []

        for detection in self.unconfirmed_detections:
            if len(detection.position_history) >= self.frames_to_confirm and \
            detection.last_frame_no == frame_no:
                self.confirmed_detections.append(detection)
                confirmed_this_round.append(detection)

        for detection in confirmed_this_round:
            self.unconfirmed_detections.remove(detection)

    def _discard_detections(self, frame_no):
        self.confirmed_detections = [detection for detection in self.confirmed_detections if \
                                    frame_no - detection.last_frame_no < self.frames_to_discard]

    def _match_detection(self, detection):
        x_min, y_min, x_max, y_max = detection.xmin, detection.ymin, detection.xmax, detection.ymax

        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2

        width = x_max - x_min
        height = y_max - y_min

        distances = []

        size_uncertainty = 5 # px

        for detection in self.confirmed_detections:
            x_min, y_min, x_max, y_max = detection.xmin, detection.ymin, detection.xmax, detection.ymax
            x_center2 = (x_min + x_max) / 2
            y_center2 = (y_min + y_max) / 2

            width2 = x_max - x_min
            height2 = y_max - y_min

            if width - size_uncertainty < width2 < width + size_uncertainty and height - size_uncertainty < height2 < height + size_uncertainty:
                distances.append(((x_center - x_center2) ** 2 + (y_center - y_center2) ** 2) ** 0.5, detection)
        
        if len(distances) == 0:
            return None
        else:
            return min(distances)[1]