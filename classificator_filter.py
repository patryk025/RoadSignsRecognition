class ClassificatorFilter:
    def __init__(self, frames_to_confirm=2, frames_to_discard=5):
        self.confirmed_detections = []
        self.unconfirmed_detections = []

    def filter(self, classificator_output):
        
        pass

    def find_nearest_detection(self, detection, detections):
        x_min, y_min, x_max, y_max = detection.xmin, detection.ymin, detection.xmax, detection.ymax

        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2

        width = x_max - x_min
        height = y_max - y_min

        distances = []

        size_uncertainty = 5 # px

        for detection in detections:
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