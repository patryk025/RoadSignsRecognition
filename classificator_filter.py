class ClassificatorFilter:
    class Detection:
        def __init__(self):
            self.position_history = []
            self.size_history = []
            self.class_history = []
            self.last_frame_no = 0
            self.confirm_counter = 0

        def update(self, position, class_name, frame_no):
            self.position_history.append(position)
            self.size_history.append({'width': position['xmax'] - position['xmin'], 'height': position['ymax'] - position['ymin']})
            self.class_history.append(class_name)
            self.last_frame_no = frame_no

        def interpolated_position(self, frame_no):
            if len(self.position_history) == 1:
                return self.position_history[0]
            
            last_last_position = self.position_history[-2]
            last_position = self.position_history[-1]
            last_size = self.size_history[-1]

            if self.last_frame_no == frame_no:
                return last_position
            
            # linear interpolation
            x_diff = last_last_position['xmin'] - last_position['xmin']
            y_diff = last_last_position['ymin'] - last_position['ymin']

            x = last_position['xmin'] + x_diff * (frame_no - self.last_frame_no) / (self.last_frame_no - last_last_position['frame_no'])
            y = last_position['ymin'] + y_diff * (frame_no - self.last_frame_no) / (self.last_frame_no - last_last_position['frame_no'])

            return {
                'xmin': x,
                'ymin': y,
                'xmax': x + last_size['width'],
                'ymax': y + last_size['height'],
            }

            
    def __init__(self, frames_to_confirm=2, frames_to_discard=5):
        self.frames_to_confirm = frames_to_confirm
        self.frames_to_discard = frames_to_discard
        self.confirmed_detections = []
        self.unconfirmed_detections = []

    def yolo_position_pack(self, x_min, y_min, x_max, y_max):
        return {
            'x_min': x_min,
            'y_min': y_min,
            'x_max': x_max,
            'y_max': y_max
        }

    def filter(self, detections, frame_no):
        temp_confirmed_detections = []

        for detection in detections.itertuples():
            matched_detection, is_confirmed = self._match_detection(detection)
            if is_confirmed:
                matched_detection.last_frame_no = frame_no
                matched_detection.update(detection.position, detection.class_name, frame_no)
                temp_confirmed_detections.append(matched_detection)
            else:
                if matched_detection is None:
                    new_detection = self.Detection()
                    new_detection.update(self.yolo_position_pack(detection.xmin, detection.ymin, detection.xmax, detection.ymax), detection.class_label, frame_no)
                    self.unconfirmed_detections.append(new_detection)
                else:
                    if matched_detection.last_frame_no - frame_no == 1: # is continuous
                        matched_detection.update(detection.position, detection.class_name, frame_no)
                        matched_detection.confirm_counter += 1
                        matched_detection.last_frame_no = frame_no

                        if matched_detection.confirm_counter >= self.frames_to_confirm:
                            self.confirmed_detections.append(matched_detection)
                            self.unconfirmed_detections.remove(matched_detection)
                    else: # not continuous
                        self.unconfirmed_detections.remove(matched_detection)

        for detection in self.confirmed_detections:
            if detection not in temp_confirmed_detections:
                if detection.last_frame_no - frame_no >= self.frames_to_discard:
                    self.confirmed_detections.remove(detection)

        return [det for det in self.confirmed_detections if det.last_frame_no >= frame_no - self.frames_to_discard]

    def get_detections(self):
        return self.confirmed_detections

    def _find_in_detections(self, detection, detections):
        print(detection)
        x_min, y_min, x_max, y_max = detection.xmin, detection.ymin, detection.xmax, detection.ymax

        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2

        width = x_max - x_min
        height = y_max - y_min

        distances = []

        size_uncertainty = 5 # px
        distance_range = 20 # px

        for detection in detections:
            x_min, y_min, x_max, y_max = detection.position_history[-1]
            x_center2 = (x_min + x_max) / 2
            y_center2 = (y_min + y_max) / 2

            if abs(x_center - x_center2) > distance_range or abs(y_center - y_center2) > distance_range:
                continue

            width2 = x_max - x_min
            height2 = y_max - y_min

            if width - size_uncertainty < width2 < width + size_uncertainty and height - size_uncertainty < height2 < height + size_uncertainty:
                distances.append(((x_center - x_center2) ** 2 + (y_center - y_center2) ** 2) ** 0.5, detection)

        return distances

    def _match_detection(self, detection):
        distances = self._find_in_detections(detection, self.confirmed_detections)
        distances_2 = self._find_in_detections(detection, self.unconfirmed_detections)
        
        # get the closest detection from confirmed and unconfirmed
        if len(distances) == 0 and len(distances_2) == 0:
            return None, None
        elif len(distances) == 0:
            return min(distances_2)[1], False
        elif len(distances_2) == 0:
            return min(distances)[1], True
        else:
            if min(distances)[0] < min(distances_2)[0]:
                return min(distances)[1], True
            else:
                return min(distances_2)[1], False
