import cv2
from collections import deque
import time

class VideoEngineSingletonMeta(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            instance = super().__call__(*args, **kwargs)
            cls._instances[cls] = instance
        
        return cls._instances[cls]

class VideoEngine(metaclass=VideoEngineSingletonMeta):
    def __init__(self, recognizer):
        self.recognizer = recognizer

    def process_frame(self, frame):
        detections, frame = self.recognizer.recognize(image=frame)
        self.recognizer.show_video_frame(frame)

    def update_skip_rate(self):
        ratio = self.current_processing_time / self.frame_time_limit

        if ratio < 1:
            self.frame_skip_rate = 0
        else:
            self.frame_skip_rate = min(int(ratio), self.fps - 1)

    def should_skip_frame(self):
        return self.frame_no % self.frame_skip_rate != 0
    
    def print_video_statistics(
        self,
        mean_frame_time, 
        max_frame_time, 
        min_frame_time, 
        current_fps, 
        average_fps,
        one_percent_low, 
        point_one_percent_low
    ):
        print_text = f"""Video statistics:
    Using {"CPU" if self.recognizer.device == "cpu" else "GPU"}
    Video FPS: {round(self.fps,2)}
    Frame: {self.frame_no}/{self.frame_count} ({round(self.frame_no/self.frame_count*100,2)}%)
    Skipped frames: {self.skipped_frames} ({round(self.skipped_frames/self.frame_count*100,2)}%)
    Mean frame processing time: {round(mean_frame_time*1000,2)} ms
    Max frame processing time: {round(max_frame_time*1000,2)} ms
    Min frame processing time: {round(min_frame_time*1000,2)} ms
    Is FPS capped: {self.capped_fps}
    Frame skip rate: {self.frame_skip_rate}
    Current processing FPS: {round(current_fps,2)}
    Average FPS: {round(average_fps,2)}
    1% low: {round(one_percent_low,2)} FPS
    0.1% low: {round(point_one_percent_low,2)} FPS
    {round(average_fps/self.fps,2)}x real time
    """
        self.recognizer.statistics.text(print_text)

    def calculate_stats(self, frame_time):
        if frame_time < 1/self.fps: # cap frame time
            frame_time = 1/self.fps

        self.frame_times.append(frame_time)
        
        max_frames = 5000

        if len(self.frame_times) > max_frames:
            self.frame_times = self.frame_times[-max_frames:]

        mean_frame_time = sum(self.frame_times) / len(self.frame_times)
        max_frame_time = max(self.frame_times)
        min_frame_time = min(self.frame_times)
        try:
            current_fps = 1 / frame_time
            average_fps = 1 / mean_frame_time
        except ZeroDivisionError:
            current_fps = 0
            average_fps = 0

        sorted_frame_times = sorted(self.frame_times)
        one_percent_probes = sorted_frame_times[-int(len(sorted_frame_times) * 0.01):]
        point_one_percent_probes = sorted_frame_times[-int(len(sorted_frame_times) * 0.001):]

        try:
            one_percent_low = 1 / (sum(one_percent_probes) / len(one_percent_probes))
        except ZeroDivisionError:
            one_percent_low = 0

        try:
            point_one_percent_low = 1 / (sum(point_one_percent_probes) / len(point_one_percent_probes))
        except ZeroDivisionError:
            point_one_percent_low = 0

        return mean_frame_time, max_frame_time, min_frame_time, current_fps, average_fps, one_percent_low, point_one_percent_low
    
    def hold_your_horses(self, frame_time):
        if frame_time < self.frame_time_limit:
            self.current_processing_time = self.frame_time_limit
            self.capped_fps = True
            time.sleep(self.current_processing_time - frame_time)
        else:
            self.current_processing_time = frame_time

    def try_to_play_audio(self):
        if hasattr(self.recognizer, "audio_stack_observer"):
            if self.recognizer.audio_stack_observer is not None:
                self.recognizer.audio_stack_observer.audio_player.play_next_from_queue()

    def process(self, video_path, manual_frame_skip):
        video_stream = cv2.VideoCapture(video_path)
        self.fps = video_stream.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(video_stream.get(cv2.CAP_PROP_FRAME_COUNT))

        self.frame_times = []

        self.frame_no = 0
        self.frame_time_limit = 1 / self.fps

        self.skipped_frames = 0

        self.frame_processing_times = deque(maxlen=30)
        self.capped_fps = False

        if manual_frame_skip > 0:
            self.frame_skip_rate = manual_frame_skip
        else:
            self.frame_skip_rate = 1

        while video_stream.isOpened():
            start_frame_processing_time = time.time()

            ret, frame = video_stream.read()

            self.frame_no += 1

            if not ret:
                break
            
            self.try_to_play_audio()

            if self.should_skip_frame():
                self.skipped_frames += 1
                continue
            else:
                self.process_frame(frame)

                end_frame_processing_time = time.time()

                self.frame_processing_time = end_frame_processing_time - start_frame_processing_time

                self.hold_your_horses(self.frame_processing_time)

                if manual_frame_skip == 0:
                    self.update_skip_rate()

                mean_frame_time, max_frame_time, min_frame_time, current_fps, average_fps, one_percent_low, point_one_percent_low = self.calculate_stats(self.frame_processing_time)
                self.print_video_statistics(mean_frame_time, max_frame_time, min_frame_time, current_fps, average_fps, one_percent_low, point_one_percent_low)

        video_stream.release()