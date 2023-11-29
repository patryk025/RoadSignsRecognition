from pydub import AudioSegment
from virtual_file import VirtualFile
import base64
import asyncio
import time

class AudioPlayer:
    def __init__(self, audio_component):
        self.audio_path = "voice_messages/"

        self.sign_codes_bindings = {
            "D-4a": {
                "audio_path": [ "droga bez przejazdu.mp3" ]
            },
            "D-3": {
                "audio_path": [ "droga jednokierunkowa.mp3" ]
            },
            "D-1": {
                "audio_path": [ "droga z pierwszeństwem.mp3" ]
            },
            "B-27": {
                "audio_path": [ "koniec zakazu wyprzedzania.mp3" ]
            },
            "C-5": {
                "audio_path": [ "nakaz jazdy prosto.mp3" ]
            },
            "C-3": {
                "audio_path": [ "nakaz skrętu w lewo.mp3" ]
            },
            "C-4": {
                "audio_path": [ "nakaz skrętu w lewo.mp3" ]
            },
            "C-1": {
                "audio_path": [ "nakaz skrętu w prawo.mp3" ]
            },
            "C-2": {
                "audio_path": [ "nakaz skrętu w prawo.mp3" ]
            },
            "B-33": {
                "audio_path": [
                    "ograniczenie prędkości.mp3",
                    {
                        "5": "5.mp3",
                        "10": "10.mp3",
                        "15": "15.mp3",
                        "20": "20.mp3",
                        "30": "30.mp3",
                        "40": "40.mp3",
                        "50": "50.mp3",
                        "60": "60.mp3",
                        "70": "70.mp3",
                        "80": "80.mp3",
                        "90": "90.mp3",
                        "100": "100.mp3",
                        "110": "110.mp3",
                        "120": "120.mp3"
                    },
                    "kilometrów na godzinę.mp3",
                ]
            },
            "D-6": {
                "audio_path": [ "przejście dla pieszych.mp3" ]
            },
            "A-7": {
                "audio_path": [ "ustąp pierwszeństwa.mp3" ]
            },
            "A-17": {
                "audio_path": [ "uwaga, dzieci.mp3" ]
            },
            "T-27": {
                "audio_path": [ "uwaga, dzieci.mp3" ] # przejście dla pieszych uczęszczane przez dzieci
            },
            "A-9": {
                "audio_path": [ "uwaga, przejazd kolejowy.mp3" ]
            },
            "A-10": {
                "audio_path": [ "uwaga, przejazd kolejowy.mp3" ]
            },
            "A-15": {
                "audio_path": [ "uwaga, ryzyko poślizgu.mp3" ]
            },
            "A-12a": {
                "audio_path": [
                    "uwaga, zwęzenie jezdni.mp3",
                    "obustronne.mp3"
                ]
            },
            "A-12b": {
                "audio_path": [
                    "uwaga, zwęzenie jezdni.mp3",
                    "prawostronne.mp3"
                ]
            },
            "A-12c": {
                "audio_path": [
                    "uwaga, zwęzenie jezdni.mp3",
                    "lewostronne.mp3"
                ]
            },
            "B-35": {
                "audio_path": [ "zakaz postoju.mp3" ]
            },
            "B-36": {
                "audio_path": [ "zakaz zatrzymywania.mp3" ]
            },
            "B-2": {
                "audio_path": [ "zakaz wjazdu.mp3" ]
            },
            "B-25": {
                "audio_path": [ "zakaz wyprzedzania.mp3" ]
            },
            "B-20": {
                "audio_path": [ "zatrzymaj się, znak stop.mp3" ]
            }
        }

        self.audio_queue = []

        self.timeout = 30 # seconds

        self.audio_cache = {}

        self.play_async_task = None

        self.audio_component = audio_component

        self.audio_added_times = {}

        self.last_time_played = time.time()

        self.last_length = 0

    def play(self, sign_code):
        if sign_code in self.audio_added_times:
            if time.time() - self.audio_added_times[sign_code] < self.timeout: # no more in 30 seconds
                return
            
        self.audio_added_times[sign_code] = time.time()

        if not sign_code in self.audio_cache:
            combined_audio = self.get_audio_for_sign(sign_code)
            self.audio_cache[sign_code] = {}
            self.audio_cache[sign_code]['length'] = self.get_audio_length(combined_audio)
            self.audio_cache[sign_code]['audio'] = self.get_audio_base64(combined_audio)

        self.audio_queue.append(self.audio_cache[sign_code])

        self.play_next_from_queue()

    # adapted from https://discuss.streamlit.io/t/how-to-play-an-audio-file-automatically-generated-using-text-to-speech-in-streamlit/33201/2
    def audio_play(self, audio_base64):
        print("injecting audio")
        self.audio_component.write(
            "",
            unsafe_allow_html=True,
        )
        md = f"""
            <audio id="audio-player" controls autoplay="true" style="visibility: hidden;">
                <source src="data:audio/mp3;base64,{audio_base64}" type="audio/mp3">
            </audio>
            <script>
                console.log("playing audio");
                document.getElementById('audio-player').load();
                document.getElementById('audio-player').play();
            </script>
            """
        self.audio_component.write(
            md,
            unsafe_allow_html=True,
        )

    def play_next_from_queue(self):
        print(f"{len(self.audio_queue) > 0} {time.time() - self.last_time_played} {self.last_length}")
        if len(self.audio_queue) > 0 and time.time() - self.last_time_played > 1 + self.last_length:
            audio = self.audio_queue.pop(0)
            self.last_length = audio['length']
            self.audio_play(audio['audio'])
            self.last_time_played = time.time()

    def get_audio_for_sign(self, sign_code):
        paths = self.parse_sign_code(sign_code)
        combined_audio = self.combine_audio(paths)
        return combined_audio

    def parse_sign_code(self, sign_code):
        parts = sign_code.split("_")
        base_code = parts[0]
        additional = parts[1] if len(parts) > 1 else None

        audio_paths = self.sign_codes_bindings.get(base_code, {}).get("audio_path", "")
        
        paths = []

        for path in audio_paths:
            if isinstance(path, dict):
                if additional and additional in path:
                    paths.append(self.audio_path + path[additional])
            elif isinstance(path, str):
                paths.append(self.audio_path + path)

        return paths
    
    def get_audio_base64(self, combined_audio):

        virtual_file = VirtualFile()
        combined_audio.export(virtual_file, format="mp3")

        encoded_audio = base64.b64encode(virtual_file.data).decode('utf-8')

        return encoded_audio

    def combine_audio(self, paths):
        combined = AudioSegment.empty()
        for path in paths:
            audio = AudioSegment.from_file(path)
            combined += audio
        return combined
    
    def get_audio_length(self, combined_audio):
        return combined_audio.duration_seconds
