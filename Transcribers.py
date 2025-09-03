import websockets as ws
from queue import Queue
import speech_recognition as sr
import configs



class Transcriber:
    def __init__(self):
        self.phrase_time = None
        self.data_queue = Queue()
        self.phrase_bytes = bytes
        self.recorder = sr.Recognizer()
        self.recorder.energy_threshold=1000
        self.recorder.dynamic_energy_threshold=False
        self.source = sr.Microphone(sample_rate=16000)




def main():
    pass

if __name__ == "__main__":
    main()

 