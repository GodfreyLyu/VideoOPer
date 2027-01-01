import subprocess
import threading

import numpy as np

from shared.errors import Stop
from vision.apple_vision import SOURCE, read_descriptions, vision_program


def start_vision(what, width, height):
    """Starts Apple Vision, which reads raw RGB frames from a pipe until the pipe is closed."""
    command = [vision_program(SOURCE), what, "--raw", f"{width}x{height}"]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


class VisionPipe:
    def __init__(self, what, size):
        self.process = start_vision(what, *size)
        self.output = []
        self.reader = threading.Thread(target=self.read_output)
        self.reader.start()
        self.count = 0

    def __enter__(self):
        return self

    def __exit__(self, *error):
        if self.process.poll() is None:
            self.process.kill()
            self.close_input()
            self.process.wait()
        self.reader.join()

    def read_output(self):
        with self.process.stdout as output:
            self.output.append(output.read())

    def close_input(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass

    def send(self, frame):
        try:
            self.process.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
        except BrokenPipeError as error:
            raise Stop("Apple Vision stopped before it had all frames") from error
        self.count += 1

    def descriptions(self):
        self.close_input()
        self.reader.join()
        self.process.wait()
        return read_descriptions(self.output[0], self.count)


def describe_frames(what, frames):
    with VisionPipe(what, (frames.shape[2], frames.shape[1])) as pipe:
        for frame in frames:
            pipe.send(frame)
        return pipe.descriptions()
