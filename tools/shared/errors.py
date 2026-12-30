class Stop(SystemExit):
    def __init__(self, message):
        super().__init__("Stopped: " + message)
