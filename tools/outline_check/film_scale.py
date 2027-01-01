from dataclasses import dataclass

USUAL_WIDTH = 720


@dataclass(frozen=True)
class FilmScale:
    width: int

    @property
    def factor(self):
        return self.width / USUAL_WIDTH

    def length(self, pixels):
        return max(1, round(pixels * self.factor))

    def area(self, pixels):
        return pixels * self.factor**2

    def brush_size(self, reach):
        size = 2 * round(reach * self.factor) + 1
        return size, size
