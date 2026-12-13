from src.model import MSCAMamba


class Dil8(MSCAMamba):
    def __init__(self, **kwargs):
        super().__init__(dilations=(1, 2, 4, 8), **kwargs)
