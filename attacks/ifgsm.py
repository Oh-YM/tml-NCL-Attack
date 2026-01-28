from .mifgsm import MIFGSM

class IFGSM(MIFGSM):
    def __init__(self, fusion, **kwargs):
        super().__init__(fusion, **kwargs)
        self.decay = 0.0 # 모멘텀 끔