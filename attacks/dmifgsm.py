from .mifgsm import MIFGSM

class DMIFGSM(MIFGSM):
    def __init__(self, fusion, **kwargs):
        super().__init__(fusion, **kwargs)
        self.use_di = True # DI 켜기
        self.decay = 1.0   # Momentum 켜기