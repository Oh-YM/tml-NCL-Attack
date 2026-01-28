from .mifgsm import MIFGSM

class DIFGSM(MIFGSM):
    def __init__(self, fusion, **kwargs):
        super().__init__(fusion, **kwargs)
        self.use_di = True # DI 켜기