from .fgsm import FGSM
from .ifgsm import IFGSM
from .mifgsm import MIFGSM
from .pgd import PGD
from .difgsm import DIFGSM
from .dmifgsm import DMIFGSM
from .vmifgsm import VMIFGSM
from .gra import GRA
from .pgn import PGN
from .ncs import NCS
from .ops import OPS
from .bsr import BSR
from .decowa import DeCowA
from .sia import SIA
from .l2t import L2T
from .cwa import CWA
from .smer import SMER
# from .tpa import TPA

# 문자열로 클래스 매핑 (main.py에서 쓰기 좋게)
ATTACK_ZOO = {
    'FGSM': FGSM,
    'I-FGSM': IFGSM,
    'MI-FGSM': MIFGSM,
    'PGD': PGD,
    'DI-FGSM': DIFGSM,
    'DMI-FGSM': DMIFGSM,
    'VMI-FGSM': VMIFGSM,
    'GRA': GRA,
    'PGN': PGN,
    'NCS': NCS,
    'OPS': OPS,
    'BSR': BSR,
    'DeCowA': DeCowA,
    'SIA': SIA,
    'L2T': L2T,
    'CWA': CWA,
    'SMER': SMER,
    # 'TPA': TPA,
}