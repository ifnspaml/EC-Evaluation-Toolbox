from .aecmos_measure import AECMOS
from .deltaSNR_measure import DELTA_SNR
from .dnsmos_measure import DNSMOS
from .ERLE_measure import TUBS_ERLE
from .LSD_measure import LSD
from .pesq_measure import PESQ
# from .LPS_measure import LPS

from .metric_wrapper import Metric_Wrapper
from .blackbox_sep import BB_Separation
from .restore_length import RestoreLength

metric_by_name = {
    m.NAME: m for m in [AECMOS, DNSMOS, DELTA_SNR, TUBS_ERLE, LSD, PESQ] #, LPS
}

# optional packages (outside of current standard installer)
try:
    from .LPS_measure import LPS
    metric_by_name[LPS.NAME] = LPS
except ImportError as err:
    print(f"LPS could not be initialized: {err}")