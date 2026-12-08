import numpy as np

from .quality_measure import QualityMeasure


class LSD(QualityMeasure):
    """
    Measure of Log-Spectral Distance.
    """
    #TODO: write test

    NAME = "LSD"

    def __init__(self, L=256, k_low=0, k_high:int = None,
                 return_LoT=False):
        """
        Args:
            L:          Frame length.
            k_low:      Frequency lower bound.
            k_high:     (optional) frequency upper bound.
            return_LoT: Floor value to avoid DIV by small numbers.
        """
        super().__init__(LSD.NAME)

        self.return_LoT = return_LoT
        self.L = L

        #--- Initialization of parameters
        self.L_         = L // 2                                                        # overlap to previous frame
        self.Lplus      = L // 2                                                        # overlap to successive frame
        self.Nw         = L + self.L_ + self.Lplus                                      # Window length
        self.window     = np.hamming(self.Nw)                                           # blackman(Nw, 'periodic')	#hann(Nw, 'periodic')
        self.N_FFT      = int(2**(np.ceil(np.log2(self.Nw)+1)) )                        # Number of frequency bins for FFT computation (i.e., FFT length 1024)
        self.k_low      = k_low                                                         # Lower frequency bin for UB LSD computation (i.e., 256 => 4kHz)
        self.k_high     = k_high or self.N_FFT // 2 + 1                               # Upper frequency bin for UB LSD computation (i.e., 448 => 7kHz)
        self.LSD_low    = 5                                                             # Lower LSD bound (dB) for percentage of outliers
        self.LSD_up    	= 10                                                            # Upper LSD bound (dB) for percentage of outliers

    def measure(self, sample:np.ndarray, reference=None, aux:any = None):
        """
        TODO
        """
        #--- Prep speech files
        ref_file    = reference                                              #Reference speech file
        ref_file    = np.concatenate([np.zeros(self.L_), ref_file, np.zeros(self.Lplus)])
        N_f_ref     = int(np.floor((len(ref_file)-self.L_-self.Lplus)/self.L))                     #Number of reference speech frames
        mod_file    = sample                                                 #Modified speech file
        mod_file    = np.concatenate([np.zeros(self.L_), mod_file, np.zeros(self.Lplus)])
        N_f_mod     = int(np.floor((len(mod_file)-self.L_-self.Lplus)/self.L))                     #Number of modified speech frames

        try:
            assert (N_f_ref == N_f_mod)
        except:
            raise IOError('Reference and modified speech files have different lengths!')

        #--- Initialization of UB LSD measure
        lsd         = np.zeros(N_f_ref)              #Framewise UB log-spectral distortion measure
        vad         = np.zeros(N_f_ref)
        s_thres     = np.mean(ref_file**2 / 10)

        #--- Compute UB LSD
        offset = 0
        for idx in range(N_f_ref):

            if np.mean(ref_file[offset:offset+self.Nw]**2) < s_thres:
                vad[idx] = 0
            else:
                vad[idx] = 1

            P_ref       = np.abs(np.fft.rfft(ref_file[offset:offset+self.Nw]*self.window, n=self.N_FFT, axis=0))**2	#Reference power spectrum (using a window function to avoid spectral leakage effects)
            P_mod       = np.abs(np.fft.rfft(mod_file[offset:offset+self.Nw]*self.window, n=self.N_FFT, axis=0))**2	#Modified power spectrum (using a window function to avoid spectral leakage effects)
            lsd[idx]	= np.sqrt( np.sum((10 * np.log10((P_ref[self.k_low:self.k_high] + np.finfo(np.float32).eps) / (P_mod[self.k_low:self.k_high] + np.finfo(np.float32).eps)))**2) / (self.k_high - self.k_low))
            offset	    = offset + self.L

        mean_lsd = np.sum(lsd[vad==1]) / len(lsd[vad==1])  #Mean UB LSD

        output = {"LSD": mean_lsd}
        if self.return_LoT:
            output["LoT"] = lsd

        return output
