/*                                                           02.Feb.2010 v3.5
  ===========================================================================

  FILTER.C
  ~~~~~~~~

  Description:
  ~~~~~~~~~~~~

  Test program to process a given fil by one of the possible filter
  characteristic available in the STL. Multiple filterings (as
  available in firdemo.c and pcmdemo.c) can be obtained by piping
  (cascading) several runs of this program. Asynchronous tandeming
  simulation is available for some types of filter; delay of the input
  file or skipping samples from the input file is also available with
  the async operation.

  Usage:
  ~~~~~~
  $ filter [-options] Flt_type InpFile OutFile
           [BlockSize [1stBlock [NoOfBlocks]]]

  where:
  flt_type: 	is the filter type (see list below)
  InpFile       is the name of the file to be processed;
  OutFile       is the name with the processed data;
  BlockSize     is the block size, in number of samples
  1stBlock      is the number of the first block of the input file
                to be processed;
  NoOfBlocks    is the number of blocks to be processed, starting on
                block "1stBlock"

  Options:
  -mod .......... uses the modified IRS characteristic instead of the
                  "regular" one.
  -down ......... filtering is downsample (for HQ2, HQ3, FLAT, IFLAT, and PCM)
  -up ........... filtering is upsample (for HQ2, HQ3, FLAT, IFLAT, and PCM)
  -async ........ asynchronization operation (disables -down) \n"))
  -delay d ...... number of samples to delay the input signal for
                  asynchronous tandeming simulation. For d>0, null
                  samples are inserted in the begining of the file,
                  d<0 causes samples to be dropped. Default is d=0.
  -q ............ quiet processing (no progress flag)

  Valid filter specifications:
  Flt_type Description
   IRS8     (regular) IRS weighting with factor 1:1 at 8kHz
   IRS16    (regular or modified) IRS weighting with factor 1:1 at 16kHz
   IRS48    (modified) IRS weighting with factor 1:1 at 48kHz
   HIRS16   Half-tilt IRS weighting for data sampled at 16kHz, factor 1:1
   TIRS     IRS weighting with TIA coefficients, sf=8kHz, factor 1:1
   DSM      Delta-SM filtering characteristic, 1:1
   PSO      Psophometric wheighting filter, 1:1
   HQ2      FIR (High quality) low-pass with factor 1:2 (up) or 2:1 (down)
   HQ3      FIR (High quality) low-pass with factor 1:3 (up) or 3:1 (down)
   FLAT     Linear-phase pass-band with factor 1:2 (up) or 2:1 (down)
   FLAT1    Linear-phase pass-band with factor 1:1 (no rate change)
   PCM      Standard IIR PCM quality factor 1:2 (up) or 2:1 (down)
   PCM1     Standard PCM quality with factor 1:1 at 16 kHz
   GSM1     GSM Mobile station input response w/ factor 1:1 at 16 kHz
   P341     Send-part weighting of ITU-T Rec.P.341 (Wideband telephones)
   DC       Direct-form DC-removal IIR filter (factor 1:1)
   IFLAT    Flat IIR low-pass with factor 1:3 (up) or 3:1 (down) using a
            cascade structure
   5KBP     50-5000 Hz Flat bandpass FIR filter for fs=16kHz, 1:1
   100_5KBP	100-5000 Hz Flat bandpass FIR filter for fs=16kHz, 1:1
   14KBP	50-14000 Hz Flat bandpass FIR filter for fs=32kHz, 1:1
   20KBP	20-20000 Hz Flat bandpass FIR filter for fs=48kHz, 1:1 (non-linear phase in HP-design)
   LP1p5	low-pass filter with cut-off frequency 1.5kHz for fs=48kHz, 1:1
   LP35		low-pass filter with cut-off frequency 3.5kHz for fs=48kHz, 1:1
   LP7		low-pass filter with cut-off frequency 7kHz for fs=48kHz, 1:1
   LP10		low-pass filter with cut-off frequency 10kHz for fs=48kHz, 1:1
 // FILTER_12k48k_HW
   LP12		low-pass filter with cut-off frequency 12kHz for fs=48kHz, 1:1
 //  FILTER_12k48k_HW
   LP14		low-pass filter with cut-off frequency 14kHz for fs=48kHz, 1:1
   LP20		low-pass filter with cut-off frequency 20kHz for fs=48kHz, 1:1
   RXIRS8   Receive-side Modified IRS weighting with factor 1:1 at 8kHz
   RXIRS16  Receive-side Modified IRS weighting with factor 1:1 at 16kHz


  Testing:
  ~~~~~~~~
  HPUX 10.20 gcc 2.95.2 (master)
  Dec/Ultrix 4.3 cc
  MSDOS Borland tcc++ 1.0, gcc 2.6.3/DJGPP
  Win95 gcc/Cygnus egcs.2.91.57
  SunOs 4.1 cc

  Original author:
  ~~~~~~~~~~~~~~~~
  Simao Ferraz de Campos Neto
  CPqD - Telebras                       Tel:    +55-192-39-6637
  Rod. Mogi Mirim - Campinas Km. 118,5  Fax:    +55-192-39-2179
  13.088-061 - Campinas - SP - Brazil   E-mail: simao@cpqd.ansp.br

  History:
  ~~~~~~~~
  30.Apr.1994 v1.0  Release of 1st version <tdsimao@venus.cpqd.ansp.br>
  23.Sep.1994 v2.0  Updated to accomodate changes in the name of the name and
                    splitting of module in several files, for ease of expansion.
  12.Oct.1994 v2.1  Added US-TIA IRS coefficients @ 8kHz and half-tilt IRS
                    @16kHz. <simao>
  01.Jul.1995 v2.2  Added ITU-T P.341 send mask characteristic, cascade-form
                    IIR 3:1/1:3 filter, direct-form DC-removal filter, and
                    asynchronization operation <simao@ctd.comsat.com>
  16.May.1997 v2.3  Added 50-5000 Hz band pass filter for signals sampled at
                    16 kHz, necessary for the wideband qualification tests
                    and added extension of the HQ band-pass filter to have
                    a 1:1 rate operation. Also changed the way some filter
                    type options are printed (rate change, mod.IRS,
                    FIR/IIR/...).
  02.Jan.1999 v3.0  - Added option to delay or skip samples in output file
                      when the -async option is used. This is to
                      improve the asynchronization between input and
                      output files, in particular for the wideband case
                      when the IFLAT filter type is used. <simao>
                    - Corrected a bug to flag an error when modified
                      IRS is selected for 8 kHz sampling rate (filter
                      not available!). <simao>
                    - Found a memory leakage problem which happens for
                      downsampling operation by a factor of 3 when the
                      block size is not a multiple of 3, and fixed
                      using ceil() in the 4 places where the output
                      buffer size is calculated <simao>
  02.Jul.1999 v3.1  - Added GSM mobile station 16 kHz input high-pass
                      FIR filter 16 1:1 characteristic, after Kyrill
                      Fisher (DT/Berkom) (used in the ETSI AMR tests).
                      <simao>
  12.Jul.2000 v3.2  - Updated display_usage() for missing option.
                    - Added hook to prevent selection of an FIR filter
                      with downsampling *and* block size N=1. In this
                      case, there is a bug in fir_downsampling_kernel()
          [in fir-lib.c] that causes the output file to be
                      one sample long. Until the function is
                      corrected, this operation is disabled in this
                      program <simao>.

   10.Feb.2005 v3.3  - The Bug in fir_downsampling_kernel() [in fir_lib.c]
            has been corrected. The hook, to prevent selection of
            an FIR filter with downsampling and block size N=1,
            was removed.
          - Added 50-14000Hz bandpass filter
          - Added LP filters (3.5kHz, 7kHz, 10kHz) for fs=48kHz
          - Added 100-5000 Hz bandpass filter
            <Cyril Guillaume & Stephane Ragot - stephane.ragot@francetelecom.com>
   15.May.2007 v3.3++  Added 20Hz-20kHz bandpass filter
          - Added LP filters (1.5kHz,14kHz, 20kHz) for fs=48kHz
            < Ingemar Johansson & Jonas Svedberg , Ericsson>
   31.Dec.2008 v3.4 - Added LP filters (12kHz) for fs=48kHz
            < huawei >

   02.Feb.2010 v3.5 - Modified maximum string length for filenames to avoid
                      buffer overruns (y.hiwasaki)
  ===========================================================================
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h> /* strncmp() */
#include <math.h>

#if defined(VMS)
#include <stat.h>
#else /* Unix, DOS, etc */
#include <sys/stat.h>
#endif

/* UGST MODULES */
#include "ugstdemo.h"
#include "iirflt.h"
#include "firflt.h"
#include "ugst-utl.h"

/* LOCAL DEFINITIONS */
#ifndef max
#define max(x, y) ((x) > (y) ? (x) : (y))
#endif

/*
 * Check if the specified filter is a valid one!
 *   (potentially: does not check consistency of fs and F_type
 * By: Simao in 30.Apr.1992
 * Return: 1 -> OK
 *         0 -> invalid choice!
 * Last update: 11.May.2007
 */
int valid_filter(char *F_type, char modified_IRS)
{
  int valid = 0;

  if (strncmp(F_type, "irs", 3) == 0 || strncmp(F_type, "IRS", 3) == 0 || strncmp(F_type, "hirs", 4) == 0 || strncmp(F_type, "HIRS", 4) == 0 || strncmp(F_type, "tirs", 4) == 0 || strncmp(F_type, "TIRS", 4) == 0 || strncmp(F_type, "rxirs", 5) == 0 || strncmp(F_type, "RXIRS", 5) == 0 || strncmp(F_type, "dsm", 3) == 0 || strncmp(F_type, "DSM", 3) == 0 || strncmp(F_type, "pso", 3) == 0 || strncmp(F_type, "PSO", 3) == 0 || strncmp(F_type, "hq", 2) == 0 || strncmp(F_type, "HQ", 2) == 0 || strncmp(F_type, "flat", 4) == 0 || strncmp(F_type, "FLAT", 4) == 0 || strncmp(F_type, "gsm1", 4) == 0 || strncmp(F_type, "GSM1", 4) == 0 || strncmp(F_type, "msin", 4) == 0 || strncmp(F_type, "MSIN", 4) == 0 || strncmp(F_type, "pcm", 3) == 0 || strncmp(F_type, "PCM", 3) == 0 || strncmp(F_type, "p341", 4) == 0 || strncmp(F_type, "P341", 4) == 0 || strncmp(F_type, "dc", 2) == 0 || strncmp(F_type, "DC", 2) == 0 || strncmp(F_type, "iflat", 5) == 0 || strncmp(F_type, "IFLAT", 5) == 0 || strncmp(F_type, "5kbp", 4) == 0 || strncmp(F_type, "5KBP", 4) == 0 || strncmp(F_type, "5kBP", 4) == 0 || strncmp(F_type, "5Kbp", 4) == 0 || strncmp(F_type, "100_5kbp", 8) == 0 || strncmp(F_type, "100_5KBP", 8) == 0 || strncmp(F_type, "14kbp", 5) == 0 || strncmp(F_type, "14KBP", 5) == 0 || strncmp(F_type, "14kBP", 5) == 0 || strncmp(F_type, "14Kbp", 5) == 0 || strncmp(F_type, "20kbp", 5) == 0 || strncmp(F_type, "20KBP", 5) == 0 || strncmp(F_type, "20kBP", 5) == 0 || strncmp(F_type, "20Kbp", 5) == 0 || strncmp(F_type, "LP1P5", 5) == 0 || strncmp(F_type, "lp1p5", 5) == 0 || strncmp(F_type, "LP1p5", 5) == 0 || strncmp(F_type, "LP35", 4) == 0 || strncmp(F_type, "lp35", 4) == 0 || strncmp(F_type, "LP7", 3) == 0 || strncmp(F_type, "lp7", 3) == 0 || strncmp(F_type, "LP10", 4) == 0 || strncmp(F_type, "lp10", 4) == 0
      // FILTER_12k48k_HW
      || strncmp(F_type, "LP12", 4) == 0 || strncmp(F_type, "lp12", 4) == 0
      // FILTER_12k48k_HW
      || strncmp(F_type, "LP14", 4) == 0 || strncmp(F_type, "lp14", 4) == 0 || strncmp(F_type, "LP20", 4) == 0 || strncmp(F_type, "lp20", 4) == 0)
    valid = 1;

  /* No MOD-IRS filter at 8 kHz */
  if ((strncmp(F_type, "irs8", 4) == 0 || strncmp(F_type, "IRS8", 4) == 0) && modified_IRS)
    valid = 0;

  return (valid);
}

/*
 * Function to display usage
 * By: Simao in 1.May.1994
 * Last update: 15.May.2007 <>
 */
void display_usage()
{
  printf("FILTER.C - Version 3.5 of 02.Feb.2010 \n\n");

  printf(" Test program to process a given file by one of the possible filter\n");
  printf(" characteristics of the STL. Multiple filterings (as available\n");
  printf(" in firdemo.c and pcmdemo.c) can be obtained by piping (cascading) \n");
  printf(" several runs of this program. Asynchronous tandeming simulation \n");
  printf(" is available for some types of filter; delay of the input file \n");
  printf(" or skipping samples from the input file is also available with \n");
  printf(" the async operation.\n");
  printf("\n");
  printf(" Usage:\n");
  printf(" $ filter   [-options] Flt_type InpFile OutFile \n");
  printf("            [BlockSize [1stBlock [NoOfBlocks]]]\n");
  printf(" where:\n");
  printf("  Flt_type:    is the filter type (see list below)\n");
  printf("  InpFile      is the name of the file to be processed;\n");
  printf("  OutFile      is the name with the processed data;\n");
  printf("  BlockSize    is the block size, in number of samples\n");
  printf("  1stBlock     is the number of the first block of the input file\n");
  printf("               to be processed;\n");
  printf("  NoOfBlocks   is the number of blocks to be processed, starting on\n");
  printf("               block \"1stBlock\"\n");
  printf("\n");
  printf(" Options:\n");
  printf("  -mod ....... uses the modified IRS characteristic instead of the\n");
  printf("               \"regular\" one for 16 & 48 kHz sampling.\n");
  printf("  -up ........ upsampling filtering (for HQ2, HQ3, FLAT, IFLAT, and PCM)\n");
  printf("  -down ...... downsampling filtering (HQ2, HQ3, FLAT, IFLAT and PCM)[default]\n");
  printf("  -async ..... asynchronization operation (disables -down) \n");
  printf("  -delay d ... number of samples to delay the input signal for \n");
  printf("               asynchronous tandeming simulation. For d>0, null\n");
  printf("               samples are inserted in the begining of the file,\n");
  printf("               d<0 causes samples to be dropped. Default is d=0.\n");
  printf("  -q ......... quiet processing (no progress flag)\n");
  printf("\n");
  printf(" Valid filter specifications:\n");
  printf("  Flt_type Description\n");
  printf("   HQ2     FIR (High quality) low-pass for factor 1:2 (up) or 2:1(down)\n");
  printf("   HQ3     FIR (High quality) low-pass for factor 1:3 (up) or 3:1(down)\n");
  /* Quit program */
  exit(-128);
}

/* Define filter type identifiers */
enum filter_kernel_type
{
  FIR,
  IIR_PARALLEL,
  IIR_CASCADE,
  IIR_DIRECT
};
char *filter_type_str[] = {"FIR", "Parallel-form IIR",
                           "Cascade-form IIR", "Direct-form IIR"};

typedef struct returnArray
{
  long array_size;
  short *array_pointer;
} returnArray;

returnArray resample(short *numpy, long length, short downsample, short rate_change_factor)
{
  /* Algorithm variables */
  SCD_FIR *fir_state;
  
  /* DECLARATIONS */
  char F_type[MAX_STRLEN], upsample = 0;
  long out_size, smpno = length, factor;
  char kernel_type = 0;
  float *OutBuff;

  float InpBuff[length];
  sh2fl_16bit(length, numpy, InpBuff, 1);

  /* Set flag to filter type: IIR or FIR; default is FIR */
  kernel_type = FIR;

  if (downsample)
  {
    upsample = 0;
  }
  else
  {
    upsample = 1;
  }

  if (upsample) /* It is up-sampling! */
    fir_state = rate_change_factor == 2 ? hq_up_1_to_2_init()
                                   : hq_up_1_to_3_init();
  else /* It is down-sampling! */
    fir_state = rate_change_factor == 2 ? hq_down_2_to_1_init()
                                   : hq_down_3_to_1_init();

  /* Calculate Output buffer size and rate change factor */
  factor = fir_state->dwn_up;
  out_size = (fir_state->hswitch == 'U')
                 ? length * factor
                 : ceil(length / (double)factor);

  /* Allocate memory for float output buffer */
  if ((OutBuff = (float *)calloc(out_size, sizeof(float))) == NULL)
    error_terminate("Can't allocate memory for output data buffer\n", 10);

  smpno = hq_kernel(smpno, InpBuff, fir_state, OutBuff);  

  short numpy_ret[out_size];
  fl2sh_16bit(out_size, OutBuff, numpy_ret, (int)1);

  returnArray ret;
  ret.array_size = out_size;
  ret.array_pointer = numpy_ret;

  free(OutBuff);
  hq_free(fir_state);

  return ret;
}