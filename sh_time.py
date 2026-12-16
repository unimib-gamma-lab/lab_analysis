"""
Plot the shaping time and find the one with minimum resolution. Insert single filename of csv file in results directory in command line when running the script.

- 'read_sh_time_csv' : reads a csv file containing sh time and resolution data (for now)
- 'plot_sh_time': plots sh time vs resolution
- 'min_sh_time' : finds the shaping time with minimum resolution"""


from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from lab_compton.maestro_reader import read_spe

PROJECT_ROOT = Path(__file__).resolve().parent 
TAB_DIR = PROJECT_ROOT / "results" / "tables" / "optimization" 
FIG_DIR = PROJECT_ROOT / "results" / "figures" / "shaping_time"



#---------------------------------------------------------------------
#Read shaping time data
#---------------------------------------------------------------------
def read_sh_time_csv(filename):
    
    df = pd.read_csv(filename, sep = ",", header=0)   
    return df 




#---------------------------------------------------------------------
#Shaping time plot
#---------------------------------------------------------------------
def plot_sh_time(
                 T, R, sT=None, sR=None,
                 min_shT=None,
                 xlabel = r"Shaping time ($\mu s)$", 
                 ylabel = r"Resolution ($V$)",
                 title = None
                 ):

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.errorbar(
    T, 
    R, 
    xerr=sT, 
    yerr=sR,
    fmt="o", capsize=3, color="steelblue",
    label=rf"Optimal shaping time: {min_shT} $\mu s$"
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    return fig, ax




#---------------------------------------------------------------------
#MAIN
#---------------------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("-show_plt", action="store_true")   #shows the plot at execution only if option -show_plt is present
    parser.add_argument("-f", required=True)   #filename od csv file where peak data are stored
    parser.add_argument("-pl", required=True)  #filename of plot to be saved in results/figures/shaping_time
    args=parser.parse_args()

    filename=args.f
    plotname=args.pl

    peak_data = read_sh_time_csv(TAB_DIR / Path(filename))
    T = peak_data["S"].to_numpy(dtype = float)
    R = peak_data["R"].to_numpy(dtype=float)

    opt_shT = T[np.argmin(R)]   #optimal shaping time is the one with min resolution

    fig, ax = plot_sh_time(T,    #shaping time
                 R,      #resolution
                 sR = peak_data["R_err"].to_numpy(dtype=float),   #resolution error
                 min_shT = opt_shT
                 )

    plt.savefig(FIG_DIR/plotname)
    
    if args.show_plt: 
        plt.show()

if __name__=="__main__":
    main()