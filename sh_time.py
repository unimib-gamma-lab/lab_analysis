"""
Plot the shaping time and find the one with minimum resolution. Insert single filename in command line when running the script.

- 'read_sh_time_csv' : reads a csv file containing sh time and resolution data (for now)
- 'plot_sh_time': plots sh time vs resolution
- 'min_sh_time' : finds the shaping time with minimum resolution"""


from pathlib import Path
import argparse
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "shaping_time"
TAB_DIR = PROJECT_ROOT / "results" / "tables" / "shaping_time"
FIG_DIR = PROJECT_ROOT / "results" / "figures" / "shaping_time"



parser = argparse.ArgumentParser()
parser.add_argument("filename")
filename=parser.parse_args().filename





#---------------------------------------------------------------------
#Read shaping time data
#---------------------------------------------------------------------
def read_sh_time_csv(filename):

    file_path = DATA_DIR + filename 
    df = pd.read(file_path, sep = ";")   
    return df 




#---------------------------------------------------------------------
#Shaping time plot
#---------------------------------------------------------------------
def plot_sh_time(
                T, R, sT=None, sR=None,
                 xlabel = "Shaping time $\tau$", 
                 ylabel = "$R(\tau)$",
                 title = None
                 ):

    import matplotlib.pyplot as plt

    ax = plt.subplots(figsize=(8, 6))

    ax.errorbar(
    T, 
    R, 
    xerr=sT, 
    yerr=sR,
    fmt="o", capsize=3, color="steelblue"
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    return ax



#---------------------------------------------------------------------
#Returns sh time corresponding to minimum resolution
#---------------------------------------------------------------------
def min_sh_time(T, R):
    min_pos = np.argmin(R)
    
    if len(min_pos) > 1 :
        many_min = True
    else: 
        many_min = False
    
    return T[min_pos], many_min