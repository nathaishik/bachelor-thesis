import math
import matplotlib.pyplot as plt
from matplotlib.pyplot import Circle
import numpy as np
from matplotlib.patches import Circle
import argparse
from pathlib import Path


def flow_file(sim_dir, run_id):
    """Path of the flow field written by run <run_id> in the simulation folder <sim_dir>."""
    return Path(sim_dir) / "flow" / f"flow_data_{run_id}.dat"


def has_flow(filename):
    """True if the flow file exists and holds data (runs without flow output leave it empty)."""
    p = Path(filename)
    return p.is_file() and p.stat().st_size > 0


def flow_data(filename, ax):
    """Streamlines of the flow field in <filename> on <ax>, coloured by |v|. Returns the StreamplotSet."""
    data = np.loadtxt(filename, dtype=float)
    npart = len(data)

    X = data[:, 0]
    Y = data[:, 1]
    U = data[:, 2]
    V = data[:, 3]
    l = data[:, 4]

    norm = np.max(np.abs(l))

    # print(norm)

    ncell=1
    res=int(math.sqrt(npart))

    ui = np.reshape(U,(res,res)).T
    vi = np.reshape(V,(res,res)).T

    right=2

    #yi,xi = ncell*(np.mgrid[1:res:80j, 1:res:80j]-0.5)
    #yi,xi = ncell*(np.mgrid[1:res:64j, 1:res:64j]-0.5)
    yi,xi = ncell*(np.mgrid[1:res:64j, 1:res:64j]-0.5)
    #yi,xi = np.mgrid[0:3:3j, 0:3:3j] #divides 0 to 3 in 3j points

    #plt.contourf(xi, yi, zi, 100)
    #plt.contourf(xi, yi, zi/norm, 100, cmap=plt.cm.autumn_r)
    #plt.contourf(xi, yi, zi/norm, 100, cmap=plt.cm.autumn_r, vmin=0, vmax=1)
    #cbar=plt.colorbar(fraction=0.046, pad=0.04)

    #cbar.set_label(r'$v$',fontsize=20)
    #cbar.ax.get_yaxis().set_ticks([])

    #cbar.ax.text(1.2, 0, r'$v_{min}$', ha='left', va='center')
    #cbar.ax.text(1.2, 1, r'$v_{max}$', ha='left', va='center')

    #plt.quiver(X, Y, U, V,color='black',scale = 10,width = 0.01)
    #plt.quiver(X, Y, U, V,color='black')

    speed = np.hypot(ui, vi)
    strm = ax.streamplot(xi, yi, ui, vi, color=speed, cmap='viridis', density=5.5, arrowstyle='->', linewidth=1.2)
    #plt.streamplot(xi, yi, ui, vi, density=4.6, linewidth=1.25, arrowsize=0.8)

    x=32
    y=32

    #plt.scatter(x, y, s=3000, marker='o', color='r',zorder=1)
    circle1=Circle((x,y), 3.0, fc="r")
    #circle1=plt.Circle((x,y), 2.75, fc="none")

    ax.add_artist(circle1)
    #plt.arrow(x,y,6,0,head_width=1.0, head_length=1.0, fc='k', ec='k')

    ax.set_xlim([(res/2)-16,(res/2.0)+16])
    ax.set_ylim([(res/2)-16,(res/2.0)+16])
    #ax.set_xlim([0,res])
    #ax.set_ylim([0,res])
    ax.set_aspect('equal')

    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    return strm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='Flow field', description="run scripts and generate flow field")
    inputgroup = parser.add_mutually_exclusive_group(required=True)
    inputgroup.add_argument("--run_id", help="Provide Run ID")
    inputgroup.add_argument("--filename", help="Provide filename")
    parser.add_argument("--dir", default=".", help="simulation folder holding movies/, flow/ (output PDF goes there too)")
    args = parser.parse_args()

    if args.filename:
        filename = args.filename
    else:
        filename = flow_file(args.dir, args.run_id)

    fig, ax = plt.subplots(1,1)
    flow_data(filename, ax)
    plt.savefig(Path(args.dir) / 'flow_stream.pdf')

