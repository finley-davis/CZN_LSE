import numpy as np
import pandas as pd
from scipy.interpolate import griddata

from config import (
    LSE,
    LSE_DIFFERENCE,
    TRANSITION_NODE_X,
    UPLAND_NODE_X,
    X,
    Z,
)


#Land surface = highest z in each slice of x
def land_surface(x, z, nbins = 100):
    edges = np.linspace(x.min(), x.max(), nbins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, nbins - 1)
    top = pd.Series(z).groupby(idx).max()
    centers = (edges[:-1] + edges[1:]) / 2
    return np.interp(x, centers[top.index], top.values)


def add_features(df):
    x, z = df[X].to_numpy(), df[Z].to_numpy()
    df["surface"] = land_surface(x, z)
    df["depth"] = df["surface"] - z

    transition_lse = df.loc[
        np.isclose(df[X], TRANSITION_NODE_X), LSE
    ].dropna().unique()
    upland_lse = df.loc[
        np.isclose(df[X], UPLAND_NODE_X), LSE
    ].dropna().unique()
    if len(transition_lse) != 1:
        raise ValueError(
            f"Expected one LSE value at transition node x={TRANSITION_NODE_X}; "
            f"found {len(transition_lse)}"
        )
    if len(upland_lse) != 1:
        raise ValueError(
            f"Expected one LSE value at upland node x={UPLAND_NODE_X}; "
            f"found {len(upland_lse)}"
        )

    df[LSE_DIFFERENCE] = upland_lse[0] - transition_lse[0]
    return df


def make_grid(df, n = 200):
    x, z = df[X].to_numpy(), df[Z].to_numpy()
    #create a grid of points to interpolate the data onto
    xi = np.linspace(min(x), max(x), n)
    zi = np.linspace(min(z), max(z), n)
    #meshgrid creates a rectangular grid out of an array of x values and an array of y values
    Xg, Zg = np.meshgrid(xi, zi)
    order = np.argsort(x)
    above_ground = Zg > np.interp(Xg, x[order], df['surface'].to_numpy()[order])
    return Xg, Zg, above_ground


#doing linear interp. on the grid of points to get the values at those points
def to_grid(df, values, Xg, Zg, above_ground):
    Dg = griddata((df[X], df[Z]), values, (Xg, Zg), method = 'linear')
    Dg[above_ground] = np.nan
    return Dg
