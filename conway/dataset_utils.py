import numpy as np
import scipy.io as sio
import NDNT.utils as utils
import NDNT.NDN as NDN
import torch
from time import time
from copy import deepcopy
import matplotlib.pyplot as plt


def make_hartley_from_params(hartleys_meta, scale=1, L=60 ):
    """
    Recreate Hartley gratings from their parameters: Simplified version of 
    makeHartleyFromParams.m, using only the analytic method (method ~= 1). 
    Resizing is done by evaluating the grating directly on the resized pixel 
    grid instead of interpolating a finished image.
    
    Args:
        hartleys_meta: Hartley parameters [NTx4]: 
            0: spatial frequency (cycles per image)
            1: orientation (deg)
            2: phase shift (rad)
            3: colour channel (1-based: 1, 2 or 3)
        scale: Scale factor for the Hartleys (default 1)
        L: Side length of each Hartley in pixels before resizing (default 60)
            

    Returns:
        H : ndarray of uint8, shape (rows, cols, 3, n_hartleys)
    """
    sf, ori, shift, chrom = hartleys_meta.T
    NT = len(sf)
    L_out = int(np.ceil(scale * L))

    # Output pixel centres in original-pixel units, centred as in the MATLAB code.
    # At scale == 1 this is exactly (0:L-1) - L/2.
    v = (np.arange(L_out) + 0.5) / scale - 0.5 - L / 2
    X, Y = np.meshgrid(v, v)
    # Evaluate all Hartleys at once: shape (n_out, n_out, n_hartleys)
    theta = np.deg2rad(ori)
    Xp = X[..., None] * np.cos(theta) + Y[..., None] * np.sin(theta)
    values = 128 * np.sin(2 * np.pi * sf / L * Xp + shift)

    # Same conversion as MATLAB's uint8(): rounds, and negative values become 0
    #hartleys = np.clip(np.floor(values + 0.5), -128, 127).astype(np.int8).transpose(2, 0, 1)
    hartleys = np.clip(np.floor(values + 0.5), -128, 127).astype(np.int8).transpose(2, 1, 0) # note x and y axes are swapped

    # Put each Hartley in its colour channel; the other channels stay zero
    H = np.zeros((NT, 3, L_out, L_out), dtype=np.int8)
    H[np.arange(NT), chrom.astype(int)-1, :, :] = hartleys
    return H
# END make_hartley_from_params()
