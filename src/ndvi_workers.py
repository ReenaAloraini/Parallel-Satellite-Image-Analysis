
## worker functions for the parallel NDVI experiments.
## on Windows, Python's multiprocessing starts each worker as a brand-new Python process, New processes cannot see functions written
## inside a notebook cell, so every function a worker runs must live in a .py file 

# Every worker processes ONE 512 x 512 tile and adds its results to three totals:
# veg_count: number of vegetation pixels (NDVI > 0.3)
# ndvi_sum: sum of all valid NDVI values (used for the mean NDVI)
# tiles_done: number of tiles finished
# The four versions differ ONLY in how they add to these totals.

import numpy as np

VEG_THRESHOLD = 0.3

RED = NIR = None
QUANT = RED_OFFSET = NIR_OFFSET = None
veg_count = ndvi_sum = tiles_done = lock = None


def init_worker(data_path, shared_veg=None, shared_sum=None, shared_tiles=None, shared_lock=None): #Runs once when each worker process starts: loads the data and keeps the shared variables.
    global RED, NIR, QUANT, RED_OFFSET, NIR_OFFSET, veg_count, ndvi_sum, tiles_done, lock
    data = np.load(data_path)
    RED, NIR = data["red"], data["nir"]
    QUANT = float(data["quant"])
    RED_OFFSET, NIR_OFFSET = float(data["red_offset"]), float(data["nir_offset"])
    veg_count, ndvi_sum, tiles_done, lock = shared_veg, shared_sum, shared_tiles, shared_lock


def compute_ndvi(red_dn, nir_dn):
    red = (red_dn.astype(np.float32) + RED_OFFSET) / QUANT
    nir = (nir_dn.astype(np.float32) + NIR_OFFSET) / QUANT
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    ndvi[(red_dn == 0) | (nir_dn == 0) | (nir + red == 0)] = np.nan
    return ndvi


def tile_ndvi(task): #task = (row, col, tile) -> NDVI of that tile
    r, c, t = task
    return compute_ndvi(RED[r:r + t, c:c + t], NIR[r:r + t, c:c + t])


def row_stats(row): #Vegetation pixels and NDVI sum for one image row of a tile
    return int(np.count_nonzero(row > VEG_THRESHOLD)), float(np.nansum(row))


 
#Version 1: Race Condition (no synchronisation)
def work_race(task):
    for row in tile_ndvi(task): # one update per image row
        veg, s = row_stats(row)
        veg_count.value = veg_count.value + veg   # Race 1: read, add, write back
        ndvi_sum.value = ndvi_sum.value + s   # Race 2: read, add, write back
    tiles_done.value = tiles_done.value + 1 # Race 3: read, add, write back


# Version 2: Critical section with one lock 
def work_lock(task):
    for row in tile_ndvi(task):
        veg, s = row_stats(row)
        lock.acquire() # enter critical section
        veg_count.value = veg_count.value + veg
        ndvi_sum.value = ndvi_sum.value + s
        lock.release() # leave critical section
    lock.acquire()
    tiles_done.value = tiles_done.value + 1
    lock.release()

 
# Version 3: atomic style update (each variable protected by its own small lock)
## note: python has no true atomic operations, Value.get_lock() is the closest equivalent
def work_atomic(task):
    for row in tile_ndvi(task):
        veg, s = row_stats(row)
        with veg_count.get_lock():
            veg_count.value += veg
        with ndvi_sum.get_lock():
            ndvi_sum.value += s
    with tiles_done.get_lock():
        tiles_done.value += 1


# Version 4: Reduction (no shared variables at all)
# Each worker adds up its own private totals and Returns them, the main process adds the returned partial results together at the end.
def work_reduction(task):
    my_veg, my_sum = 0, 0.0  # private to this worker
    for row in tile_ndvi(task):
        veg, s = row_stats(row)
        my_veg += veg
        my_sum += s
    return my_veg, my_sum, 1


# Stage 3: parallel NDVI with a reduction (no shared variables, no locks)
# One task = one tile. The worker computes the NDVI of its tile and its own private
# totals, then RETURNS everything. Only the main process writes the tile into the output
# image and adds the totals, so no two processes ever write to the same data.
def work_tile(task):
    r, c, t = task
    ndvi = tile_ndvi(task)
    veg = int(np.count_nonzero(ndvi > VEG_THRESHOLD))   # private vegetation count
    total = float(np.nansum(ndvi))                       # private NDVI sum
    return r, c, ndvi, veg, total
