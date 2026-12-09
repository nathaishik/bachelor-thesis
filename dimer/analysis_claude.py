# from ovito.io import import_file, export_file
# from ovito.modifiers import CalculateDisplacementsModifier
# from ovito.pipeline import ReferenceConfigurationModifier
# import numpy
# import matplotlib.pyplot as plt

# pipeline = import_file("movie.lammpstrj")


# disp_modifier = CalculateDisplacementsModifier()

# disp_modifier.use_frame_offset = True

# pipeline.modifiers.append(disp_modifier)

# def calculate_msd(frame, data):

#     disp_mags = data.particles['Displacement Magnitude']
#     msd = numpy.sum(disp_mags ** 2) / len(disp_mags)

#     data.attributes['MSD'] = msd

# pipeline.modifiers.append(calculate_msd)

# total_frames = pipeline.num_frames

# TIME = []
# MSD = []

# for offset in range(0, total_frames, 10):
#     temp_msd = []
#     disp_modifier.frame_offset = -offset
#     for f in range(total_frames):
#         try:
#             data = pipeline.compute(f)
#             temp_msd.append(data.particles["MSD"])
#         except RuntimeError:
#             continue
#     avg_msd = numpy.average(temp_msd)
#     TIME.append(offset)
#     MSD.append(avg_msd)
        


# # export_file(pipeline, "msd_data.txt", 
# #     format = "txt/attr",
# #     columns = ["Timestep", "MSD"],
# #     multiple_frames = True)

# plt.plot(TIME, MSD)
# plt.savefig("msd_plot.pdf")

from ovito.io import import_file
from ovito.modifiers import UnwrapTrajectoriesModifier
import numpy as np
import matplotlib.pyplot as plt

pipeline = import_file("movie.lammpstrj")
pipeline.modifiers.append(UnwrapTrajectoriesModifier())
N = pipeline.num_frames

# Positions per frame, sorted by particle ID so atom i is the same atom in every frame
pos = []
for f in range(N):
    p = pipeline.compute(f).particles
    pos.append(p.positions[...][np.argsort(p.identifiers[...])])
pos = np.array(pos)                      # shape (N, Natoms, 3)

dt = 0.02                               # = timestep * dump interval (set this)
lags = np.arange(0, N, 10)
msd = np.empty(len(lags))
for i, tau in enumerate(lags):
    d = pos[tau:] - pos[:N - tau]        # all valid origins t0 = 0..N-1-tau
    msd[i] = np.mean(np.sum(d**2, axis=-1))   # average over origins and atoms

plt.plot(lags * dt, msd)
plt.xlabel("Lag time"); plt.ylabel("MSD")
plt.savefig("msd_plot.pdf")
