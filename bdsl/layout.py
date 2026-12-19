"""The landmark layout used by every part of the project.

One frame = 49 points:   7 upper-body points  +  21 left-hand points  +  21 right-hand points
Each point = (x, y, z).  A hand (or the pose) that was not detected is stored as NaN.

Coordinates are stored in "height units": x is multiplied by (width / height) so that one unit
means the same distance horizontally and vertically.  (MediaPipe gives x and y as fractions of the
image width and height, which would stretch distances on a 16:9 frame.)
"""
import numpy as np

# MediaPipe Pose indices we keep: nose, L/R shoulder, L/R elbow, L/R wrist.
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]
N_POSE, N_HAND = 7, 21
N_PTS = N_POSE + 2 * N_HAND  # 49

POSE = slice(0, N_POSE)
LH = slice(N_POSE, N_POSE + N_HAND)          # person's left hand
RH = slice(N_POSE + N_HAND, N_PTS)           # person's right hand
HANDS = (LH, RH)
P_NOSE, P_LSH, P_RSH, P_LEL, P_REL, P_LWR, P_RWR = range(7)

# Mirroring a person left<->right: swap paired points (used by the optional mirror augmentation)
MIRROR_PERM = np.arange(N_PTS)
for _a, _b in [(1, 2), (3, 4), (5, 6)]:
    MIRROR_PERM[_a], MIRROR_PERM[_b] = _b, _a
for _i in range(N_HAND):
    MIRROR_PERM[N_POSE + _i], MIRROR_PERM[N_POSE + N_HAND + _i] = N_POSE + N_HAND + _i, N_POSE + _i

# Body parts used by the "which part matters?" experiment
GROUPS = {"left_hand": LH, "right_hand": RH, "arms_and_head": POSE}

# For drawing the skeleton
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6), (0, 1), (0, 2)]
